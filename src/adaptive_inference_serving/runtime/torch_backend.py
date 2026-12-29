"""PyTorch eager backend: explicit stream slots, event-based completion, no device-wide synchronization
on the hot path. Imports torch and CUDA; load only inside worker processes and GPU tests.

Ownership rules (design 4.2): a slot owns its stream, events and staging buffers until its handle completes.
Inputs, outputs and events are kept alive by the LaunchHandle until the done event has fired."""

import gc
import hashlib
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torchvision

from adaptive_inference_serving.runtime.backend import MemorySnapshot, ResidencyInfo
from adaptive_inference_serving.runtime.memory import ModelFootprint
from adaptive_inference_serving.runtime.fixtures import FixtureProvider, hash_seed
from adaptive_inference_serving.runtime.models import ModelSpec
from adaptive_inference_serving.runtime.stages import StagingSpec, plan_stages
from adaptive_inference_serving.types import Batch, Completion, ModelKey, Result

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
_NOW = time.monotonic_ns  # CLOCK_MONOTONIC is host-wide, so worker and controller timestamps are comparable


def build_module(spec: ModelSpec) -> nn.Module:
    """Seeded random weights built in fp32 and then cast, matching the prior experiments. CPU only."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        if spec.factory_id == "torchvision.resnet50":
            m = torchvision.models.resnet50(weights=None)
        elif spec.factory_id == "torchvision.mobilenet_v3_large":
            m = torchvision.models.mobilenet_v3_large(weights=None)
        elif spec.factory_id == "torch.transformer_encoder_6x512":
            m = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True), 6)
        else:
            raise ValueError(f"unknown factory_id {spec.factory_id!r}")  # allowlist: no dynamic imports
    return m.to(DTYPES[spec.precision]).eval()


def build_units(factory_id: str, module: nn.Module) -> list[nn.Module]:
    """The model as consecutive units that share its weights; running them in order equals module(x). A stage is a run of units."""
    if factory_id == "torchvision.resnet50":
        return [nn.Sequential(module.conv1, module.bn1, module.relu, module.maxpool),
                *module.layer1, *module.layer2, *module.layer3, *module.layer4,  # one unit per residual block
                nn.Sequential(module.avgpool, nn.Flatten(1), module.fc)]
    if factory_id == "torchvision.mobilenet_v3_large":
        return [*module.features, nn.Sequential(module.avgpool, nn.Flatten(1), module.classifier)]
    if factory_id == "torch.transformer_encoder_6x512":
        return [*module.layers] + ([module.norm] if module.norm is not None else [])
    raise RuntimeError(f"staging has no unit split for model factory {factory_id!r}")


def weight_hash(module: nn.Module) -> str:
    """SHA-256 over name, dtype, shape and bytes of every state tensor in sorted-name order."""
    h = hashlib.sha256()
    for name, t in sorted(module.state_dict().items()):
        t = t.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@dataclass(slots=True)
class _SlotBuffers:
    host_in: torch.Tensor | None  # pinned (or pageable) staging, None in resident mode
    dev_in: torch.Tensor
    host_out: torch.Tensor


@dataclass(slots=True)
class _Slot:
    stream: torch.cuda.Stream  # default stream of the slot, used for warm-up and calibration
    class_streams: dict[str, torch.cuda.Stream] = field(default_factory=dict)  # traffic class -> prioritized stream
    buffers: dict[tuple[str, int], _SlotBuffers] = field(default_factory=dict)  # (model_id, samples)
    busy: bool = False

    def stream_for(self, traffic_class: str) -> torch.cuda.Stream:
        """A slot runs one batch at a time and its previous batch is observed complete before reuse, so switching
        streams between batches cannot race on the slot's persistent buffers."""
        return self.class_streams.get(traffic_class, self.stream)

    def distinct_streams(self) -> list[torch.cuda.Stream]:
        return list({id(s): s for s in (self.stream, *self.class_streams.values())}.values())


@dataclass(slots=True)
class _StagedState:
    """A batch running as stages. The activation is the input of the next stage to launch; a stage counts as complete once its end event fired."""
    stages: list[nn.Module]
    stream: torch.cuda.Stream
    activation: torch.Tensor
    next_stage: int = 0
    completed: int = 0
    stage_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)
    blocked_since_ns: int | None = None
    hold_ns: int = 0
    forced_releases: int = 0
    unheld: bool = False  # the hold limit expired: the remaining stages run without waiting


@dataclass(slots=True)
class LaunchHandle:
    batch: Batch
    slot_id: int
    model_id: str
    ev: dict[str, torch.cuda.Event]
    dev_in: torch.Tensor
    dev_out: torch.Tensor | None  # None until a staged batch has launched its last stage
    host_out: torch.Tensor
    received_ns: int
    launch_start_ns: int
    launch_end_ns: int
    has_h2d: bool
    staged: "_StagedState | None" = None


class TorchBackend:
    def __init__(self, fixture_mode: str = "host", output_mode: str = "digest", same_instance_overlap: bool = False,
                 fixture_pool: int = 8) -> None:
        assert fixture_mode in {"host", "resident"} and output_mode in {"tensor", "digest"}
        self.fixture_mode, self.output_mode, self.same_instance_overlap = fixture_mode, output_mode, same_instance_overlap
        self.fixtures = FixtureProvider(pool_size=fixture_pool)
        self.device: torch.device | None = None
        self.generation = 1
        self.device_uuid = ""
        self.stream_priorities: dict[str, int] = {}
        self._slots: dict[int, _Slot] = {}  # keyed by the device-level slot id named in batches
        self._models: dict[str, tuple[ModelSpec, nn.Module]] = {}
        self._active: dict[int, LaunchHandle] = {}
        self.pinned_ok = True
        self._staging: StagingSpec | None = None
        self._stage_modules: dict[str, list[nn.Module]] = {}  # model_id -> stage modules, planned at warm-up
        self.stage_plans: dict[str, dict] = {}  # model_id -> unit ranges and measured times, reported to the controller
        self._hold = False

    # ---- lifecycle ----
    def prepare(self, device_index: int, slot_ids: tuple[int, ...], generation: int = 1,
                stream_priorities: dict[str, int] | None = None, staging: StagingSpec | None = None) -> None:
        self._staging = staging
        torch.cuda.init()
        self.device = torch.device("cuda", device_index)
        torch.cuda.set_device(self.device)
        # Math flags are part of the experiment: pin them so results do not depend on library defaults.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.generation = generation
        self.device_uuid = str(torch.cuda.get_device_properties(device_index).uuid)
        least, greatest = torch.cuda.Stream.priority_range()  # (0, -N): lower numbers run first
        priorities = {c: p for c, p in (stream_priorities or {}).items() if p != 0}
        for cls, p in priorities.items():
            if not greatest <= p <= least:
                raise RuntimeError(f"stream priority {p} for class {cls!r} is outside this device's range "
                                   f"[{greatest}, {least}]")
        self.stream_priorities = dict(stream_priorities or {})  # applied values, reported to the controller
        self._slots = {}
        for sid in slot_ids:
            slot = _Slot(torch.cuda.Stream(device=self.device))
            slot.class_streams = {c: torch.cuda.Stream(device=self.device, priority=p) for c, p in priorities.items()}
            self._slots[sid] = slot
        try:
            torch.empty(1024, dtype=torch.uint8).pin_memory()
        except Exception:  # noqa: BLE001 - labelled, not assumed: overlap of copies is then unknown
            self.pinned_ok = False

    def load(self, spec: ModelSpec) -> ResidencyInfo:
        before = torch.cuda.memory_allocated(self.device)
        module = build_module(spec)
        digest = weight_hash(module)
        module = module.to(self.device)
        torch.cuda.synchronize(self.device)  # quiescent lifecycle point, never on the hot path
        self._models[spec.id] = (spec, module)
        pbytes = sum(p.numel() * p.element_size() for p in module.parameters())
        pbytes += sum(b.numel() * b.element_size() for b in module.buffers())
        return ResidencyInfo(spec.key, digest, pbytes, torch.cuda.memory_allocated(self.device) - before)

    def warm(self, model_key: ModelKey, sample_counts: list[int]) -> None:
        """Run each batch size on every slot's stream so cudnn/cublas setup and all buffers exist before timing."""
        spec, module = self._models[model_key.model_id]
        dtype = DTYPES[spec.precision]
        shape = tuple(spec.supported_shapes[0])
        for slot in self._slots.values():
            for n in sample_counts:
                with torch.cuda.stream(slot.stream):
                    # Buffers are ordinary tensors (allocated outside inference mode) so they can be refilled in place.
                    x = torch.zeros((n, *shape), dtype=dtype, device=self.device)
                    if self.fixture_mode == "resident":  # compute-only mode: one fixed deterministic input per size
                        g = torch.Generator().manual_seed(hash_seed(f"resident:{spec.id}", n))
                        x.copy_(torch.randn((n, *shape), generator=g).to(dtype))
                    with torch.inference_mode():
                        for _ in range(2):
                            y = module(x)
                    host_out = torch.empty(y.shape, dtype=y.dtype, pin_memory=self.pinned_ok)
                    host_in = None if self.fixture_mode == "resident" else torch.empty(
                        (n, *shape), dtype=dtype, pin_memory=self.pinned_ok)
                    slot.buffers[(spec.id, n)] = _SlotBuffers(host_in, x, host_out)
                slot.stream.synchronize()  # waits for this stream only
                del y
                for extra in slot.distinct_streams()[1:]:  # same library setup on each prioritized stream
                    with torch.cuda.stream(extra), torch.inference_mode():
                        module(slot.buffers[(spec.id, n)].dev_in)
                    extra.synchronize()
        if self._staging is not None and spec.id not in self._stage_modules:
            self._plan_stages(spec, module, sample_counts)

    def _plan_stages(self, spec: ModelSpec, module: nn.Module, sample_counts: list[int]) -> None:
        """Time each unit at the largest warmed batch and group consecutive units into stages of about equal duration."""
        units = build_units(spec.factory_id, module)
        slot = next(iter(self._slots.values()))
        n = max(sample_counts)
        x0 = slot.buffers[(spec.id, n)].dev_in
        runs = []
        with torch.cuda.stream(slot.stream), torch.inference_mode():
            for _ in range(4):  # the first pass is warm-up and is discarded
                x, pairs = x0, []
                for u in units:
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(slot.stream)
                    x = u(x)
                    e1.record(slot.stream)
                    pairs.append((e0, e1))
                runs.append(pairs)
        slot.stream.synchronize()
        unit_ms = [sorted(run[i][0].elapsed_time(run[i][1]) for run in runs[1:])[1] for i in range(len(units))]
        ranges = plan_stages([max(t, 1e-6) for t in unit_ms], self._staging.stages)
        self._stage_modules[spec.id] = [nn.Sequential(*units[a:b]) for a, b in ranges]
        self.stage_plans[spec.id] = {"unit_ranges": [list(r) for r in ranges], "unit_ms": [round(t, 4) for t in unit_ms],
                                     "stage_ms": [round(sum(unit_ms[a:b]), 4) for a, b in ranges], "planned_samples": n}

    def measure_footprint(self, model_key: ModelKey, sample_counts: list[int]) -> ModelFootprint:
        """Peak extra allocation of one executing batch over the resident weights. Needs a quiescent device:
        peak counters are reset, so call it only in calibration, never beside live work."""
        if self._active:
            raise RuntimeError("measure_footprint requires an idle backend")
        spec, module = self._models[model_key.model_id]
        slot = next(iter(self._slots.values()))
        base = torch.cuda.memory_allocated(self.device)
        peak = 0
        for n in sample_counts:
            bufs = slot.buffers[(spec.id, n)]
            torch.cuda.reset_peak_memory_stats(self.device)
            with torch.cuda.stream(slot.stream), torch.inference_mode():
                y = module(bufs.dev_in)
                bufs.host_out.copy_(y, non_blocking=False)
            slot.stream.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated(self.device) - base)
            del y
        resident = sum(p.numel() * p.element_size() for p in module.parameters())
        resident += sum(b.numel() * b.element_size() for b in module.buffers())
        staging = max(b.dev_in.numel() * b.dev_in.element_size() for k, b in slot.buffers.items() if k[0] == spec.id)
        return ModelFootprint(spec.id, resident, peak, staging)

    def unload(self, model_key: ModelKey) -> None:
        if any(h.model_id == model_key.model_id for h in self._active.values()):
            raise RuntimeError(f"cannot unload {model_key.model_id}: a batch is in flight")
        self._models.pop(model_key.model_id, None)
        for slot in self._slots.values():
            for k in [k for k in slot.buffers if k[0] == model_key.model_id]:
                del slot.buffers[k]
        gc.collect()  # no empty_cache(): releasing the allocator cache is a separate, explicit decision

    def close(self) -> None:
        if self._active:
            raise RuntimeError("close with batches in flight")
        self._models.clear()
        self._slots.clear()
        gc.collect()

    # ---- execution ----
    def submit(self, batch: Batch, slot_id: int) -> LaunchHandle:
        received = _NOW()
        if batch.slot.generation != self.generation or batch.slot.device_uuid != self.device_uuid:
            raise RuntimeError("stale generation or wrong device in batch slot")
        if batch.slot.slot_id != slot_id:
            raise RuntimeError("slot_id disagrees with batch.slot")
        slot = self._slots[slot_id]
        stream = slot.stream_for(batch.requests[0].traffic_class.value)
        if slot.busy:
            raise RuntimeError(f"slot {slot_id} is busy")
        mid = batch.model.model_id
        if not self.same_instance_overlap and any(h.model_id == mid for h in self._active.values()):
            raise RuntimeError(f"model instance {mid} already executing in another slot")
        bufs = slot.buffers.get((mid, batch.total_samples))
        if bufs is None:
            raise RuntimeError(f"({mid}, {batch.total_samples}) was not warmed")
        module = self._models[mid][1]
        if bufs.host_in is not None:  # CPU assembly of the batch input, before any stream work
            for req, (a, b) in zip(batch.requests, batch.slices):
                bufs.host_in[a:b].copy_(self.fixtures.materialize(req.input))
        launch_start = _NOW()
        has_h2d = bufs.host_in is not None
        if self._staging is not None and batch.requests[0].traffic_class.value in self._staging.classes:
            return self._submit_staged(batch, slot, stream, bufs, mid, received, launch_start, has_h2d)
        ev = {k: torch.cuda.Event(enable_timing=True) for k in ("fwd0", "fwd1", "done")}
        if has_h2d:
            ev["h2d0"], ev["h2d1"] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device), torch.cuda.stream(stream), torch.inference_mode():
            if has_h2d:
                ev["h2d0"].record(stream)
                bufs.dev_in.copy_(bufs.host_in, non_blocking=self.pinned_ok)
                ev["h2d1"].record(stream)
            ev["fwd0"].record(stream)
            y = module(bufs.dev_in)
            ev["fwd1"].record(stream)
            bufs.host_out.copy_(y, non_blocking=self.pinned_ok)
            ev["done"].record(stream)
        launch_end = _NOW()
        slot.busy = True
        handle = LaunchHandle(batch, slot_id, mid, ev, bufs.dev_in, y, bufs.host_out, received, launch_start,
                              launch_end, has_h2d)
        self._active[slot_id] = handle
        return handle

    def _submit_staged(self, batch: Batch, slot: _Slot, stream: torch.cuda.Stream, bufs: _SlotBuffers, mid: str,
                       received: int, launch_start: int, has_h2d: bool) -> LaunchHandle:
        if mid not in self._stage_modules:
            raise RuntimeError(f"model {mid} has no stage plan (staging was not enabled when it was warmed)")
        ev = {}
        with torch.cuda.device(self.device), torch.cuda.stream(stream), torch.inference_mode():
            if has_h2d:
                ev["h2d0"], ev["h2d1"] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev["h2d0"].record(stream)
                bufs.dev_in.copy_(bufs.host_in, non_blocking=self.pinned_ok)
                ev["h2d1"].record(stream)
        state = _StagedState(self._stage_modules[mid], stream, bufs.dev_in)
        slot.busy = True
        handle = LaunchHandle(batch, batch.slot.slot_id, mid, ev, bufs.dev_in, None, bufs.host_out, received, launch_start,
                              launch_start, has_h2d, state)
        self._active[batch.slot.slot_id] = handle
        self.advance(handle)
        return handle

    def set_hold(self, hold: bool) -> None:
        self._hold = hold

    def advance(self, handle: LaunchHandle) -> None:
        """Launch the next stage(s) of a staged batch. At most 1 + lookahead stages are queued on the GPU, so a hold takes effect
        after at most that many stages. A hold delays a launch until it lifts or the batch has been held for `hold_max_ms` in total."""
        st = handle.staged
        if st is None or st.next_stage >= len(st.stages):
            return
        while st.completed < len(st.stage_events) and st.stage_events[st.completed][1].query():
            st.completed += 1
        while st.next_stage < len(st.stages) and len(st.stage_events) - st.completed <= self._staging.lookahead_stages:
            now = _NOW()
            if self._hold and not st.unheld:
                if st.blocked_since_ns is None:
                    st.blocked_since_ns = now
                if st.hold_ns + (now - st.blocked_since_ns) < round(self._staging.hold_max_ms * 1e6):
                    return
                st.forced_releases += 1
                st.unheld = True
            if st.blocked_since_ns is not None:
                st.hold_ns += now - st.blocked_since_ns
                st.blocked_since_ns = None
            self._launch_stage(handle, st)

    def _launch_stage(self, handle: LaunchHandle, st: _StagedState) -> None:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device), torch.cuda.stream(st.stream), torch.inference_mode():
            e0.record(st.stream)
            st.activation = st.stages[st.next_stage](st.activation)
            e1.record(st.stream)
            st.stage_events.append((e0, e1))
            st.next_stage += 1
            if st.next_stage == len(st.stages):
                handle.dev_out = st.activation
                handle.host_out.copy_(st.activation, non_blocking=self.pinned_ok)
                handle.ev["done"] = torch.cuda.Event(enable_timing=True)
                handle.ev["done"].record(st.stream)
                handle.launch_end_ns = _NOW()

    def poll(self, handle: LaunchHandle) -> Completion | None:
        if "done" not in handle.ev or not handle.ev["done"].query():
            return None
        observed = _NOW()
        ev = handle.ev
        out = handle.host_out
        results = []
        for req, (a, b) in zip(handle.batch.requests, handle.batch.slices):
            part = out[a:b].contiguous()
            raw = part.view(torch.uint8).numpy().tobytes() if part.numel() else b""
            results.append(Result(
                req.request_id, "succeeded", str(part.dtype).removeprefix("torch."), tuple(part.shape),
                raw if self.output_mode == "tensor" else None, hashlib.sha256(raw).hexdigest()))
        self._slots[handle.slot_id].busy = False
        del self._active[handle.slot_id]
        st = handle.staged
        forward_ms = sum(a.elapsed_time(b) for a, b in st.stage_events) if st else ev["fwd0"].elapsed_time(ev["fwd1"])
        return Completion(
            handle.batch.batch_id, handle.batch.slot, tuple(results), handle.received_ns, handle.launch_start_ns,
            handle.launch_end_ns, observed, _NOW(), cuda_forward_ms=forward_ms,
            cuda_h2d_ms=ev["h2d0"].elapsed_time(ev["h2d1"]) if handle.has_h2d else None,
            cuda_d2h_ms=None,  # the d2h copy is not separately bracketed: it follows forward on the same stream
            stages=len(st.stages) if st else 1, hold_ms=round(st.hold_ns / 1e6, 3) if st else 0.0,
            forced_releases=st.forced_releases if st else 0)

    def burn(self, seconds: float) -> int:
        """Keep the GPU busy so clocks and power state are up before measurement starts. No outputs are produced
        and nothing is recorded as a request. Quiescent use only."""
        if self._active:
            raise RuntimeError("burn requires an idle backend")
        spec, module = next(iter(self._models.values()))
        slot = next(iter(self._slots.values()))
        bufs = max((b for k, b in slot.buffers.items() if k[0] == spec.id), key=lambda b: b.dev_in.shape[0])
        end, n = time.monotonic() + seconds, 0
        while time.monotonic() < end:
            with torch.cuda.stream(slot.stream), torch.inference_mode():
                for _ in range(4):
                    module(bufs.dev_in)
            slot.stream.synchronize()
            n += 4
        return n

    # ---- introspection ----
    def memory_snapshot(self) -> MemorySnapshot:
        free, total = torch.cuda.mem_get_info(self.device)
        return MemorySnapshot(torch.cuda.memory_allocated(self.device), torch.cuda.memory_reserved(self.device), free,
                              total, torch.cuda.max_memory_allocated(self.device),
                              torch.cuda.max_memory_reserved(self.device))
