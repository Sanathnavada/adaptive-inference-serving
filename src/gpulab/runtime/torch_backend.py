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

from gpulab.runtime.backend import MemorySnapshot, ResidencyInfo
from gpulab.runtime.memory import ModelFootprint
from gpulab.runtime.fixtures import FixtureProvider
from gpulab.runtime.models import ModelSpec
from gpulab.types import Batch, Completion, ModelKey, Result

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
    stream: torch.cuda.Stream
    buffers: dict[tuple[str, int], _SlotBuffers] = field(default_factory=dict)  # (model_id, samples)
    busy: bool = False


@dataclass(slots=True)
class LaunchHandle:
    batch: Batch
    slot_id: int
    model_id: str
    ev: dict[str, torch.cuda.Event]
    dev_in: torch.Tensor
    dev_out: torch.Tensor
    host_out: torch.Tensor
    received_ns: int
    launch_start_ns: int
    launch_end_ns: int
    has_h2d: bool


class TorchBackend:
    def __init__(self, fixture_mode: str = "host", output_mode: str = "digest", same_instance_overlap: bool = False,
                 fixture_pool: int = 8) -> None:
        assert fixture_mode in {"host", "resident"} and output_mode in {"tensor", "digest"}
        self.fixture_mode, self.output_mode, self.same_instance_overlap = fixture_mode, output_mode, same_instance_overlap
        self.fixtures = FixtureProvider(pool_size=fixture_pool)
        self.device: torch.device | None = None
        self.generation = 1
        self.device_uuid = ""
        self._slots: list[_Slot] = []
        self._models: dict[str, tuple[ModelSpec, nn.Module]] = {}
        self._active: dict[int, LaunchHandle] = {}
        self.pinned_ok = True

    # ---- lifecycle ----
    def prepare(self, device_index: int, slot_count: int, generation: int = 1) -> None:
        torch.cuda.init()
        self.device = torch.device("cuda", device_index)
        torch.cuda.set_device(self.device)
        # Math flags are part of the experiment: pin them so results do not depend on library defaults.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.generation = generation
        self.device_uuid = str(torch.cuda.get_device_properties(device_index).uuid)
        self._slots = [_Slot(torch.cuda.Stream(device=self.device)) for _ in range(slot_count)]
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
        for slot in self._slots:
            for n in sample_counts:
                with torch.cuda.stream(slot.stream):
                    # Buffers are ordinary tensors (allocated outside inference mode) so they can be refilled in place.
                    x = torch.zeros((n, *shape), dtype=dtype, device=self.device)
                    with torch.inference_mode():
                        for _ in range(2):
                            y = module(x)
                    host_out = torch.empty(y.shape, dtype=y.dtype, pin_memory=self.pinned_ok)
                    host_in = None if self.fixture_mode == "resident" else torch.empty(
                        (n, *shape), dtype=dtype, pin_memory=self.pinned_ok)
                    slot.buffers[(spec.id, n)] = _SlotBuffers(host_in, x, host_out)
                slot.stream.synchronize()  # waits for this stream only
                del y

    def measure_footprint(self, model_key: ModelKey, sample_counts: list[int]) -> ModelFootprint:
        """Peak extra allocation of one executing batch over the resident weights. Needs a quiescent device:
        peak counters are reset, so call it only in calibration, never beside live work."""
        if self._active:
            raise RuntimeError("measure_footprint requires an idle backend")
        spec, module = self._models[model_key.model_id]
        slot = self._slots[0]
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
        for slot in self._slots:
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
        ev = {k: torch.cuda.Event(enable_timing=True) for k in ("fwd0", "fwd1", "done")}
        has_h2d = bufs.host_in is not None
        if has_h2d:
            ev["h2d0"], ev["h2d1"] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device), torch.cuda.stream(slot.stream), torch.inference_mode():
            if has_h2d:
                ev["h2d0"].record(slot.stream)
                bufs.dev_in.copy_(bufs.host_in, non_blocking=self.pinned_ok)
                ev["h2d1"].record(slot.stream)
            ev["fwd0"].record(slot.stream)
            y = module(bufs.dev_in)
            ev["fwd1"].record(slot.stream)
            bufs.host_out.copy_(y, non_blocking=self.pinned_ok)
            ev["done"].record(slot.stream)
        launch_end = _NOW()
        slot.busy = True
        handle = LaunchHandle(batch, slot_id, mid, ev, bufs.dev_in, y, bufs.host_out, received, launch_start,
                              launch_end, has_h2d)
        self._active[slot_id] = handle
        return handle

    def poll(self, handle: LaunchHandle) -> Completion | None:
        if not handle.ev["done"].query():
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
        return Completion(
            handle.batch.batch_id, handle.batch.slot, tuple(results), handle.received_ns, handle.launch_start_ns,
            handle.launch_end_ns, observed, _NOW(), cuda_forward_ms=ev["fwd0"].elapsed_time(ev["fwd1"]),
            cuda_h2d_ms=ev["h2d0"].elapsed_time(ev["h2d1"]) if handle.has_h2d else None,
            cuda_d2h_ms=None)  # the d2h copy is not separately bracketed: it follows forward on the same stream

    # ---- introspection ----
    def memory_snapshot(self) -> MemorySnapshot:
        free, total = torch.cuda.mem_get_info(self.device)
        return MemorySnapshot(torch.cuda.memory_allocated(self.device), torch.cuda.memory_reserved(self.device), free,
                              total, torch.cuda.max_memory_allocated(self.device),
                              torch.cuda.max_memory_reserved(self.device))
