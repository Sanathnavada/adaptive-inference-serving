"""Deterministic fake worker for CPU logic tests only. Durations and the directional co-run penalty
are made-up truths of the fake; runs using it are labelled execution_kind=cpu_fake and never reported
as performance."""

from dataclasses import dataclass, field

from gpulab.runtime.backend import MemorySnapshot, ResidencyInfo
from gpulab.runtime.models import ModelSpec
from gpulab.types import Batch, Completion, ModelKey, Result, SlotKey


@dataclass(frozen=True)
class FakeModelCost:
    base_ns: int
    per_sample_ns: int


@dataclass(frozen=True)
class FakeWorkerSpec:
    costs: dict[str, FakeModelCost]
    # (victim_model, partner_model) -> multiplier on the victim's service when launched next to the partner.
    pair_penalty: dict[tuple[str, str], float] = field(default_factory=dict)
    fail_request_ids: frozenset[str] = frozenset()

    @staticmethod
    def default() -> "FakeWorkerSpec":
        ms = 1_000_000
        return FakeWorkerSpec(
            costs={"mobilenet_v3_large": FakeModelCost(2 * ms, 1 * ms), "resnet50": FakeModelCost(4 * ms, 5 * ms // 2),
                   "encoder6": FakeModelCost(8 * ms, 12 * ms)},
            pair_penalty={("mobilenet_v3_large", "resnet50"): 2.4, ("resnet50", "mobilenet_v3_large"): 1.2,
                          ("encoder6", "resnet50"): 1.5, ("resnet50", "encoder6"): 1.5},
        )


class FakeWorker:
    def __init__(self, device_uuid: str, spec: FakeWorkerSpec, slots: int, generation: int = 1) -> None:
        self.device_uuid, self.spec, self.generation = device_uuid, spec, generation
        self._slots: list[tuple[str, str] | None] = [None] * slots  # (batch_id, model_id) per busy slot

    def slot_key(self, slot_id: int) -> SlotKey:
        return SlotKey(self.device_uuid, self.generation, slot_id)

    def free_slot(self) -> int | None:
        return next((i for i, s in enumerate(self._slots) if s is None), None)

    def submit(self, batch: Batch, now_ns: int) -> int:
        """Occupy the batch's slot and return its completion time."""
        sid = batch.slot.slot_id
        if self._slots[sid] is not None or batch.slot.generation != self.generation:
            raise RuntimeError("slot busy or stale generation")
        model = batch.model.model_id
        cost = self.spec.costs[model]
        service = cost.base_ns + cost.per_sample_ns * batch.total_samples
        for other in self._slots:
            if other is not None:
                service = round(service * self.spec.pair_penalty.get((model, other[1]), 1.0))
        self._slots[sid] = (batch.batch_id, model)
        return now_ns + service

    def finish(self, batch: Batch, now_ns: int) -> Completion:
        self._slots[batch.slot.slot_id] = None
        results = tuple(
            Result(r.request_id, "failed", error_code="fake_failure") if r.request_id in self.spec.fail_request_ids
            else Result(r.request_id, "succeeded")
            for r in batch.requests)
        return Completion(batch.batch_id, batch.slot, results, worker_received_ns=batch.dispatch_ns,
                          launch_start_ns=batch.dispatch_ns, launch_end_ns=batch.dispatch_ns,
                          gpu_done_observed_ns=now_ns, result_ready_ns=now_ns)


def _fake_result(r) -> Result:
    """A tiny deterministic output so the API path can be tested end to end without a GPU."""
    import hashlib
    import struct

    raw = struct.pack(f"<{4 * r.samples}f", *([float(r.samples)] * (4 * r.samples)))
    return Result(r.request_id, "succeeded", "float32", (r.samples, 4), raw, hashlib.sha256(raw).hexdigest())


class FakeBackend:
    """Real-time fake behind the ExecutionBackend interface, so worker processes and IPC can be tested on a
    CPU-only machine with the exact protocol the CUDA worker uses. Completion is wall-clock based."""

    def __init__(self, spec: FakeWorkerSpec | None = None, device_label: str = "fake-gpu-0") -> None:
        import time

        self._now = time.monotonic_ns
        self.spec = spec or FakeWorkerSpec.default()
        self.device_uuid = device_label
        self.generation = 1
        self._slots: dict[int, tuple[Batch, int, int]] = {}  # slot -> (batch, done_ns, received_ns)
        self._loaded: set[str] = set()

    def prepare(self, device_index: int, slot_ids: tuple[int, ...], generation: int = 1,
                stream_priorities: dict[str, int] | None = None) -> None:
        self.device_uuid, self.generation, self.slot_ids = f"fake-gpu-{device_index}", generation, slot_ids
        self.stream_priorities = dict(stream_priorities or {})

    def load(self, model_spec: ModelSpec) -> ResidencyInfo:
        self._loaded.add(model_spec.id)
        return ResidencyInfo(model_spec.key, "fake", 0, 0)

    def warm(self, model_key: ModelKey, sample_counts: list[int]) -> None:
        pass

    def submit(self, batch: Batch, slot_id: int) -> int:
        received = self._now()
        if slot_id in self._slots:
            raise RuntimeError(f"slot {slot_id} is busy")
        if batch.slot.generation != self.generation:
            raise RuntimeError("stale generation or wrong device in batch slot")
        cost = self.spec.costs[batch.model.model_id]
        busy = [b.model.model_id for b, _, _ in self._slots.values()]
        service = cost.base_ns + cost.per_sample_ns * batch.total_samples
        for other in busy:
            service = round(service * self.spec.pair_penalty.get((batch.model.model_id, other), 1.0))
        self._slots[slot_id] = (batch, received + service, received)
        return slot_id

    def poll(self, handle: int) -> Completion | None:
        batch, done_ns, received = self._slots[handle]
        now = self._now()
        if now < done_ns:
            return None
        del self._slots[handle]
        results = tuple(
            Result(r.request_id, "failed", error_code="fake_failure") if r.request_id in self.spec.fail_request_ids
            else _fake_result(r)
            for r in batch.requests)
        return Completion(batch.batch_id, batch.slot, results, received, received, received, now, now)

    def unload(self, model_key: ModelKey) -> None:
        self._loaded.discard(model_key.model_id)

    def memory_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(0, 0, 1 << 32, 1 << 32, 0, 0)

    def close(self) -> None:
        pass
