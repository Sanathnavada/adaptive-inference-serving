"""Deterministic fake worker for CPU logic tests only. Durations and the directional co-run penalty
are made-up truths of the fake; runs using it are labelled execution_kind=cpu_fake and never reported
as performance."""

from dataclasses import dataclass, field

from gpulab.types import Batch, Completion, Result, SlotKey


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
