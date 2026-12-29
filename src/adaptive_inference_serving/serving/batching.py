"""Batch planning: an order-preserving prefix of one queue, never mutating it. The scheduler commits a
proposal only after a slot is reserved. A queue whose head must wait yields the time it becomes eligible,
so the scheduler arms a timer instead of polling."""

from dataclasses import dataclass

from adaptive_inference_serving.runtime.models import ModelSpec
from adaptive_inference_serving.serving.queueing import Queued


@dataclass(frozen=True, slots=True)
class BatchLimits:
    max_samples: int
    wait_ns: int


@dataclass(frozen=True, slots=True)
class Proposal:
    model_id: str
    traffic_class: str
    request_ids: tuple[str, ...]
    total_samples: int
    earliest_deadline_ns: int | None
    oldest_admitted_ns: int
    head_seq: int
    flush_reason: str  # full | max_wait | deadline | immediate | no_batch


@dataclass(frozen=True, slots=True)
class Wait:
    wake_ns: int


def plan_batch(spec: ModelSpec, items: list[Queued], limits: BatchLimits, now: int,
               service_est_ns: int = 0) -> Proposal | Wait | None:
    if not items:
        return None
    head = items[0].request.samples
    # The cap never drops below the head request: a logical request is never split.
    cap = max(min(limits.max_samples, max(spec.allowed_batches)), head)
    take: list[Queued] = []
    total = 0
    for it in items:
        if total + it.request.samples > cap:
            break
        take.append(it)
        total += it.request.samples
    while len(take) > 1 and total not in spec.allowed_batches:  # only supported physical batch sizes
        total -= take.pop().request.samples
    nxt = items[len(take)] if len(take) < len(items) else None
    full = total >= cap or (nxt is not None and total + nxt.request.samples > cap)
    oldest = min(t.admitted_ns for t in take)
    deadlines = [t.request.deadline_ns for t in take if t.request.deadline_ns is not None]
    earliest = min(deadlines) if deadlines else None

    def proposal(reason: str) -> Proposal:
        return Proposal(spec.id, items[0].request.traffic_class.value, tuple(t.request.request_id for t in take),
                        total, earliest, oldest, items[0].seq, reason)

    if cap <= head:
        return proposal("no_batch")  # explicit no-batching: the cap is the head request itself
    if limits.wait_ns <= 0:
        return proposal("immediate")  # no waiting, but whatever is already queued still merges
    if full:
        return proposal("full")
    if now - oldest >= limits.wait_ns:
        return proposal("max_wait")
    if earliest is not None and earliest - now <= service_est_ns:
        return proposal("deadline")
    wake = oldest + limits.wait_ns
    if earliest is not None:
        wake = min(wake, earliest - service_est_ns)
    return Wait(max(wake, now + 1))
