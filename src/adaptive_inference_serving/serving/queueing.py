"""Bounded per-(model, class) queues. Critical requests are ordered earliest-deadline-first, background by
arrival. Each queue holds at most `max_per_key` requests, so sorted-list insertion and removal stay cheap."""

import bisect
from dataclasses import dataclass

from adaptive_inference_serving.types import Request, TrafficClass

INF = float("inf")
QueueKey = tuple[str, str]  # (model_id, traffic_class value)


@dataclass(frozen=True, slots=True)
class Queued:
    request: Request
    seq: int  # global admission order, the FIFO tie-break
    admitted_ns: int

    @property
    def key(self) -> QueueKey:
        return (self.request.model.model_id, self.request.traffic_class.value)

    @property
    def sort_key(self) -> tuple[float, int]:
        if self.request.traffic_class is TrafficClass.CRITICAL and self.request.deadline_ns is not None:
            return (self.request.deadline_ns, self.seq)
        if self.request.traffic_class is TrafficClass.CRITICAL:
            return (INF, self.seq)
        return (0, self.seq)


class QueueSet:
    def __init__(self, max_per_key: int) -> None:
        self._max = max_per_key
        self._lists: dict[QueueKey, list[tuple[tuple[float, int], str]]] = {}
        self._items: dict[str, Queued] = {}

    def enqueue(self, item: Queued) -> bool:
        lst = self._lists.setdefault(item.key, [])
        if len(lst) >= self._max:
            return False
        bisect.insort(lst, (item.sort_key, item.request.request_id))
        self._items[item.request.request_id] = item
        return True

    def depth(self, key: QueueKey) -> int:
        return len(self._lists.get(key, ()))

    def total(self) -> int:
        return len(self._items)

    def keys(self) -> list[QueueKey]:
        return sorted(k for k, v in self._lists.items() if v)

    def ordered(self, key: QueueKey) -> list[Queued]:
        return [self._items[rid] for _, rid in self._lists.get(key, ())]

    def get(self, request_id: str) -> Queued | None:
        return self._items.get(request_id)

    def remove(self, request_ids) -> None:
        for rid in request_ids:
            item = self._items.pop(rid)
            self._lists[item.key].remove((item.sort_key, rid))

    def expired(self, now: int, drop_past_deadline: bool, residence_ns: int) -> list[tuple[str, str]]:
        """(request_id, reason) for queued requests past their deadline (if enabled) or the hard residence cap."""
        out = []
        for rid, it in self._items.items():
            dl = it.request.deadline_ns
            if now - it.admitted_ns > residence_ns:
                out.append((rid, "queue_timeout"))
            elif drop_past_deadline and dl is not None and now > dl:
                out.append((rid, "deadline_expired"))
        return sorted(out)

    def next_expiry_ns(self, drop_past_deadline: bool, residence_ns: int) -> int | None:
        times = []
        for it in self._items.values():
            times.append(it.admitted_ns + residence_ns + 1)
            if drop_past_deadline and it.request.deadline_ns is not None:
                times.append(it.request.deadline_ns + 1)
        return min(times) if times else None
