"""Request ledger: single-writer record of every offered request and its one terminal outcome.

The scheduler actor is the only caller. Illegal transitions raise, so a request can never be
counted twice, completed before dispatch, or lose its slot silently."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from adaptive_inference_serving.errors import LedgerError
from adaptive_inference_serving.types import TERMINAL_STATES, TRANSITIONS, Request, RequestState, Result, SlotKey

S = RequestState


class EventSink(Protocol):
    def append(self, kind: str, t_ns: int, request_ids: Sequence[str] = (), **fields) -> None: ...


@dataclass(slots=True)
class LedgerEntry:
    request: Request
    state: RequestState = S.OFFERED
    admitted_ns: int | None = None
    dispatch_ns: int | None = None
    batch_id: str | None = None
    slot: SlotKey | None = None
    terminal_ns: int | None = None
    error_code: str | None = None
    client_abandoned: bool = False
    deadline_met: bool | None = None


@dataclass(slots=True)
class Ledger:
    sink: EventSink | None = None
    retain_terminal: bool = True  # False in serve mode: finished rows are dropped once their result is delivered
    _entries: dict[str, LedgerEntry] = field(default_factory=dict)
    _outstanding: int = 0  # admitted and not yet terminal
    _counts: dict[RequestState, int] = field(default_factory=lambda: {s: 0 for s in S})  # cumulative, survives release

    # ---- queries ----
    def get(self, request_id: str) -> LedgerEntry:
        try:
            return self._entries[request_id]
        except KeyError:
            raise LedgerError(f"unknown request {request_id}") from None

    @property
    def outstanding(self) -> int:
        return self._outstanding

    def counts(self) -> dict[str, int]:
        return {s.value: n for s, n in self._counts.items()}

    @property
    def retained(self) -> int:
        return len(self._entries)

    def release(self, request_id: str) -> None:
        """Drop a finished row (serve mode). Counts stay; an id may then be offered again."""
        if self.retain_terminal:
            return
        e = self._entries.get(request_id)
        if e is not None and e.state in TERMINAL_STATES:
            del self._entries[request_id]

    # ---- transitions ----
    def _move(self, e: LedgerEntry, to: RequestState, now: int) -> None:
        if to not in TRANSITIONS.get(e.state, frozenset()):
            raise LedgerError(f"{e.request.request_id}: illegal {e.state} -> {to}")
        self._counts[e.state] -= 1
        self._counts[to] += 1
        e.state = to
        if to in TERMINAL_STATES:
            e.terminal_ns = now

    def _emit(self, kind: str, now: int, ids: Sequence[str], **fields) -> None:
        if self.sink is not None:
            self.sink.append(kind, now, ids, **fields)

    def offer(self, req: Request, now: int) -> None:
        if req.request_id in self._entries:
            raise LedgerError(f"duplicate request id {req.request_id}")
        self._entries[req.request_id] = LedgerEntry(req)
        self._counts[S.OFFERED] += 1
        self._emit("offered", now, [req.request_id], data={
            "model_id": req.model.model_id, "traffic_class": req.traffic_class.value, "samples": req.samples,
            "intended_ns": req.intended_ns, "deadline_ns": req.deadline_ns,
        })

    def admit(self, request_id: str, now: int) -> None:
        e = self.get(request_id)
        self._move(e, S.QUEUED, now)
        e.admitted_ns = now
        self._outstanding += 1
        self._emit("admitted", now, [request_id])

    def reject(self, request_id: str, reason: str, now: int) -> None:
        e = self.get(request_id)
        self._move(e, S.REJECTED, now)
        e.error_code = reason
        self._emit("rejected", now, [request_id], data={"reason": reason})

    def dispatch(self, request_ids: Sequence[str], batch_id: str, slot: SlotKey, now: int, **fields) -> None:
        entries = [self.get(i) for i in request_ids]
        for e in entries:  # validate all before mutating any
            if S.DISPATCHED not in TRANSITIONS.get(e.state, frozenset()):
                raise LedgerError(f"{e.request.request_id}: cannot dispatch from {e.state}")
        for e in entries:
            self._move(e, S.DISPATCHED, now)
            e.dispatch_ns, e.batch_id, e.slot = now, batch_id, slot
        self._emit("dispatch", now, list(request_ids), batch_id=batch_id,
                   worker={"device_uuid": slot.device_uuid, "generation": slot.generation, "slot_id": slot.slot_id},
                   **fields)

    def complete(self, result: Result, now: int) -> None:
        e = self.get(result.request_id)
        to = S.SUCCEEDED if result.status == "succeeded" else S.FAILED
        self._move(e, to, now)
        self._outstanding -= 1
        e.error_code = result.error_code
        dl = e.request.deadline_ns
        if to is S.SUCCEEDED and dl is not None:
            e.deadline_met = now <= dl
        self._emit("result", now, [result.request_id], batch_id=e.batch_id,
                   data={"status": result.status, "error_code": result.error_code})

    def expire(self, request_id: str, now: int) -> None:
        e = self.get(request_id)
        self._move(e, S.EXPIRED, now)
        self._outstanding -= 1
        self._emit("expired", now, [request_id])

    def cancel(self, request_id: str, now: int) -> bool:
        """Cancel a queued request. A dispatched one keeps its slot and is only marked abandoned."""
        e = self.get(request_id)
        if e.state is S.QUEUED:
            self._move(e, S.CANCELED, now)
            self._outstanding -= 1
            self._emit("canceled", now, [request_id])
            return True
        if e.state is S.DISPATCHED:
            self.mark_abandoned(request_id, now)
        return False

    def mark_abandoned(self, request_id: str, now: int) -> None:
        e = self.get(request_id)
        if e.state in TERMINAL_STATES or e.client_abandoned:
            return
        e.client_abandoned = True
        self._emit("abandoned", now, [request_id])

    def cutoff(self, now: int) -> list[str]:
        """Report requests still unresolved at the reporting cutoff. Does not fabricate outcomes."""
        ids = sorted(i for i, e in self._entries.items() if e.state not in TERMINAL_STATES)
        self._emit("cutoff", now, ids, data={"unfinished": len(ids)})
        return ids
