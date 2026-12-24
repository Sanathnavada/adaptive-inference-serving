"""Message envelope and bounded channels between the controller and a worker process.

Trusted internal serialization only (multiprocessing pickling between our own processes on one host); nothing
from a network client is ever unpickled. Every message carries the worker generation so a restarted worker's
late messages cannot satisfy new work."""

import queue
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 1

# controller -> worker
EXECUTE, LOAD, UNLOAD, STOP, PING, BURN = "EXECUTE", "LOAD", "UNLOAD", "STOP", "PING", "BURN"
COMMANDS = frozenset({EXECUTE, LOAD, UNLOAD, STOP, PING, BURN})
# worker -> controller
READY, ACK, LAUNCH, COMPLETE, ERROR, HEARTBEAT, STOPPED = (
    "READY", "ACK", "LAUNCH", "COMPLETE", "ERROR", "HEARTBEAT", "STOPPED")
EVENTS = frozenset({READY, ACK, LAUNCH, COMPLETE, ERROR, HEARTBEAT, STOPPED})


def envelope(kind: str, generation: int, command_id: int = 0, batch_id: str | None = None, **payload: Any) -> dict:
    return {"v": SCHEMA_VERSION, "kind": kind, "command_id": command_id, "gen": generation, "batch_id": batch_id,
            "payload": payload}


def validate_envelope(msg: Any, allowed: frozenset[str]) -> str | None:
    """Return a reason the message is malformed, or None if it is acceptable."""
    if not isinstance(msg, dict):
        return "not a dict"
    if msg.get("v") != SCHEMA_VERSION:
        return f"unsupported version {msg.get('v')!r}"
    if msg.get("kind") not in allowed:
        return f"unexpected kind {msg.get('kind')!r}"
    if not isinstance(msg.get("gen"), int) or not isinstance(msg.get("payload"), dict):
        return "bad gen or payload"
    return None


@dataclass
class BoundedOutbox:
    """Non-blocking bounded send queue. try_put never blocks the scheduler: a full box returns False."""

    capacity: int
    _q: queue.Queue = field(init=False)

    def __post_init__(self) -> None:
        self._q = queue.Queue(maxsize=self.capacity)

    def try_put(self, item: Any) -> bool:
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            return False

    def get(self, timeout: float) -> Any:
        return self._q.get(timeout=timeout)

    def depth(self) -> int:
        return self._q.qsize()  # advisory only
