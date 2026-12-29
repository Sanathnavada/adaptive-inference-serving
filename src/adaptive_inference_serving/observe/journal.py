"""Single-writer append-only event journal (events.jsonl, schema v1).

If the bounded queue overflows or a write fails the run is invalid: events are never dropped
silently. `seq` is the writer's order, not physical execution order."""

import json
import os
import queue
import threading
from collections.abc import Sequence
from pathlib import Path

from adaptive_inference_serving.errors import JournalError

SCHEMA_VERSION = 1
_STOP = object()


class Journal:
    def __init__(self, path: str | Path, run_id: str, capacity: int = 100_000, segment_bytes: int | None = None,
                 max_segments: int | None = None) -> None:
        """`segment_bytes` rotates to `events.0001.jsonl`, ... (seq continues). `max_segments` deletes the oldest
        segment beyond the cap and counts it in `dropped_segments`; leave both unset for benchmark runs."""
        self._path, self._run_id = Path(path), run_id
        self._segment_bytes, self._max_segments = segment_bytes, max_segments
        self._segments: list[Path] = [self._path]
        self.dropped_segments = 0
        self._q: queue.Queue = queue.Queue(maxsize=capacity)
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._writer, name="journal-writer", daemon=True)
        self._thread.start()

    def append(self, kind: str, t_ns: int, request_ids: Sequence[str] = (), *, batch_id: str | None = None,
               decision_id: str | None = None, worker: dict | None = None, data: dict | None = None) -> None:
        if self._error is not None:
            raise JournalError(f"journal writer failed: {self._error}")
        if self._closed:
            raise JournalError("journal is closed")
        event = {"kind": kind, "t_ns": t_ns, "request_ids": list(request_ids), "batch_id": batch_id,
                 "decision_id": decision_id, "worker": worker, "data": data or {}}
        try:
            self._q.put_nowait(event)
        except queue.Full:
            self._error = JournalError("journal queue full; events would be lost")
            raise self._error from None

    def _writer(self) -> None:
        try:
            f = open(self._path, "w", encoding="utf-8")
            try:
                seq = 0
                while (item := self._q.get()) is not _STOP:
                    line = {"schema_version": SCHEMA_VERSION, "run_id": self._run_id, "seq": seq, **item}
                    f.write(json.dumps(line, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                    seq += 1
                    if self._segment_bytes and f.tell() >= self._segment_bytes:
                        f = self._rotate(f)
                f.flush()
                os.fsync(f.fileno())
            finally:
                f.close()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc

    def _rotate(self, f):
        f.flush()
        os.fsync(f.fileno())
        f.close()
        nxt = self._path.with_name(f"{self._path.stem}.{len(self._segments) + self.dropped_segments:04d}.jsonl")
        self._segments.append(nxt)
        if self._max_segments and len(self._segments) > self._max_segments:
            self._segments.pop(0).unlink()
            self.dropped_segments += 1
        return open(nxt, "w", encoding="utf-8")

    @property
    def segment_paths(self) -> list[Path]:
        return list(self._segments)

    def close(self) -> None:
        """Flush and fsync. Raises JournalError if any event failed to be written."""
        if not self._closed:
            self._closed = True
            self._q.put(_STOP)
        self._thread.join()
        if self._error is not None:
            raise JournalError(f"journal failed: {self._error}")
