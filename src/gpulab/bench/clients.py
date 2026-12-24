"""Client adapters for the arrival producer. Each exposes `sink(arrival, intended_ns, actual_ns) -> bool` and never
blocks the producer: the HTTP client hands work to a bounded thread pool and counts what it had to refuse."""

import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from gpulab.bench.trace import Arrival


@dataclass(frozen=True, slots=True)
class HttpOutcome:
    request_id: str
    status_code: int | None  # None: transport failure
    intended_to_response_ms: float | None
    server_total_ms: float | None
    deadline_met: bool | None
    error_code: str | None


class HttpClient:
    """Sends each arrival as POST /v1/infer on loopback. The server deadline is the remaining time to the
    intended deadline, so a late arrival does not get extra budget. Outstanding requests are capped; an arrival
    that finds the cap reached is counted in `refused`, not queued without bound."""

    def __init__(self, host: str, port: int, max_outstanding: int = 64, workers: int = 32, timeout_s: float = 30.0,
                 output_mode: str = "digest") -> None:
        self._host, self._port, self._timeout, self._mode = host, port, timeout_s, output_mode
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="http-client")
        self._slots = threading.BoundedSemaphore(max_outstanding)
        self._lock = threading.Lock()
        self.outcomes: list[HttpOutcome] = []
        self.refused: list[str] = []

    def sink(self, a: Arrival, intended_ns: int, actual_ns: int) -> bool:
        if not self._slots.acquire(blocking=False):
            self.refused.append(a.request_id)
            return False
        self._pool.submit(self._send, a, intended_ns)
        return True

    def _send(self, a: Arrival, intended_ns: int) -> None:
        try:
            body = {"model_id": a.model_id, "input": {"kind": "fixture", "fixture_id": "image_224", "seed": a.fixture_seed},
                    "samples": a.samples, "traffic_class": a.traffic_class, "request_id": a.request_id,
                    "output_mode": self._mode}
            if a.deadline_ms is not None:
                body["deadline_ms"] = max(1.0, a.deadline_ms - (time.monotonic_ns() - intended_ns) / 1e6)
            conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)
            try:
                conn.request("POST", "/v1/infer", json.dumps(body), {"content-type": "application/json"})
                resp = conn.getresponse()
                payload = json.loads(resp.read() or b"{}")
            finally:
                conn.close()
            done = (time.monotonic_ns() - intended_ns) / 1e6
            ok = resp.status == 200
            out = HttpOutcome(a.request_id, resp.status, done, payload.get("timing_ms", {}).get("total") if ok else None,
                              payload.get("deadline_met") if ok else None, None if ok else payload.get("code"))
        except (OSError, ValueError, http.client.HTTPException):
            out = HttpOutcome(a.request_id, None, None, None, None, "transport_error")
        finally:
            self._slots.release()
        with self._lock:
            self.outcomes.append(out)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
