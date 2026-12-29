"""Client adapters for the arrival producer. Each exposes `sink(arrival, intended_ns, actual_ns) -> bool` and never
blocks the producer: the HTTP client hands work to a bounded thread pool and counts what it had to refuse."""

import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from adaptive_inference_serving.bench.trace import Arrival
from adaptive_inference_serving.config import RunConfig
from adaptive_inference_serving.runtime.models import ModelRegistry


@dataclass(frozen=True, slots=True)
class HttpOutcome:
    request_id: str
    status_code: int | None  # None: transport failure
    intended_to_response_ms: float | None
    server_total_ms: float | None
    deadline_met: bool | None
    error_code: str | None


class HttpClient:
    """Sends each arrival as POST /v1/infer on loopback with the full deadline and how late the send is
    (`intended_lag_ms`), so the server anchors the deadline to the intended time and a late send gets no extra
    budget. Outstanding requests are capped; an arrival that finds the cap reached is counted in `refused`, not
    queued without bound."""

    def __init__(self, host: str, port: int, max_outstanding: int = 64, workers: int = 32, timeout_s: float = 30.0,
                 output_mode: str = "digest") -> None:
        self._host, self._port, self._timeout, self._mode = host, port, timeout_s, output_mode
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="http-client")
        self._slots = threading.BoundedSemaphore(max_outstanding)
        self._lock = threading.Lock()
        self.outcomes: list[HttpOutcome] = []
        self.refused: list[str] = []
        self._issued: list[str] = []

    def sink(self, a: Arrival, intended_ns: int, actual_ns: int) -> bool:
        if not self._slots.acquire(blocking=False):
            self.refused.append(a.request_id)
            return False
        with self._lock:
            self._issued.append(a.request_id)
        self._pool.submit(self._send, a, intended_ns)
        return True

    def _send(self, a: Arrival, intended_ns: int) -> None:
        try:
            body = {"model_id": a.model_id, "input": {"kind": "fixture", "fixture_id": "image_224", "seed": a.fixture_seed},
                    "samples": a.samples, "traffic_class": a.traffic_class, "request_id": a.request_id,
                    "output_mode": self._mode}
            if a.deadline_ms is not None:
                body["deadline_ms"] = a.deadline_ms
            body["intended_lag_ms"] = max(0.0, (time.monotonic_ns() - intended_ns) / 1e6)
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

    def outstanding(self) -> int:
        with self._lock:
            return len(self._issued) - len(self.outcomes)

    def close(self) -> None:
        self._pool.shutdown(wait=True)


class LoopbackHttpIngress:
    """The serving app on an ephemeral loopback port over a service the benchmark owns, plus an HttpClient aimed at
    it. The producer's sink is `client.sink`. Importing FastAPI and uvicorn happens here, not at module import."""

    def __init__(self, svc, cfg: RunConfig, registry: ModelRegistry, output_mode: str = "digest") -> None:
        import uvicorn

        from adaptive_inference_serving.serving.api import create_app_for_service

        app = create_app_for_service(svc, cfg, registry)
        self._server = uvicorn.Server(uvicorn.Config(app, host=cfg.server.host, port=0, log_level="warning",
                                                     loop="asyncio", http="h11"))
        self._thread = threading.Thread(target=self._server.run, name="http-ingress", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("HTTP ingress did not start")
            time.sleep(0.02)
        port = self._server.servers[0].sockets[0].getsockname()[1]
        self.client = HttpClient(cfg.server.host, port, max_outstanding=cfg.max_outstanding,
                                 workers=min(128, cfg.max_outstanding), output_mode=output_mode)

    def wait_idle(self, timeout_s: float) -> bool:
        """True when every request the client sent has an outcome."""
        end = time.monotonic() + timeout_s
        while self.client.outstanding() > 0 and time.monotonic() < end:
            time.sleep(0.01)
        return self.client.outstanding() == 0

    def close(self) -> None:
        self.client.close()
        self._server.should_exit = True
        self._thread.join(30)

    def write_outcomes(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for o in sorted(self.client.outcomes, key=lambda x: x.request_id):
                f.write(json.dumps(asdict(o), sort_keys=True, allow_nan=False) + "\n")
