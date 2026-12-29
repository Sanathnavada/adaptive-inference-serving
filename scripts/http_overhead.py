"""Direct service path against HTTP on loopback: sequential single-request latency, same service config.

Sequential on purpose: it isolates per-request transport cost (JSON, validation, thread hop, base64) from queueing.
Run with the GPU idle. Usage: python scripts/http_overhead.py --config configs/local.toml --n 200"""

import argparse
import json
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def q(xs, p):
    xs = sorted(xs)
    return xs[max(0, int(p * len(xs)) - 1)]


def stats(xs):
    return {"n": len(xs), "p50_ms": round(statistics.median(xs), 3), "p95_ms": round(q(xs, 0.95), 3),
            "p99_ms": round(q(xs, 0.99), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default="mobilenet_v3_large")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()

    import http.client

    import uvicorn

    from adaptive_inference_serving.bench.run import request_from_arrival
    from adaptive_inference_serving.bench.trace import Arrival
    from adaptive_inference_serving.config import load_run_config
    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.serving.api import create_app
    from adaptive_inference_serving.serving.policies import PolicyConfig
    from adaptive_inference_serving.serving.service import InferenceService

    cfg = load_run_config(a.config)
    reg = ModelRegistry.load(cfg.model_registry)
    backend = "torch" if cfg.execution_kind == "real_cuda" else "fake"
    result = {"config": a.config, "model": a.model, "samples": a.samples}

    svc = InferenceService(cfg, reg, PolicyConfig("fifo_serial"), tempfile.mkdtemp(), "direct", backend)
    svc.start()
    direct = []
    for i in range(a.n + 20):
        arr = Arrival(0, f"d-{i}", a.model, a.samples, "critical", 1000.0, i, 0)
        now = svc.now_ns()
        t = time.perf_counter()
        svc.submit_request(request_from_arrival("direct", arr, reg, now, now)).result(30)
        if i >= 20:
            direct.append((time.perf_counter() - t) * 1e3)
    svc.finish(10)
    result["direct"] = stats(direct)

    for mode in ("digest", "tensor"):
        app = create_app(cfg, reg, PolicyConfig("fifo_serial"), Path(tempfile.mkdtemp()) / "run", backend)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=cfg.server.port, log_level="warning",
                                               loop="asyncio", http="h11"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        while not server.started:
            time.sleep(0.05)
        body = json.dumps({"model_id": a.model, "input": {"kind": "fixture", "fixture_id": "image_224", "seed": 1},
                           "samples": a.samples, "deadline_ms": 1000, "output_mode": mode})
        lat = []
        for i in range(a.n + 20):
            conn = http.client.HTTPConnection("127.0.0.1", cfg.server.port, timeout=30)
            t = time.perf_counter()
            conn.request("POST", "/v1/infer", body, {"content-type": "application/json"})
            r = conn.getresponse()
            r.read()
            if i >= 20:
                lat.append((time.perf_counter() - t) * 1e3)
            conn.close()
            assert r.status == 200, r.status
        server.should_exit = True
        th.join(30)
        result[f"http_{mode}"] = stats(lat)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
