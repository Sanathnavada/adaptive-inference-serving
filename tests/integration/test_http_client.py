import tempfile
import threading
import time
import unittest
from pathlib import Path

import uvicorn

from adaptive_inference_serving.bench.clients import HttpClient
from adaptive_inference_serving.bench.trace import Arrival
from adaptive_inference_serving.config import load_run_config
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.api import create_app
from adaptive_inference_serving.serving.policies import PolicyConfig

ROOT = Path(__file__).resolve().parents[2]


class HttpClientTest(unittest.TestCase):
    def serve(self, port):
        cfg = load_run_config(ROOT / "configs/fake.toml")
        app = create_app(cfg, ModelRegistry.load(cfg.model_registry), PolicyConfig("uncontrolled"),
                         Path(tempfile.mkdtemp()) / "run", "fake")
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", loop="asyncio",
                                               http="h11"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        while not server.started:
            time.sleep(0.05)
        self.addCleanup(lambda: (setattr(server, "should_exit", True), th.join(30)))

    def arrival(self, i, model="mobilenet_v3_large"):
        return Arrival(0, f"h-{i}", model, 1, "critical", 1000.0, i, 0)

    def test_arrivals_become_requests_and_outcomes_are_recorded(self):
        self.serve(18765)
        c = HttpClient("127.0.0.1", 18765)
        for i in range(6):
            self.assertTrue(c.sink(self.arrival(i), time.monotonic_ns(), time.monotonic_ns()))
        self.assertTrue(c.sink(self.arrival(99, "ghost"), time.monotonic_ns(), time.monotonic_ns()))
        c.close()
        by_id = {o.request_id: o for o in c.outcomes}
        self.assertEqual(len(by_id), 7)
        self.assertTrue(all(by_id[f"h-{i}"].status_code == 200 for i in range(6)))
        self.assertEqual((by_id["h-99"].status_code, by_id["h-99"].error_code), (404, "unknown_model"))
        self.assertEqual(c.refused, [])

    def test_outstanding_cap_refuses_instead_of_blocking_the_producer(self):
        c = HttpClient("127.0.0.1", 1, max_outstanding=1, workers=1, timeout_s=1.0)  # nothing listens on port 1
        t = time.monotonic()
        results = [c.sink(self.arrival(i), 0, 0) for i in range(20)]
        self.assertLess(time.monotonic() - t, 1.0)  # never waits for a response
        c.close()
        self.assertIn(False, results)
        self.assertEqual(len(c.refused), results.count(False))
        self.assertTrue(all(o.error_code == "transport_error" for o in c.outcomes))


if __name__ == "__main__":
    unittest.main()
