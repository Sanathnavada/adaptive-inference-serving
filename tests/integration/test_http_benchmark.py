import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.bench.live import run_live
from adaptive_inference_serving.config import load_run_config, load_scenario
from adaptive_inference_serving.observe.derive import derive_run, load_events
from adaptive_inference_serving.observe.validate import validate_run
from adaptive_inference_serving.runtime.fake_worker import FakeModelCost, FakeWorkerSpec
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.policies import PolicyConfig

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = """
name = "http_short"
duration_s = 4.0
warmup_s = 1.0
drain_timeout_s = 4.0
[[traffic]]
model_id = "mobilenet_v3_large"
traffic_class = "critical"
distribution = "poisson"
rate_per_s = 15.0
request_samples = 16
deadline_ms = 50.0
[[traffic]]
model_id = "resnet50"
traffic_class = "background"
distribution = "poisson"
rate_per_s = 12.0
request_samples = 8
"""


class HttpBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "s.toml").write_text(SCENARIO)
        self.cfg = load_run_config(ROOT / "configs/fake.toml")
        self.registry = ModelRegistry.load(self.cfg.model_registry)
        self.scenario = load_scenario(self.tmp / "s.toml")

    def run_http(self, cfg=None, **kw):
        return run_live(cfg or self.cfg, self.scenario, self.registry, 11, self.tmp / "run", PolicyConfig("static_gate"),
                        ingress="http", **kw)

    def test_http_run_goes_through_the_serving_path_and_validates(self):
        summary = self.run_http()
        manifest = json.loads((self.tmp / "run/manifest.json").read_text())
        self.assertEqual((manifest["status"], manifest["ingress"]), ("complete", "http"))
        self.assertEqual(validate_run(self.tmp / "run"), [])
        outcomes = [json.loads(line) for line in (self.tmp / "run/client_outcomes.jsonl").read_text().splitlines()]
        run = derive_run(load_events(self.tmp / "run/events.jsonl"))
        self.assertEqual(len(outcomes), len(run.rows))  # every offered request was sent by the HTTP client and recorded
        self.assertTrue(all(o["status_code"] == 200 for o in outcomes))
        self.assertEqual(manifest["quality"]["http_refused"], 0)
        self.assertGreater(summary["classes"]["critical"]["offered"], 0)

    def test_deadline_is_anchored_to_the_planned_time_not_the_http_arrival(self):
        self.run_http()
        run = derive_run(load_events(self.tmp / "run/events.jsonl"))
        lags = [(r.offered_ns - r.intended_ns) / 1e6 for r in run.rows.values()]
        self.assertTrue(all(lag >= 0 for lag in lags))
        self.assertLess(sorted(lags)[len(lags) // 2], 25.0)  # median transit on loopback is a few ms

    def test_arrivals_the_client_has_to_refuse_make_the_run_invalid(self):
        slow = dataclasses.replace(FakeWorkerSpec.default(), costs={
            k: FakeModelCost(300_000_000, 0) for k in FakeWorkerSpec.default().costs})
        cfg = dataclasses.replace(self.cfg, max_outstanding=2)
        self.run_http(cfg, fake_spec=slow)
        manifest = json.loads((self.tmp / "run/manifest.json").read_text())
        self.assertGreater(manifest["quality"]["http_refused"], 0)
        self.assertEqual(manifest["status"], "invalid")
        self.assertIn("refused or lost arrivals", manifest["invalidation_reason"])

    def test_closed_loop_streams_cannot_use_http(self):
        scenario = dataclasses.replace(self.scenario, traffic=[
            dataclasses.replace(self.scenario.traffic[1], closed_loop=True)])
        from adaptive_inference_serving.errors import ConfigError
        with self.assertRaisesRegex(ConfigError, "closed-loop"):
            run_live(self.cfg, scenario, self.registry, 1, self.tmp / "x", PolicyConfig("uncontrolled"), ingress="http")


if __name__ == "__main__":
    unittest.main()
