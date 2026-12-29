import base64
import dataclasses
import shutil
import struct
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from adaptive_inference_serving.config import ConfigError, ServerConfig, load_run_config
from adaptive_inference_serving.runtime.fake_worker import FakeModelCost, FakeWorkerSpec
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.api import create_app
from adaptive_inference_serving.serving.policies import PolicyConfig

ROOT = Path(__file__).resolve().parents[2]
REG = ModelRegistry.load(ROOT / "configs/models.toml")
FIXTURE = {"kind": "fixture", "fixture_id": "image_224", "seed": 1}


def body(**over):
    return {"model_id": "mobilenet_v3_large", "input": FIXTURE, "samples": 1, "traffic_class": "critical",
            "deadline_ms": 1000, **over}


class ApiTest(unittest.TestCase):
    def client(self, fake_ms=None, **cfg_over):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg = dataclasses.replace(load_run_config(ROOT / "configs/fake.toml"), **cfg_over)
        spec = None
        if fake_ms is not None:
            spec = dataclasses.replace(FakeWorkerSpec.default(), costs={
                k: FakeModelCost(fake_ms * 1_000_000, 0) for k in FakeWorkerSpec.default().costs})
        app = create_app(cfg, REG, PolicyConfig("uncontrolled"), tmp / "run", "fake", fake_spec=spec)
        c = TestClient(app)
        c.__enter__()
        self.addCleanup(c.__exit__, None, None, None)
        return c

    def test_serve_mode_guards_the_collector_and_sweeps_while_idle(self):
        c = self.client(server=dataclasses.replace(load_run_config(ROOT / "configs/fake.toml").server, gc_idle_sweep_s=0.05))
        time.sleep(0.4)
        gc_state = c.get("/v1/status").json()["gc"]
        self.assertGreaterEqual(gc_state["gc_idle_sweeps"], 1)
        self.assertFalse(gc_state["gc_full_collections_deferred"])

    def test_sweeping_can_be_turned_off(self):
        c = self.client(server=dataclasses.replace(load_run_config(ROOT / "configs/fake.toml").server, gc_idle_sweep_s=0.0))
        time.sleep(0.3)
        self.assertEqual(c.get("/v1/status").json()["gc"]["gc_idle_sweeps"], 0)

    def test_health_ready_models_status(self):
        c = self.client()
        self.assertEqual(c.get("/health").json(), {"status": "alive"})
        r = c.get("/ready")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ready"])
        models = {m["model_id"]: m for m in c.get("/v1/models").json()}
        self.assertEqual(sorted(models), ["encoder6", "mobilenet_v3_large", "resnet50"])
        self.assertEqual(len(models["encoder6"]["ready_on"]), 1)  # only device 0 hosts it
        self.assertEqual(len(models["resnet50"]["ready_on"]), 2)
        self.assertIn("counts", c.get("/v1/status").json())

    def test_fixture_inference_returns_a_decodable_tensor(self):
        c = self.client()
        r = c.post("/v1/infer", json=body(samples=2, request_id="abc-1"))
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual((j["request_id"], j["status"], j["deadline_met"]), ("abc-1", "succeeded", True))
        self.assertEqual(j["output"]["shape"], [2, 4])
        raw = base64.b64decode(j["output"]["data_b64"])
        self.assertEqual(struct.unpack("<8f", raw), (2.0,) * 8)
        self.assertEqual(len(j["output"]["sha256"]), 64)
        self.assertIsNotNone(j["timing_ms"]["total"])

    def test_health_and_readiness_after_a_worker_dies(self):
        c = self.client()
        svc = c.app.state.svc
        victim = next(iter(svc.sup.workers.values()))
        victim.process.kill()
        end = time.monotonic() + 15
        while c.get("/ready").status_code == 200 and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual(c.get("/health").json(), {"status": "alive"})  # the process is up even when a device is not
        r = c.get("/ready")
        self.assertEqual(r.status_code, 503)
        devices = r.json()["devices"]
        self.assertEqual(sorted(d["healthy"] for d in devices.values()), [False, True])
        models = {m["model_id"]: m for m in c.get("/v1/models").json()}
        self.assertEqual(len(models["resnet50"]["ready_on"]), 1)  # placement shrinks to the healthy device
        self.assertEqual(c.post("/v1/infer", json=body(model_id="resnet50", traffic_class="background",
                                                        deadline_ms=None)).status_code, 200)
        dead_only = [m for m, info in models.items() if not info["ready_on"]]
        for model_id in dead_only:  # a model with no healthy placement answers with a typed, retryable 503
            r = c.post("/v1/infer", json=body(model_id=model_id))
            self.assertEqual(r.status_code, 503, r.text)
            self.assertTrue(r.json()["retryable"])

    def wait_for(self, predicate, seconds=30):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def test_a_killed_worker_is_restarted_when_the_config_allows_it_and_serves_again(self):
        c = self.client(worker_restart_max=1, worker_restart_backoff_ms=100.0)
        svc = c.app.state.svc
        first = svc.sup.workers[0]  # device 0, the only host of encoder6
        first.process.kill()
        self.assertTrue(self.wait_for(lambda: c.get("/ready").status_code != 200), "the failure was never noticed")
        r = c.post("/v1/infer", json=body(model_id="encoder6"))
        self.assertEqual(r.status_code, 503, r.text)  # typed and retryable while the only host is down
        self.assertTrue(self.wait_for(lambda: c.get("/ready").status_code == 200), "the worker did not come back")
        r = c.post("/v1/infer", json=body(model_id="encoder6", samples=2))
        self.assertEqual((r.status_code, r.json()["status"]), (200, "succeeded"), r.text)
        stats = c.get("/v1/status").json()["stats"]
        self.assertEqual((stats["worker_failures"], stats["worker_restarts"]), (1, 1))
        new = svc.sup.workers[len(svc.sup.workers) - 1]
        self.assertEqual((new.generation, first.retired, new.state), (first.generation + 1, True, "READY"))
        self.assertEqual(new.device_uuid, first.device_uuid)  # the same physical device

    def test_restarts_are_bounded_and_the_exhaustion_is_visible(self):
        c = self.client(worker_restart_max=1, worker_restart_backoff_ms=50.0)
        svc = c.app.state.svc
        svc.sup.workers[0].process.kill()
        self.assertTrue(self.wait_for(lambda: svc.worker_restarts == 1 and c.get("/ready").status_code == 200))
        svc.sup.workers[len(svc.sup.workers) - 1].process.kill()  # the restarted incarnation dies too
        self.assertTrue(self.wait_for(lambda: c.get("/ready").status_code != 200))
        time.sleep(1.0)  # a restart would have happened within this
        self.assertEqual((svc.worker_restarts, c.get("/ready").status_code), (1, 503))
        r = c.post("/v1/infer", json=body(model_id="encoder6"))
        self.assertEqual(r.status_code, 503)

    def test_without_the_restart_option_a_dead_worker_stays_down(self):
        c = self.client()  # worker_restart_max defaults to 0
        svc = c.app.state.svc
        svc.sup.workers[0].process.kill()
        self.assertTrue(self.wait_for(lambda: c.get("/ready").status_code != 200))
        time.sleep(1.0)
        self.assertEqual((svc.worker_restarts, len(svc.sup.workers)), (0, 2))

    def test_finished_rows_are_released_and_ids_can_be_reused(self):
        c = self.client()
        for _ in range(5):
            self.assertEqual(c.post("/v1/infer", json=body(request_id="again")).status_code, 200)
        svc = c.app.state.svc
        self.assertEqual(svc.ledger.retained, 0)
        self.assertEqual(svc.ledger.counts()["succeeded"], 5)
        self.assertEqual(c.get("/v1/status").json()["counts"]["succeeded"], 5)

    def test_digest_mode_omits_tensor_bytes(self):
        j = self.client().post("/v1/infer", json=body(output_mode="digest")).json()
        self.assertIsNone(j["output"]["data_b64"])
        self.assertEqual(len(j["output"]["sha256"]), 64)

    def test_inline_tensor_roundtrip_and_validation(self):
        c = self.client()
        shape = [1, 3, 224, 224]
        good = base64.b64encode(struct.pack(f"<{3 * 224 * 224}f", *([0.5] * (3 * 224 * 224)))).decode()
        inp = {"kind": "tensor", "dtype": "float32", "shape": shape, "data_b64": good}
        self.assertEqual(c.post("/v1/infer", json=body(input=inp)).status_code, 200)
        for name, bad in {
            "not base64": {**inp, "data_b64": "!!!not-base64!!!"},
            "short data": {**inp, "data_b64": base64.b64encode(b"\0" * 8).decode()},
            "wrong dtype": {**inp, "dtype": "float16"},
            "nan": {**inp, "data_b64": base64.b64encode(struct.pack("<f", float("nan")) * (3 * 224 * 224)).decode()},
            "wrong shape": {**inp, "shape": [1, 3, 100, 100], "data_b64": good},
        }.items():
            with self.subTest(case=name):
                r = c.post("/v1/infer", json=body(input=bad))
                self.assertEqual(r.status_code, 422, r.text)
                self.assertEqual(r.json()["retryable"], False)

    def test_schema_errors_and_unknown_model(self):
        c = self.client()
        self.assertEqual(c.post("/v1/infer", json=body(model_id="ghost")).status_code, 404)
        self.assertEqual(c.post("/v1/infer", json={**body(), "surprise": 1}).status_code, 422)
        bad_critical = body()
        del bad_critical["deadline_ms"]
        self.assertEqual(c.post("/v1/infer", json=bad_critical).status_code, 422)
        self.assertEqual(c.post("/v1/infer", content=b"{not json").status_code, 422)
        self.assertEqual(c.post("/v1/infer", json=body(samples=3)).status_code, 422)  # not a supported batch size
        self.assertEqual(c.post("/v1/infer", json=body(request_id="has space")).status_code, 422)
        self.assertEqual(c.post("/v1/infer", json=body(input={"kind": "fixture", "fixture_id": "../../etc", "seed": 1}
                                                       )).status_code, 422)

    def test_oversized_body_is_rejected_before_decoding(self):
        r = self.client().post("/v1/infer", content=b"x" * (17 * 1024 * 1024))
        self.assertEqual(r.status_code, 413)

    def test_duplicate_active_request_id_is_409(self):
        c = self.client(fake_ms=400)
        with ThreadPoolExecutor(2) as ex:
            f1 = ex.submit(c.post, "/v1/infer", json=body(request_id="dup"))
            import time
            time.sleep(0.15)
            f2 = ex.submit(c.post, "/v1/infer", json=body(request_id="dup"))
            codes = sorted([f1.result().status_code, f2.result().status_code])
        self.assertEqual(codes, [200, 409])

    def test_queue_full_is_429_and_retryable(self):
        c = self.client(fake_ms=300, max_outstanding=1)
        with ThreadPoolExecutor(4) as ex:
            rs = [f.result() for f in [ex.submit(c.post, "/v1/infer", json=body(request_id=f"q{i}")) for i in range(4)]]
        codes = sorted(r.status_code for r in rs)
        self.assertIn(429, codes)
        self.assertIn(200, codes)
        self.assertTrue(next(r for r in rs if r.status_code == 429).json()["retryable"])

    def test_late_completion_is_200_with_deadline_met_false(self):
        c = self.client(fake_ms=200)
        r = c.post("/v1/infer", json=body(deadline_ms=20))
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["deadline_met"])

    def test_response_timeout_is_504_and_service_recovers(self):
        c = self.client(fake_ms=800, server=ServerConfig(response_timeout_ms=200))
        r = c.post("/v1/infer", json=body(request_id="slow"))
        self.assertEqual((r.status_code, r.json()["code"]), (504, "response_timeout"))
        self.assertEqual(c.get("/health").status_code, 200)

    def test_non_loopback_bind_is_refused_by_config(self):
        from adaptive_inference_serving.config import validate_run_config

        cfg = dataclasses.replace(load_run_config(ROOT / "configs/fake.toml"), server=ServerConfig(host="0.0.0.0"))
        with self.assertRaises(ConfigError):
            validate_run_config(cfg)


if __name__ == "__main__":
    unittest.main()
