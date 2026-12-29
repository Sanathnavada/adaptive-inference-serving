import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.bench.live import run_live
from adaptive_inference_serving.config import DeviceConfig, StagingConfig, TrafficConfig, load_run_config, load_scenario
from adaptive_inference_serving.errors import ConfigError, ServingError
from adaptive_inference_serving.observe.validate import validate_run
from adaptive_inference_serving.runtime.fake_worker import FakeModelCost, FakeWorkerSpec
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.policies import PolicyConfig, SoloCosts

ROOT = Path(__file__).resolve().parents[2]


class LiveFakeTest(unittest.TestCase):
    """The live path (spawned workers, real clock, producer thread, scheduler thread) with the fake backend."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = load_run_config(ROOT / "configs/fake.toml")
        self.reg = ModelRegistry.load(ROOT / "configs/models.toml")
        base = load_scenario(ROOT / "configs/scenarios/historical_15.toml")
        t = [TrafficConfig("mobilenet_v3_large", "critical", "periodic", 20.0, 1, 200.0),
             TrafficConfig("resnet50", "background", "poisson", 10.0, 2)]
        self.sc = dataclasses.replace(base, traffic=t, duration_s=3.0, warmup_s=0.5, drain_timeout_s=5.0)

    def test_live_run_accounts_everything_and_validates(self):
        s = run_live(self.cfg, self.sc, self.reg, 1, self.tmp / "a", PolicyConfig("uncontrolled"))
        self.assertEqual(validate_run(self.tmp / "a"), [])
        a = s["classes"]["all"]
        self.assertGreater(a["offered"], 50)
        self.assertEqual(a["offered"], sum(a[k] for k in ("rejected", "expired", "canceled", "failed", "succeeded", "unfinished")))
        self.assertEqual(a["succeeded"], a["offered"])
        self.assertEqual(s["quality"]["arrivals_delivered"], s["quality"]["arrivals_planned"])
        self.assertEqual(s["execution_kind"], "cpu_fake")

    def test_staged_background_batches_are_held_while_critical_runs_and_the_run_validates(self):
        cfg = dataclasses.replace(self.cfg, mode="streams", worker_slots=2,
                                  staging=StagingConfig(enabled=True, stages=4, lookahead_stages=0, hold_max_ms=500.0))
        sc = dataclasses.replace(self.sc, traffic=[
            TrafficConfig("mobilenet_v3_large", "critical", "periodic", 25.0, 1, 200.0),
            TrafficConfig("resnet50", "background", "poisson", 15.0, 4)])
        s = run_live(cfg, sc, self.reg, 1, self.tmp / "staged", PolicyConfig("uncontrolled"))
        self.assertEqual(validate_run(self.tmp / "staged"), [])
        self.assertEqual(s["classes"]["all"]["succeeded"], s["classes"]["all"]["offered"])
        events = [json.loads(line) for line in (self.tmp / "staged/events.jsonl").read_text().splitlines()]
        holds = [e for e in events if e["kind"] == "hold"]
        self.assertTrue(holds, "no hold message was journaled")
        self.assertEqual({e["data"]["hold"] for e in holds}, {True, False})
        done = [e["data"] for e in events if e["kind"] == "batch_done"]
        staged = [d for d in done if d["stages"] > 1]
        self.assertTrue(staged and all(d["stages"] == 4 for d in staged))
        self.assertTrue(any(d["hold_ms"] > 0 for d in staged), "no staged batch was ever held")
        self.assertEqual(sum(d["forced_releases"] for d in done), 0)

    def test_the_run_records_garbage_collection_pauses_and_leaves_no_callback_behind(self):
        import gc
        before = (len(gc.callbacks), gc.get_threshold())
        s = run_live(self.cfg, self.sc, self.reg, 1, self.tmp / "gc", PolicyConfig("uncontrolled"))
        self.assertEqual((len(gc.callbacks), gc.get_threshold()), before)  # callback and thresholds restored
        self.assertEqual(gc.get_freeze_count(), 0)  # nothing is left frozen after the run
        self.assertTrue(s["quality"]["gc_full_collections_deferred"])
        self.assertEqual(s["quality"]["gc_collections_by_generation"][2], 0)  # no full collection during the run
        self.assertGreaterEqual(s["quality"]["gc_pause_max_ms"], 0.0)
        self.assertEqual(len(s["quality"]["gc_collections_by_generation"]), 3)

    def test_a_run_in_which_every_request_is_rejected_is_invalid_not_complete(self):
        sc = dataclasses.replace(self.sc, traffic=[TrafficConfig("resnet50", "critical", "periodic", 20.0, 3, 200.0)])  # 3 is not a supported batch
        s = run_live(self.cfg, sc, self.reg, 1, self.tmp / "rej", PolicyConfig("uncontrolled"))
        manifest = json.loads((self.tmp / "rej/manifest.json").read_text())
        self.assertEqual(s["classes"]["all"]["succeeded"], 0)
        self.assertEqual(manifest["status"], "invalid")
        self.assertIn("no request succeeded", manifest["invalidation_reason"])

    def with_uuids(self, uuids):
        devices = [DeviceConfig(d.visible_index, d.models, u) for d, u in zip(self.cfg.devices, uuids)]
        return dataclasses.replace(self.cfg, devices=devices)

    def test_a_device_that_resolves_to_the_wrong_gpu_stops_the_run_before_any_request(self):
        cfg = self.with_uuids(["fake-gpu-1", None])  # device index 0 will report fake-gpu-0
        with self.assertRaisesRegex(ServingError, "device_mismatch"):
            run_live(cfg, self.sc, self.reg, 1, self.tmp / "bad", PolicyConfig("uncontrolled"))

    def test_matching_expected_uuids_run_normally_and_the_run_records_both_devices(self):
        cfg = self.with_uuids(["fake-gpu-0", "fake-gpu-1"])
        s = run_live(cfg, self.sc, self.reg, 1, self.tmp / "ok", PolicyConfig("least_work"))
        self.assertEqual(validate_run(self.tmp / "ok"), [])
        self.assertEqual(s["classes"]["all"]["succeeded"], s["classes"]["all"]["offered"])
        manifest = json.loads((self.tmp / "ok/manifest.json").read_text())
        self.assertEqual(len(manifest["devices"]), 2)

    def test_two_devices_expecting_the_same_gpu_is_a_config_error(self):
        from adaptive_inference_serving.config import validate_run_config
        with self.assertRaisesRegex(ConfigError, "same expected_uuid"):
            validate_run_config(self.with_uuids(["fake-gpu-0", "fake-gpu-0"]))

    def test_a_scenario_with_only_closed_loop_streams_runs_for_its_full_duration(self):
        sc = dataclasses.replace(self.sc, duration_s=2.5, warmup_s=0.5, traffic=[
            TrafficConfig("resnet50", "background", closed_loop=True, request_samples=4)])
        s = run_live(self.cfg, sc, self.reg, 3, self.tmp / "cl", PolicyConfig("uncontrolled"))
        self.assertEqual(validate_run(self.tmp / "cl"), [])
        # fake resnet50 batch of 4 takes 14 ms, so a full 2 s measured window holds well over 50 completions
        self.assertGreater(s["classes"]["background"]["succeeded"], 50)

    def test_every_policy_runs_live(self):
        for i, name in enumerate(["fifo_serial", "round_robin", "least_work", "static_gate"]):
            with self.subTest(policy=name):
                sc = dataclasses.replace(self.sc, duration_s=1.5, warmup_s=0.0)
                s = run_live(self.cfg, sc, self.reg, 2, self.tmp / name, PolicyConfig(name),
                             solo=SoloCosts({"mobilenet_v3_large": (2_000_000, 1_000_000), "resnet50": (4_000_000, 2_500_000)}))
                self.assertEqual(validate_run(self.tmp / name), [])
                self.assertEqual(s["classes"]["all"]["unfinished"], 0)

    def test_contexts_mode_runs_one_worker_per_model_and_validates(self):
        cfg = dataclasses.replace(self.cfg, mode="contexts", worker_slots=1)
        s = run_live(cfg, self.sc, self.reg, 5, self.tmp / "ctx", PolicyConfig("static_gate"))
        self.assertEqual(validate_run(self.tmp / "ctx"), [])
        a = s["classes"]["all"]
        self.assertEqual(a["succeeded"], a["offered"])
        devices = json.loads((self.tmp / "ctx" / "manifest.json").read_text())["devices"]
        self.assertEqual({d["workers"] for d in devices.values()}, {3, 2})  # fake.toml: three and two models
        self.assertTrue(all(d["mode"] == "contexts" for d in devices.values()))

    def test_stream_priority_reaches_the_worker_in_streams_mode_only(self):
        from adaptive_inference_serving.config import StreamPriorityConfig

        cfg = dataclasses.replace(self.cfg, stream_priority=StreamPriorityConfig(critical=-2, background=0))
        sc = dataclasses.replace(self.sc, duration_s=1.0, warmup_s=0.0)
        run_live(cfg, sc, self.reg, 6, self.tmp / "sp", PolicyConfig("uncontrolled"))
        manifest = json.loads((self.tmp / "sp" / "manifest.json").read_text())
        applied = {tuple(sorted(d["stream_priorities"].items())) for d in manifest["devices"].values()}
        self.assertEqual(applied, {(("background", 0), ("critical", -2))})

    def test_closed_loop_background_keeps_work_in_flight_and_validates(self):
        t = [TrafficConfig("mobilenet_v3_large", "critical", "periodic", 10.0, 1, 500.0),
             TrafficConfig("resnet50", "background", closed_loop=True, in_flight=1, request_samples=2)]
        sc = dataclasses.replace(self.sc, traffic=t, duration_s=2.0, warmup_s=0.5, drain_timeout_s=3.0)
        s = run_live(self.cfg, sc, self.reg, 4, self.tmp / "a", PolicyConfig("fifo_serial"))
        self.assertEqual(validate_run(self.tmp / "a"), [])
        bg = s["classes"]["background"]
        self.assertGreater(bg["succeeded"], 5)  # the next request is offered as soon as the previous one completes
        self.assertEqual(bg["offered_with_deadline"], 0)
        self.assertGreaterEqual(s["offered_total_in_run"], s["quality"]["closed_loop_submitted"] + s["quality"]["arrivals_planned"])
        self.assertIsNone(s["quality"]["closed_loop_error"])

    def test_closed_loop_config_rules(self):
        from adaptive_inference_serving.config import validate_scenario
        from adaptive_inference_serving.errors import ConfigError

        bad = dataclasses.replace(self.sc, traffic=[TrafficConfig("resnet50", "critical", closed_loop=True,
                                                                  deadline_ms=10.0, request_samples=2)])
        with self.assertRaises(ConfigError):
            validate_scenario(bad)

    def test_slow_worker_leaves_unfinished_work_that_is_counted(self):
        slow = dataclasses.replace(FakeWorkerSpec.default(), costs={
            k: FakeModelCost(400_000_000, 0) for k in FakeWorkerSpec.default().costs})
        sc = dataclasses.replace(self.sc, duration_s=2.0, warmup_s=0.0, drain_timeout_s=0.3)
        s = run_live(self.cfg, sc, self.reg, 3, self.tmp / "a", PolicyConfig("fifo_serial"), fake_spec=slow)
        self.assertGreater(s["classes"]["all"]["unfinished"], 0)
        self.assertEqual(validate_run(self.tmp / "a"), [])


if __name__ == "__main__":
    unittest.main()
