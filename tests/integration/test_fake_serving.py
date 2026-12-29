import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.bench.run import run_fake
from adaptive_inference_serving.cli import main
from adaptive_inference_serving.config import ControlConfig, ScenarioConfig, TrafficConfig, load_run_config, load_scenario
from adaptive_inference_serving.errors import ConfigError
from adaptive_inference_serving.observe.validate import validate_run
from adaptive_inference_serving.runtime.fake_worker import FakeModelCost, FakeWorkerSpec
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.policies import PolicyConfig

ROOT = Path(__file__).resolve().parents[2]


class FakeServingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = load_run_config(ROOT / "configs/fake.toml")
        self.sc = load_scenario(ROOT / "configs/scenarios/historical_15.toml")
        self.reg = ModelRegistry.load(ROOT / "configs/models.toml")

    def run_one(self, name, seed=1, cfg=None, sc=None, fake=None):
        return run_fake(cfg or self.cfg, sc or self.sc, self.reg, seed, self.tmp / name, fake)

    def test_run_validates_and_is_reproducible(self):
        a, b = self.run_one("a"), self.run_one("b")
        self.assertEqual(validate_run(self.tmp / "a"), [])
        self.assertEqual(a, b)
        self.assertEqual((self.tmp / "a/events.jsonl").read_bytes(), (self.tmp / "b/events.jsonl").read_bytes())
        c = self.run_one("c", seed=2)
        self.assertNotEqual(a["classes"]["all"]["offered"], c["classes"]["all"]["offered"])

    def test_contexts_mode_simulation_validates_and_is_reproducible(self):
        cfg = dataclasses.replace(self.cfg, mode="contexts", worker_slots=1)
        a, b = self.run_one("a", cfg=cfg), self.run_one("b", cfg=cfg)
        self.assertEqual(validate_run(self.tmp / "a"), [])
        self.assertEqual(a, b)
        s = a["classes"]["all"]
        self.assertEqual(s["offered"], sum(s[k] for k in ("rejected", "expired", "canceled", "failed", "succeeded", "unfinished")))

    def test_every_offer_is_accounted(self):
        s = self.run_one("a")["classes"]["all"]
        self.assertEqual(s["offered"], sum(s[k] for k in ("rejected", "expired", "canceled", "failed", "succeeded", "unfinished")))
        self.assertGreater(s["offered"], 600)

    def test_refuses_non_fake_config_and_existing_dir(self):
        with self.assertRaises(ConfigError):
            run_fake(load_run_config(ROOT / "configs/local.toml"), self.sc, self.reg, 1, self.tmp / "x")
        self.run_one("a")
        with self.assertRaises(FileExistsError):
            self.run_one("a")

    def test_overload_queue_full_rejects_are_counted_not_dropped(self):
        cfg = dataclasses.replace(self.cfg, max_outstanding=3)
        sc = dataclasses.replace(self.sc, drain_timeout_s=0.0)
        s = self.run_one("a", cfg=cfg, sc=sc)["classes"]["all"]
        self.assertGreater(s["rejected"], 0)
        self.assertEqual(validate_run(self.tmp / "a"), [])

    def test_cutoff_marks_unfinished_and_drop_expired_expires(self):
        slow = FakeWorkerSpec.default()
        heavy = {k: dataclasses.replace(v, base_ns=200_000_000) for k, v in slow.costs.items()}
        slow = dataclasses.replace(slow, costs=heavy)
        cfg = dataclasses.replace(self.cfg, expiry_policy="drop_expired", devices=self.cfg.devices[:1], worker_slots=1)
        s = self.run_one("a", cfg=cfg, fake=slow)["classes"]["critical"]
        self.assertGreater(s["expired"], 0)
        self.assertEqual(validate_run(self.tmp / "a"), [])
        cfg2 = dataclasses.replace(cfg, expiry_policy="serve_late")
        sc = dataclasses.replace(self.sc, drain_timeout_s=0.5)
        s2 = self.run_one("b", cfg=cfg2, sc=sc, fake=slow)["classes"]["all"]
        self.assertGreater(s2["unfinished"], 0)

    def test_failures_are_failures_not_successes(self):
        fake = dataclasses.replace(FakeWorkerSpec.default(), fail_request_ids=frozenset({"r-000000", "r-000001"}))
        sc = dataclasses.replace(self.sc, warmup_s=0.0)  # the failing ids arrive first, so keep them in the cohort
        s = self.run_one("a", sc=sc, fake=fake)["classes"]["all"]
        self.assertEqual((s["failed"], s["succeeded"] + s["failed"]), (2, s["offered"]))

    def test_unknown_model_and_invalid_samples_are_rejected(self):
        bad = [TrafficConfig("ghost", "background", "periodic", 2.0, 1),
               TrafficConfig("resnet50", "background", "periodic", 2.0, 3)]  # 3 is not an allowed batch
        sc = dataclasses.replace(self.sc, traffic=bad, duration_s=5.0, warmup_s=0.0)
        s = self.run_one("a", sc=sc)["classes"]["all"]
        self.assertEqual((s["offered"], s["rejected"]), (20, 20))
        self.assertEqual(validate_run(self.tmp / "a"), [])

    def test_validate_detects_tampering(self):
        self.run_one("a")
        d = self.tmp / "a"
        ev = (d / "events.jsonl").read_text().splitlines()
        (d / "events.jsonl").write_text("\n".join(ev[:-3]) + "\n")  # drop the tail
        problems = validate_run(d)
        self.assertTrue(any("checksum" in p for p in problems), problems)
        self.assertTrue(any("summary.json" in p for p in problems), problems)

    def test_report_real_only_refuses_fake(self):
        self.run_one("a")
        self.assertEqual(main(["report", str(self.tmp / "a"), "--real-only"]), 2)

    def test_routing_respects_residency(self):
        enc = TrafficConfig("encoder6", "background", "periodic", 5.0, 4)  # only device 0 hosts the encoder
        res = TrafficConfig("resnet50", "background", "periodic", 40.0, 4)  # both devices host resnet
        sc = dataclasses.replace(self.sc, traffic=[enc, res], duration_s=5.0, warmup_s=0.0)
        self.run_one("a", sc=sc)
        events = [json.loads(l) for l in (self.tmp / "a/events.jsonl").read_text().splitlines()]
        models = {e["request_ids"][0]: e["data"]["model_id"] for e in events if e["kind"] == "offered"}
        used = {}
        for e in events:
            if e["kind"] == "dispatch":
                used.setdefault(models[e["request_ids"][0]], set()).add(e["worker"]["device_uuid"])
        self.assertEqual(used["encoder6"], {"fake-gpu-0"})
        self.assertEqual(used["resnet50"], {"fake-gpu-0", "fake-gpu-1"})


if __name__ == "__main__":
    unittest.main()


class AdaptiveFakeTest(unittest.TestCase):
    """The control loop against the fake worker on one device with one slot: critical requests have a 20 ms deadline
    and a background batch of n samples takes 4 + 5n ms, so a critical arrival behind a batch of 8 (44 ms) or 4 (24 ms)
    often misses, while a batch of 2 (14 ms) is safe. The loop should find that out on its own."""

    CONTROL = ControlConfig(window_s=3.0, tick_ms=250.0, min_matured=20, cooldown_ms=1000.0)
    MS = 1_000_000

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        base = load_run_config(ROOT / "configs/fake.toml")
        self.cfg = dataclasses.replace(base, worker_slots=1, devices=base.devices[:1])
        self.reg = ModelRegistry.load(ROOT / "configs/models.toml")
        ms = self.MS
        self.fake = FakeWorkerSpec(costs={"mobilenet_v3_large": FakeModelCost(2 * ms, 1 * ms),
                                          "resnet50": FakeModelCost(4 * ms, 5 * ms),
                                          "encoder6": FakeModelCost(8 * ms, 12 * ms)})
        self.sc = ScenarioConfig("pressure", 40.0, [
            TrafficConfig("mobilenet_v3_large", "critical", "poisson", 20.0, 1, 20.0),
            TrafficConfig("resnet50", "background", "poisson", 125.0, 1)], warmup_s=5.0, drain_timeout_s=5.0)

    def run_policy(self, name, policy, seed=3):
        summary = run_fake(self.cfg, self.sc, self.reg, seed, self.tmp / name, self.fake, policy=policy)
        events = [json.loads(line) for line in (self.tmp / name / "events.jsonl").read_text().splitlines()]
        return summary, [e["data"] for e in events if e["kind"] == "control"]

    def fixed(self, cap):
        return PolicyConfig("controlled_gate", control=ControlConfig(cap=cap))

    def test_the_loop_finds_the_safe_background_batch_and_journals_every_step(self):
        top, _ = self.run_policy("cap8", self.fixed(8))
        safe, _ = self.run_policy("cap2", self.fixed(2))
        adaptive, control = self.run_policy("adaptive", PolicyConfig("adaptive", control=self.CONTROL))
        self.assertEqual(validate_run(self.tmp / "adaptive"), [])
        miss = lambda s: s["classes"]["critical"]["miss_rate"]  # noqa: E731
        self.assertGreater(miss(top), 0.10)  # the premise: the top rung really does hurt
        self.assertEqual(miss(safe), 0.0)  # and the bottom rung is safe
        self.assertLess(miss(adaptive), 0.5 * miss(top))
        changes = [c for c in control if c["changed"]]
        self.assertEqual([c["state"]["background_max_batch"] for c in changes if c["decision"] == "protect"][:2], [4, 2])
        self.assertGreater(len(control), 100)  # one record per tick, changed or not
        versions = [c["state"]["version"] for c in control]
        self.assertEqual(versions, sorted(versions))
        self.assertGreater(adaptive["classes"]["background"]["samples_per_s_in_window"], 100)  # background kept running

    def test_probing_a_larger_batch_after_recovery_costs_misses_a_fixed_safe_cap_does_not(self):
        _, control = self.run_policy("adaptive", PolicyConfig("adaptive", control=self.CONTROL))
        decisions = [c["decision"] for c in control if c["changed"]]
        self.assertIn("restore", decisions)  # it does go back up to test the higher rung
        self.assertGreater(decisions.count("protect"), 2)  # and has to come back down

    def test_a_policy_without_a_control_loop_journals_no_control_records(self):
        _, control = self.run_policy("gate", PolicyConfig("static_gate"))
        self.assertEqual(control, [])

    def test_the_run_is_reproducible(self):
        a, ca = self.run_policy("a", PolicyConfig("adaptive", control=self.CONTROL))
        b, cb = self.run_policy("b", PolicyConfig("adaptive", control=self.CONTROL))
        self.assertEqual((a, ca), (b, cb))
        self.assertEqual((self.tmp / "a/events.jsonl").read_bytes(), (self.tmp / "b/events.jsonl").read_bytes())
