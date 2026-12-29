import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.bench.live import run_live
from adaptive_inference_serving.config import ScenarioConfig, TrafficConfig, load_run_config
from adaptive_inference_serving.observe.derive import load_events
from adaptive_inference_serving.observe.validate import validate_run
from adaptive_inference_serving.profile.runner import build_profile_store, run_profile_campaign
from adaptive_inference_serving.profile.store import ProfileStore, write_store
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.policies import PolicyConfig
from test_profile import small_config

ROOT = Path(__file__).resolve().parents[2]
CRIT, BG = "mobilenet_v3_large", "resnet50"


def scenario(deadline_ms):
    return ScenarioConfig(
        name="interference_live", duration_s=4.0, warmup_s=1.0, drain_timeout_s=5.0, traffic=[
            TrafficConfig(CRIT, "critical", "periodic", 10.0, 16, deadline_ms),
            TrafficConfig(BG, "background", closed_loop=True, in_flight=1, request_samples=8)])


class InterferenceLiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        pc = small_config(cls.tmp)
        run_profile_campaign(pc, cls.tmp / "prof")
        cls.store_path = build_profile_store(cls.tmp / "prof")
        cls.cfg = load_run_config(cls.tmp / "one.toml")
        cls.registry = ModelRegistry.load(cls.cfg.model_registry)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def policy(self, deadline_ms, **over):
        fields = {"profile_path": str(self.store_path), "critical_model_id": CRIT, "critical_samples": 16,
                  "critical_deadline_ms": deadline_ms, **over}
        return PolicyConfig("interference", **fields)

    def run_policy(self, name, deadline_ms, policy=None):
        out = self.tmp / name
        summary = run_live(self.cfg, scenario(deadline_ms), self.registry, 5, out, policy or self.policy(deadline_ms))
        return out, summary, json.loads((out / "manifest.json").read_text())

    @staticmethod
    def background_dispatches_during_critical(events):
        critical_open, bad = {}, []
        for ev in events:
            if ev["kind"] == "dispatch" and ev["data"]["class"] == "critical":
                critical_open[ev["batch_id"]] = ev["t_ns"]
            elif ev["kind"] == "batch_done":
                critical_open.pop(ev["batch_id"], None)
            elif ev["kind"] == "dispatch" and ev["data"]["class"] == "background" and critical_open:
                bad.append(ev)
        return bad

    def test_loose_deadline_lets_background_co_run_and_every_decision_has_a_reason(self):
        out, _, manifest = self.run_policy("loose", 400.0)
        self.assertEqual(manifest["status"], "complete", manifest.get("invalidation_reason"))
        self.assertTrue(manifest["quality"]["profile_state"].startswith("loaded:"))
        self.assertEqual(validate_run(out), [])
        events = load_events(out / "events.jsonl")
        dispatches = [e for e in events if e["kind"] == "dispatch"]
        self.assertTrue(all(e["data"]["policy"] == "interference" and e["data"]["reason"] for e in dispatches))
        reasons = {e["data"]["reason"].split(":")[0] for e in dispatches if e["data"]["class"] == "background"}
        self.assertIn("co_run_within_margin", reasons)  # a measured pair cost under the budget permits co-running

    def test_queue_aware_rule_measures_the_arrival_rate_and_journals_its_exposure(self):
        out, _, manifest = self.run_policy("queue", 400.0, self.policy(400.0, miss_budget=0.5, arrival_window_s=2.0))
        self.assertEqual(manifest["status"], "complete", manifest.get("invalidation_reason"))
        self.assertEqual(validate_run(out), [])
        events = load_events(out / "events.jsonl")
        reasons = [e["data"]["reason"] for e in events if e["kind"] == "dispatch" and e["data"]["class"] == "background"]
        self.assertTrue(any("rate_unknown" in r for r in reasons), reasons[:3])  # the first second has no rate yet
        self.assertTrue(any("queue_ok" in r and "rate=" in r for r in reasons), set(r.split(":")[0] for r in reasons))

    def test_tight_deadline_never_starts_background_next_to_critical_work(self):
        out, _, manifest = self.run_policy("tight", 30.0)
        self.assertEqual(manifest["status"], "complete", manifest.get("invalidation_reason"))
        events = load_events(out / "events.jsonl")
        self.assertEqual(self.background_dispatches_during_critical(events), [])
        reasons = {e["data"]["reason"].split(":")[0] for e in events
                   if e["kind"] == "dispatch" and e["data"]["class"] == "background"}
        self.assertNotIn("co_run_within_margin", reasons)
        self.assertIn("idle_exposed", reasons)  # admitted while idle, and logged as exposed

    def test_hold_when_exposed_starves_background_by_design_and_says_why(self):
        out, summary, manifest = self.run_policy("hold", 30.0, self.policy(30.0, when_exposed="hold"))
        self.assertEqual(manifest["status"], "complete", manifest.get("invalidation_reason"))
        bg = summary["classes"].get("background", {"succeeded": 0})
        self.assertEqual(bg["succeeded"], 0)  # every size is exposed at this deadline, so none is admitted

    def test_a_profile_for_another_device_makes_the_run_invalid_and_falls_back_to_the_gate(self):
        store = ProfileStore.inspect(self.store_path)
        foreign = self.tmp / "foreign.json"
        write_store(foreign, dataclasses.replace(store.fingerprint, driver_version="other"), store.records(), {})
        out, _, manifest = self.run_policy("foreign", 400.0, self.policy(400.0, profile_path=str(foreign)))
        self.assertEqual(manifest["status"], "invalid")
        self.assertIn("no usable profile", manifest["invalidation_reason"])
        self.assertIn("different device", manifest["quality"]["profile_state"])
        events = load_events(out / "events.jsonl")
        self.assertEqual(self.background_dispatches_during_critical(events), [])  # strict gate rule held
        self.assertTrue(any(e["kind"] == "profile_bound" for e in events))

    def test_a_folder_of_stores_supplies_the_one_measured_on_this_device(self):
        store = ProfileStore.inspect(self.store_path)
        folder = self.tmp / "stores"
        folder.mkdir()
        write_store(folder / "a_other_card.json", dataclasses.replace(store.fingerprint, driver_version="other"),
                    store.records(), {})
        shutil.copy(self.store_path, folder / "b_this_card.json")
        _, _, manifest = self.run_policy("folder", 400.0, self.policy(400.0, profile_path=str(folder)))
        self.assertEqual(manifest["status"], "complete", manifest.get("invalidation_reason"))
        self.assertTrue(manifest["quality"]["profile_state"].startswith("loaded:"))

    def test_a_folder_with_no_matching_store_names_every_refusal(self):
        store = ProfileStore.inspect(self.store_path)
        folder = self.tmp / "stores_foreign"
        folder.mkdir()
        write_store(folder / "other.json", dataclasses.replace(store.fingerprint, driver_version="other"),
                    store.records(), {})
        _, _, manifest = self.run_policy("folder_foreign", 400.0, self.policy(400.0, profile_path=str(folder)))
        self.assertEqual(manifest["status"], "invalid")
        self.assertIn("no store in this folder", manifest["quality"]["profile_state"])
        self.assertIn("different device", manifest["quality"]["profile_state"])

    def test_missing_profile_file_is_a_loud_fallback_not_a_crash(self):
        _, _, manifest = self.run_policy("missing", 400.0, self.policy(400.0, profile_path=str(self.tmp / "nope.json")))
        self.assertEqual(manifest["status"], "invalid")
        self.assertIn("cannot read profile store", manifest["quality"]["profile_state"])

    def test_policy_needs_its_configuration(self):
        from adaptive_inference_serving.serving.policies import make_policy
        with self.assertRaisesRegex(ValueError, "critical_model_id"):
            make_policy(PolicyConfig("interference", profile_path="x"))
        with self.assertRaisesRegex(ValueError, "profile_path"):
            make_policy(PolicyConfig("interference", critical_model_id=CRIT, critical_samples=16,
                                     critical_deadline_ms=50.0))


if __name__ == "__main__":
    unittest.main()
