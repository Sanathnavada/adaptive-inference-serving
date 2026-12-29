import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.config import ProfileConfig, ProfileModeEntry, ProfileModelEntry
from adaptive_inference_serving.errors import ProfileError
from adaptive_inference_serving.profile.keys import DeviceFingerprint, Estimate, Missing
from adaptive_inference_serving.profile.runner import build_profile_store, check_campaign, plan_profile_runs, run_profile_campaign
from adaptive_inference_serving.profile.store import ProfileStore, write_store

ROOT = Path(__file__).resolve().parents[2]
ONE_DEVICE = """
schema_version = 1
execution_kind = "cpu_fake"
mode = "streams"
model_registry = "{registry}"
worker_slots = 2
max_outstanding = 512

[[devices]]
visible_index = 0
models = ["mobilenet_v3_large", "resnet50", "encoder6"]
"""
FAKE_FP = DeviceFingerprint("cpu_fake", "fake", "0", "0", "none")


def small_config(tmp: Path, repeats: int = 3) -> ProfileConfig:
    (tmp / "one.toml").write_text(ONE_DEVICE.format(registry=ROOT / "configs/models.toml"))
    return ProfileConfig(
        name="t", models=[ProfileModelEntry("resnet50", [8]), ProfileModelEntry("mobilenet_v3_large", [16])],
        modes=[ProfileModeEntry("streams", str(tmp / "one.toml"))], repeats=repeats, window_s=3.0, warmup_s=1.0,
        drain_timeout_s=3.0, cooldown_s=0.0)


class PlanTest(unittest.TestCase):
    def test_grid_has_solo_per_size_and_one_pair_run_per_size_combination(self):
        pc = ProfileConfig(
            name="t", models=[ProfileModelEntry("a", [4, 8]), ProfileModelEntry("b", [8, 16]),
                              ProfileModelEntry("c", [1])],
            modes=[ProfileModeEntry("streams", "x.toml"), ProfileModeEntry("serial", "y.toml", pairs=False)], repeats=2)
        runs, cut = plan_profile_runs(pc)
        self.assertEqual(cut, 0)
        streams = [r for r in runs if r.mode == "streams"]
        serial = [r for r in runs if r.mode == "serial"]
        solo = [r for r in streams if len(r.streams) == 1]
        pair = [r for r in streams if len(r.streams) == 2]
        self.assertEqual(len(solo), 5 * 2)  # 5 (model, size) cells x 2 repeats
        self.assertEqual(len(pair), (2 * 2 + 2 * 1 + 2 * 1) * 2)  # a-b 4, a-c 2, b-c 2 combinations x 2 repeats
        self.assertTrue(all(len(r.streams) == 1 for r in serial))  # a serial device cannot co-run
        self.assertEqual(len({r.name for r in runs}), len(runs))
        self.assertTrue(all(m1 != m2 for r in pair for (m1, _), (m2, _) in [r.streams]))  # never a model with itself
        self.assertEqual(runs, plan_profile_runs(pc)[0])  # the shuffle is deterministic

    def test_max_runs_cut_is_reported(self):
        pc = ProfileConfig(name="t", models=[ProfileModelEntry("a", [1]), ProfileModelEntry("b", [1])],
                           modes=[ProfileModeEntry("streams", "x.toml")], repeats=1, max_runs=2)
        runs, cut = plan_profile_runs(pc)
        self.assertEqual((len(runs), cut), (2, 1))


class CampaignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.pc = small_config(cls.tmp)
        cls.index = run_profile_campaign(cls.pc, cls.tmp / "out")
        cls.store_path = build_profile_store(cls.tmp / "out")
        cls.store = ProfileStore.load(cls.store_path, FAKE_FP)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_every_run_completed(self):
        self.assertEqual({e["status"] for e in self.index}, {"complete"})
        self.assertEqual(len(self.index), 3 * (2 + 1))  # 2 solo + 1 pair, 3 repeats

    def test_solo_and_directional_pair_records_exist_with_confidence(self):
        solo = self.store.lookup_solo("streams", "resnet50", 8, "host")
        self.assertIsInstance(solo, Estimate)
        self.assertEqual((solo.confidence, solo.overlap_status, solo.repeat_count), ("high", "solo", 3))
        self.assertAlmostEqual(solo.p50_ns / 1e6, 24.0, delta=6.0)  # fake cost: 4 ms + 2.5 ms x 8
        a = self.store.lookup_pair("streams", "resnet50", 8, "mobilenet_v3_large", 16, "host")
        b = self.store.lookup_pair("streams", "mobilenet_v3_large", 16, "resnet50", 8, "host")
        self.assertIsInstance(a, Estimate)
        self.assertIsInstance(b, Estimate)
        self.assertEqual((a.overlap_status, b.overlap_status), ("co_run", "co_run"))

    def test_directional_asymmetry_matches_the_fake_workers_penalties(self):
        solo_r = self.store.lookup_solo("streams", "resnet50", 8, "host").p50_ns
        solo_m = self.store.lookup_solo("streams", "mobilenet_v3_large", 16, "host").p50_ns
        pair_r = self.store.lookup_pair("streams", "resnet50", 8, "mobilenet_v3_large", 16, "host").p50_ns
        pair_m = self.store.lookup_pair("streams", "mobilenet_v3_large", 16, "resnet50", 8, "host").p50_ns
        self.assertGreater(pair_m / solo_m, 1.8)  # fake: mobilenet next to resnet x2.4
        self.assertLess(pair_r / solo_r, 1.6)  # fake: resnet next to mobilenet x1.2
        self.assertGreater(pair_m / solo_m, pair_r / solo_r)

    def test_unmeasured_cells_are_missing_not_interpolated(self):
        for result in (self.store.lookup_solo("streams", "resnet50", 4, "host"),
                       self.store.lookup_solo("contexts", "resnet50", 8, "host"),
                       self.store.lookup_solo("streams", "resnet50", 8, "resident"),
                       self.store.lookup_pair("streams", "resnet50", 8, "encoder6", 8, "host")):
            self.assertIsInstance(result, Missing)
            self.assertIn("no_record", result.reason)

    def test_coverage_reports_gaps(self):
        cov = self.store.coverage("streams", {"resnet50": [4, 8], "mobilenet_v3_large": [16]}, "host")
        self.assertEqual(len(cov["solo_missing"]), 1)
        self.assertEqual(len(cov["pair_missing"]), 2)  # resnet size 4 against mobilenet, both directions
        self.assertEqual(cov["low_confidence"], [])

    def test_a_store_for_another_device_or_an_edited_store_is_refused(self):
        other = dataclasses.replace(FAKE_FP, driver_version="999")
        with self.assertRaisesRegex(ProfileError, "different device .*driver_version"):
            ProfileStore.load(self.store_path, other)
        doc = json.loads(self.store_path.read_text())
        doc["records"][0]["service_p95_ns"] += 1
        edited = self.tmp / "edited.json"
        edited.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ProfileError, "content hash mismatch"):
            ProfileStore.load(edited, FAKE_FP)

    def test_a_store_is_never_overwritten_and_duplicates_are_refused(self):
        records = self.store.records()
        with self.assertRaises(FileExistsError):
            write_store(self.store_path, FAKE_FP, records, {})
        with self.assertRaisesRegex(ProfileError, "duplicate profile keys"):
            write_store(self.tmp / "dup.json", FAKE_FP, records + records[:1], {})

    def test_too_few_repeats_is_low_confidence(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        pc = small_config(tmp, repeats=1)
        run_profile_campaign(pc, tmp / "out")
        store = ProfileStore.load(build_profile_store(tmp / "out"), FAKE_FP)
        solo = store.lookup_solo("streams", "resnet50", 8, "host")
        self.assertEqual(solo.confidence, "low")  # one repeat is below the 3-repeat threshold

    def test_a_resumed_campaign_reuses_finished_runs(self):
        index = run_profile_campaign(self.pc, self.tmp / "out")
        self.assertEqual({e["status"] for e in index}, {"reused"})

    def test_check_campaign_accepts_a_complete_campaign(self):
        self.assertEqual(check_campaign(self.pc, self.tmp / "out"), [])

    def test_check_campaign_flags_a_run_that_served_nothing_and_cells_missing_from_the_store(self):
        copy = self.tmp / "tampered"
        shutil.copytree(self.tmp / "out", copy)
        victim = sorted((copy / "runs").glob("streams__solo__resnet50x8__r0"))[0]
        summary = json.loads((victim / "summary.json").read_text())
        summary["classes"]["all"].update(succeeded=0, rejected=summary["classes"]["all"]["offered"])
        (victim / "summary.json").write_text(json.dumps(summary))
        store = json.loads((copy / "profile.json").read_text())
        store["records"] = [r for r in store["records"] if r["key"]["victim"] != "mobilenet_v3_large"]
        (copy / "profile.json").write_text(json.dumps(store))
        problems = check_campaign(self.pc, copy)
        self.assertTrue(any("streams__solo__resnet50x8__r0" in x and "0 of" in x for x in problems), problems)
        self.assertTrue(any("missing from the store" in x for x in problems), problems)

    def test_check_campaign_flags_a_planned_run_that_never_ran(self):
        copy = self.tmp / "partial"
        shutil.copytree(self.tmp / "out", copy)
        shutil.rmtree(copy / "runs" / "streams__solo__resnet50x8__r1")
        self.assertTrue(any("planned but never ran" in x for x in check_campaign(self.pc, copy)))


if __name__ == "__main__":
    unittest.main()
