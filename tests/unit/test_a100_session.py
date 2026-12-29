import importlib.util
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.config import load_scenario, load_suite

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("a100_session", ROOT / "scripts/campaigns/a100_session.py")
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)

MS = 1_000_000


class DeriveLoadTest(unittest.TestCase):
    def test_the_derived_load_hits_its_predicted_miss_target_and_follows_the_card(self):
        plan = session.derive_load(p50_ns=20 * MS, p95_ns=22 * MS, overhead_ns=2 * MS, cv=1.5)
        self.assertEqual(plan.deadline_ms, 240.0)  # 10 x (22 + 2) ms
        self.assertAlmostEqual(plan.predicted_miss, session.FLOOR_TARGET, places=4)
        self.assertAlmostEqual(plan.busy_rate_per_s, plan.utilization * 1000 / 22, places=1)
        self.assertAlmostEqual(plan.quiet_rate_per_s, plan.busy_rate_per_s * 0.3, places=1)
        faster = session.derive_load(10 * MS, 11 * MS, 1 * MS, 1.5)
        self.assertGreater(faster.busy_rate_per_s, plan.busy_rate_per_s)
        self.assertLess(faster.deadline_ms, plan.deadline_ms)

    def test_burstier_arrivals_and_a_retry_scale_lower_the_load(self):
        calm = session.derive_load(20 * MS, 22 * MS, 2 * MS, cv=1.0)
        bursty = session.derive_load(20 * MS, 22 * MS, 2 * MS, cv=2.0)
        self.assertGreater(calm.utilization, bursty.utilization)
        retry = session.derive_load(20 * MS, 22 * MS, 2 * MS, cv=1.0, scale=0.7)
        self.assertAlmostEqual(retry.utilization, calm.utilization * 0.7, places=6)
        self.assertLess(retry.predicted_miss, calm.predicted_miss)

    def test_the_tail_formula_matches_the_known_mm1_case_and_a_tight_deadline_needs_light_load(self):
        # M/M/1 (exponential service, mean S): P(response > D) = exp(-(1 - rho) D / S); the formula uses D / S - 1 for
        # waiting plus one deterministic service, so it must sit below the M/M/1 tail at the same load
        rho, x = 0.7, 10.0
        self.assertLess(session.predicted_miss(rho, x, 1.0), __import__("math").exp(-(1 - rho) * x))
        self.assertLess(session.utilization_for_miss(4.0, 1.5, 0.01), 0.2)  # a 4-batch deadline leaves little room for bursts
        self.assertGreater(session.utilization_for_miss(16.0, 1.5, 0.01), 0.6)

    def test_bad_inputs_are_refused(self):
        for kwargs in ({"cv": 0.0}, {"cv": 1.5, "miss_target": 0.0}, {"cv": 1.5, "scale": 1.5}):
            with self.assertRaises(ValueError):
                session.derive_load(MS, MS, 0, **kwargs)
        with self.assertRaises(ValueError):
            session.derive_load(0, 0, 0, 1.5)


class RenderedFilesTest(unittest.TestCase):
    def test_the_scenario_and_suite_load_with_the_strict_loaders(self):
        plan = session.derive_load(20 * MS, 22 * MS, 2 * MS, 1.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "load.toml").write_text(session.scenario_text(
                "load", plan, "resnet50", 16, 1.5, 12.0, 2, 20000, "encoder6", 4, 8))
            (tmp / "floor.toml").write_text(session.scenario_text(
                "floor", plan, "resnet50", 16, 1.5, 12.0, 2, 20000, None, 4, 8))
            scn, floor = load_scenario(tmp / "load.toml"), load_scenario(tmp / "floor.toml")
            self.assertEqual([t.distribution for t in scn.traffic[:3]], ["gamma"] * 3)
            self.assertEqual(len(scn.traffic), 4)  # three critical phases and the closed-loop background
            self.assertEqual(len(floor.traffic), 3)
            self.assertEqual(scn.duration_s, 36.0)
            policies = [{"name": "uncontrolled"}, session.gate_policy(8, (4, 8, 16)),
                        {"name": "adaptive", "label": "adaptive", "control": {
                            "cap_ladder": [4, 8, 16], "floor_miss_ratio": "0.005", "target_miss_ratio": "0.020"}},
                        {"name": "interference", "label": "mb10", "fields": {
                            "profile_path": "p.json", "critical_model_id": "resnet50", "critical_samples": 16,
                            "critical_deadline_ms": plan.deadline_ms, "safety_margin_ms": 2.0, "miss_budget": 0.1}}]
            (tmp / "suite.toml").write_text(session.suite_text(
                "s", "configs/host_streams.toml", "streams", str(tmp / "load.toml"), 5, 21000, policies, "note"))
            suite = load_suite(tmp / "suite.toml")
            self.assertEqual([p.label or p.name for p in suite.policies], ["uncontrolled", "cap8", "adaptive", "mb10"])
            self.assertEqual(suite.policies[1].control.cap, 8)
            self.assertEqual(suite.policies[3].miss_budget, 0.1)
            self.assertFalse(suite.live)
            (tmp / "live.toml").write_text(session.suite_text(
                "s", "configs/fake.toml", "streams", str(tmp / "load.toml"), 1, 1, [{"name": "uncontrolled"}], "n", 0.5, True))
            self.assertTrue(load_suite(tmp / "live.toml").live)


class PickByRuleTest(unittest.TestCase):
    @staticmethod
    def rows(miss, bg, n=3):
        return [{"status": "complete", "miss": miss + i * 0.01, "bg": bg} for i in range(n)]

    def test_most_background_within_the_tolerance_of_the_floor_wins(self):
        cells = {"cap4": self.rows(0.5, 900), "cap8": self.rows(1.5, 1300), "cap16": self.rows(4.0, 1800)}
        self.assertEqual(session.pick_by_rule(cells, 0.5, "cap")[0], "cap8")

    def test_when_nothing_is_within_tolerance_the_lowest_miss_wins_and_says_so(self):
        cells = {"cap4": self.rows(5.0, 900), "cap8": self.rows(7.0, 1300)}
        label, why = session.pick_by_rule(cells, 0.0, "cap")
        self.assertEqual(label, "cap4")
        self.assertIn("lowest miss", why)

    def test_prefixes_do_not_mix_and_incomplete_runs_do_not_count(self):
        cells = {"cap8": [{"status": "invalid", "miss": None, "bg": None}], "mb10": self.rows(1.0, 1000)}
        self.assertIsNone(session.pick_by_rule(cells, 0.0, "cap")[0])
        self.assertEqual(session.pick_by_rule(cells, 0.0, "mb")[0], "mb10")


if __name__ == "__main__":
    unittest.main()
