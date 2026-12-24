import csv
import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from gpulab.bench.matrix import calibrate_pace, run_suite
from gpulab.bench.report import pace_matching, suite_csv, suite_report
from gpulab.bench.run import run_fake
from gpulab.cli import main
from gpulab.config import load_run_config, load_scenario, load_suite
from gpulab.errors import ConfigError
from gpulab.observe.derive import export_views, load_events
from gpulab.runtime.models import ModelRegistry
from gpulab.serving.policies import PolicyConfig

ROOT = Path(__file__).resolve().parents[2]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ViewsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_csv_views_reconcile_with_the_summary_and_the_journal(self):
        cfg = load_run_config(ROOT / "configs/fake.toml")
        reg = ModelRegistry.load(cfg.model_registry)
        sc = load_scenario(ROOT / "configs/scenarios/historical_15.toml")
        summary = run_fake(cfg, sc, reg, 3, self.tmp / "r", policy=PolicyConfig("static_gate"))
        paths = export_views(self.tmp / "r")
        self.assertEqual([p.name for p in paths], ["requests.csv", "batches.csv", "decisions.csv"])
        requests = read_csv(self.tmp / "r/views/requests.csv")
        batches = read_csv(self.tmp / "r/views/batches.csv")
        decisions = read_csv(self.tmp / "r/views/decisions.csv")
        self.assertEqual(len(requests), summary["offered_total_in_run"])
        dispatches = [e for e in load_events(self.tmp / "r/events.jsonl") if e["kind"] == "dispatch"]
        self.assertEqual(len(batches), len(dispatches))
        self.assertEqual([d["batch_id"] for d in decisions], [b["batch_id"] for b in batches])
        self.assertTrue(all(d["policy"] == "static_gate" for d in decisions))
        # the same on-time count as the closed accounting says, recomputed from the exported rows of the window cohort
        w = summary["window"]
        crit = [r for r in requests if r["traffic_class"] == "critical" and r["deadline_ns"]
                and w["measure_start_ns"] <= int(r["intended_ns"]) < w["measure_end_ns"]]
        on_time = sum(r["deadline_met"] == "True" for r in crit)
        self.assertEqual(on_time, summary["classes"]["critical"]["on_time"])
        self.assertTrue(all(float(r["latency_ms"]) >= 0 for r in requests if r["latency_ms"]))
        self.assertEqual(sum(int(b["request_count"]) for b in batches), sum(r["batch_id"] != "" for r in requests))

    def test_export_command_and_missing_run(self):
        cfg = load_run_config(ROOT / "configs/fake.toml")
        run_fake(cfg, load_scenario(ROOT / "configs/scenarios/historical_15.toml"),
                 ModelRegistry.load(cfg.model_registry), 1, self.tmp / "r")
        self.assertEqual(main(["export", str(self.tmp / "r")]), 0)
        self.assertEqual(main(["export", str(self.tmp / "nope")]), 2)


class PaceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.suite = load_suite(ROOT / "configs/suites/fake_smoke.toml")

    def test_report_states_how_close_paced_is_to_the_gated_reference(self):
        run_suite(self.suite, self.tmp / "s")
        index = json.loads((self.tmp / "s/index.json").read_text())
        matches = pace_matching(self.tmp / "s", index)
        self.assertEqual(len(matches), self.suite.repetitions)  # one per seed block
        self.assertTrue(all(m["ratio"] > 0 for m in matches))
        text = suite_report(self.tmp / "s")
        self.assertIn("Paced background rate relative to the gated reference", text)
        self.assertEqual(("not matched" in text), not all(m["matched"] for m in matches))

    def test_suite_csv_has_one_row_per_run(self):
        run_suite(self.suite, self.tmp / "s")
        rows = list(csv.DictReader(suite_csv(self.tmp / "s").splitlines()))
        self.assertEqual(len(rows), len(self.suite.policies) * self.suite.repetitions)
        self.assertEqual({r["policy"] for r in rows}, {"uncontrolled", "static_gate", "paced"})
        self.assertTrue(all(r["status"] == "complete" for r in rows))
        self.assertTrue(all(float(r["background_samples_per_s"]) > 0 for r in rows))

    def test_calibration_runs_the_reference_on_disjoint_seeds_and_reports_a_rate(self):
        result = calibrate_pace(self.suite, self.suite.scenarios[0], self.tmp / "cal")
        self.assertTrue(set(result["seeds"]).isdisjoint(range(self.suite.seed_base, self.suite.seed_base + 2)))
        self.assertGreater(result["pace_rate_samples_per_s"], 0)
        self.assertEqual(json.loads((self.tmp / "cal/calibration.json").read_text())["reference_policy"], "static_gate")

    def test_calibration_refuses_evaluation_seeds_and_existing_directories(self):
        with self.assertRaisesRegex(ConfigError, "overlap the suite's evaluation seeds"):
            calibrate_pace(self.suite, self.suite.scenarios[0], self.tmp / "a", seeds=[self.suite.seed_base])
        (self.tmp / "b").mkdir()
        with self.assertRaises(FileExistsError):
            calibrate_pace(self.suite, self.suite.scenarios[0], self.tmp / "b")


if __name__ == "__main__":
    unittest.main()
