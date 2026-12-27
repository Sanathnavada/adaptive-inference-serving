import importlib.util
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "scripts/reports/p5_4_report.py"
spec = importlib.util.spec_from_file_location("p5_4_report", PATH)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ClassifyTest(unittest.TestCase):
    def test_rules_from_the_design(self):
        c = report.classify
        self.assertEqual(c(-0.3, 0.95), "helps")  # both thresholds are inclusive
        self.assertEqual(c(-1.0, 0.99), "helps")
        self.assertEqual(c(-0.5, 0.90), "trades")
        self.assertEqual(c(0.0, 1.0), "no effect")
        self.assertEqual(c(0.29, 0.96), "no effect")
        self.assertEqual(c(0.3, 1.0), "hurts")
        self.assertEqual(c(0.0, 0.79), "hurts")
        self.assertEqual(c(0.0, 0.90), "mixed")  # no miss change, background down 10%

    def test_trade_rule_against_the_lower_cap(self):
        self.assertTrue(report.trade_beats_lower_cap(0.5, 50.0, 0.4, 47.0))
        self.assertFalse(report.trade_beats_lower_cap(0.6, 50.0, 0.4, 47.0))  # misses above the lower cap plus 0.1
        self.assertFalse(report.trade_beats_lower_cap(0.4, 48.0, 0.4, 47.0))  # background under 1.05 times


if __name__ == "__main__":
    unittest.main()
