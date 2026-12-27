import importlib.util
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "scripts/reports/phase_scores.py"
spec = importlib.util.spec_from_file_location("phase_scores", PATH)
scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)


class ClassifyTest(unittest.TestCase):
    def test_rules_from_the_design(self):
        c = scores.classify
        self.assertEqual(c(1.05, 0.5, 0.5), "wins")  # thresholds inclusive
        self.assertEqual(c(1.30, 0.0, 0.0), "wins")
        self.assertEqual(c(1.30, 0.6, 0.0), "different operating point")  # more background but misses up past the allowance
        self.assertEqual(c(1.30, 0.0, 0.7), "different operating point")  # quiet phases got worse
        self.assertEqual(c(1.0, -0.5, 0.0), "safer")
        self.assertEqual(c(0.96, -1.0, 0.0), "safer")
        self.assertEqual(c(0.90, 0.0, 0.0), "loses")
        self.assertEqual(c(1.20, 1.0, 0.0), "loses")
        self.assertEqual(c(0.90, -1.0, 0.0), "different operating point")  # less background for fewer misses


if __name__ == "__main__":
    unittest.main()
