import json
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.bench.report import suite_report


def _write_run(root: Path, name: str, status: str, p50: float | None) -> dict:
    run = root / name
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"status": status}))
    critical = {"miss_rate": 1.0 if p50 is None else 0.0, "latency_ms": {"p50": p50, "p95": p50, "p99": p50}, "unfinished": 0}
    (run / "summary.json").write_text(json.dumps({"classes": {"critical": critical, "all": {"unfinished": 0}}}))
    return {"run": name, "scenario": "s", "policy": "uncontrolled", "seed": 1, "status": status}


class SuiteReportInvalidRunTest(unittest.TestCase):
    def test_a_run_where_nothing_succeeded_is_counted_and_does_not_break_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = [_write_run(root, "a", "invalid", None), _write_run(root, "b", "invalid", None)]
            (root / "index.json").write_text(json.dumps(index))
            report = suite_report(root)
            self.assertIn("2 (2)", report)
            self.assertIn("n/a", report)


if __name__ == "__main__":
    unittest.main()
