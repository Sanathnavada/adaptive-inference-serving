import unittest

from gpulab.bench.accounting import NS, Window, quantile, summarize
from gpulab.observe.derive import DerivedRun, RequestRow
from gpulab.types import RequestState as S

MS = 1_000_000
W = Window(0, 10 * NS, 12 * NS)


def row(i, state, intended, terminal=None, deadline=None, cls="critical", samples=1):
    return RequestRow(f"r{i:02d}", "m", cls, samples, intended, intended, deadline, state=state, terminal_ns=terminal)


class QuantileTest(unittest.TestCase):
    def test_nearest_rank(self):
        v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        self.assertEqual((quantile(v, 0.5), quantile(v, 0.95), quantile(v, 0.99), quantile(v, 0.1)), (5.0, 10.0, 10.0, 1.0))
        self.assertIsNone(quantile([], 0.5))


class SummaryTest(unittest.TestCase):
    def build(self):
        rows = []
        # 5 on time (10..50 ms), 2 late (80, 90 ms), 1 rejected, 1 failed, 1 expired, 1 unfinished; deadline 60 ms
        for i, lat in enumerate([10, 20, 30, 40, 50]):
            rows.append(row(i, S.SUCCEEDED, 1 * NS, 1 * NS + lat * MS, 1 * NS + 60 * MS))
        for i, lat in enumerate([80, 90], start=5):
            rows.append(row(i, S.SUCCEEDED, 2 * NS, 2 * NS + lat * MS, 2 * NS + 60 * MS))
        rows.append(row(7, S.REJECTED, 3 * NS, 3 * NS, 3 * NS + 60 * MS))
        rows.append(row(8, S.FAILED, 3 * NS, 3 * NS + MS, 3 * NS + 60 * MS))
        rows.append(row(9, S.EXPIRED, 3 * NS, 3 * NS + 70 * MS, 3 * NS + 60 * MS))
        rows.append(row(10, S.DISPATCHED, 4 * NS, None, 4 * NS + 60 * MS))
        # background: one completes inside window, one only in drain, no deadlines
        rows.append(row(11, S.SUCCEEDED, 9 * NS, 9 * NS + 100 * MS, None, "background", 8))
        rows.append(row(12, S.SUCCEEDED, 9 * NS + 900 * MS, 10 * NS + 500 * MS, None, "background", 8))
        # offered outside the window: excluded from the cohort
        rows.append(row(13, S.SUCCEEDED, 11 * NS, 11 * NS + MS, None, "background", 8))
        return DerivedRun("run", {r.request_id: r for r in rows})

    def test_exact_critical_accounting(self):
        s = summarize(self.build(), W, "real_cuda")["classes"]["critical"]
        self.assertEqual((s["offered"], s["succeeded"], s["rejected"], s["failed"], s["expired"], s["unfinished"]),
                         (11, 7, 1, 1, 1, 1))
        self.assertEqual((s["on_time"], s["late"], s["misses"], s["offered_with_deadline"]), (5, 2, 6, 11))
        self.assertAlmostEqual(s["miss_rate"], 6 / 11)
        self.assertAlmostEqual(s["on_time_goodput_per_s"], 0.5)
        # successes only, no imputation: sorted [10,20,30,40,50,80,90] -> p50 rank 4, p95 rank 7
        self.assertEqual((s["latency_ms"]["n"], s["latency_ms"]["p50"], s["latency_ms"]["p95"]), (7, 40.0, 90.0))

    def test_background_window_vs_drain_and_cohort(self):
        run = self.build()
        out = summarize(run, W, "real_cuda")
        b = out["classes"]["background"]
        self.assertEqual((b["offered"], b["succeeded_no_deadline"], b["miss_rate"]), (2, 2, None))
        self.assertEqual((b["samples_succeeded_in_window"], b["samples_succeeded_in_drain"]), (8, 8))
        self.assertEqual(out["offered_outside_window"], 1)
        self.assertEqual(out["classes"]["all"]["offered"], 13)

    def test_result_after_cutoff_is_unfinished(self):
        run = DerivedRun("run", {"r00": row(0, S.SUCCEEDED, NS, 13 * NS, 2 * NS)})
        s = summarize(run, W, "real_cuda")["classes"]["critical"]
        self.assertEqual((s["unfinished"], s["succeeded"], s["on_time"], s["misses"]), (1, 0, 0, 1))


if __name__ == "__main__":
    unittest.main()
