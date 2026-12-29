import unittest

from adaptive_inference_serving.bench.accounting import NS, Window, quantile, service_drift, summarize
from adaptive_inference_serving.observe.derive import DerivedRun, RequestRow
from adaptive_inference_serving.types import RequestState as S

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


def _batch_run(spec: list[tuple], state=S.SUCCEEDED) -> DerivedRun:
    """spec: (class, dispatch_s, service_ms, device). One request per batch, all in `state`."""
    run = DerivedRun("r")
    for i, (cls, dispatch_s, service_ms, device) in enumerate(spec):
        start = round(dispatch_s * NS)
        row = RequestRow(f"r{i:04d}", "m", cls, 1, start, start, start + 50_000_000, state=state,
                         admitted_ns=start, dispatch_ns=start, batch_id=f"b{i:04d}",
                         terminal_ns=start + round(service_ms * 1e6))
        run.rows[row.request_id] = row
        run.batches[row.batch_id] = {"request_ids": [row.request_id], "dispatch_ns": start,
                                     "worker": {"device_uuid": device}}
    return run


def _critical_windows(service_ms_for_window, per_window: int = 10, device: str = "gpu0"):
    return [("critical", w * 5 + 0.1 + k * 0.4, service_ms_for_window(w), device)
            for w in range(6) for k in range(per_window)]


class ServiceDriftTest(unittest.TestCase):
    W = Window(0, 30 * NS, 40 * NS)

    def test_flat_service_time_is_within_the_limit(self):
        d = service_drift(_batch_run(_critical_windows(lambda w: 19.0 + 0.2 * (w % 2))), self.W)
        self.assertEqual(d["usable_windows"], 6)
        self.assertFalse(d["exceeded"])
        self.assertLess(d["ratio"], 1.05)

    def test_a_mid_run_slowdown_is_flagged_even_when_it_starts_early(self):
        d = service_drift(_batch_run(_critical_windows(lambda w: 19.0 if w < 1 else 29.0)), self.W)
        self.assertTrue(d["exceeded"])
        self.assertAlmostEqual(d["ratio"], 29.0 / 19.0, places=2)

    def test_a_speed_up_counts_too_because_it_is_the_same_change_seen_backwards(self):
        d = service_drift(_batch_run(_critical_windows(lambda w: 30.0 if w < 2 else 19.0)), self.W)
        self.assertTrue(d["exceeded"])

    def test_exactly_at_the_limit_is_not_exceeded(self):
        d = service_drift(_batch_run(_critical_windows(lambda w: 40.0 if w == 5 else 32.0)), self.W)
        self.assertFalse(d["exceeded"])
        self.assertAlmostEqual(d["ratio"], 1.25)

    def test_too_few_clean_batches_leave_the_ratio_unknown(self):
        d = service_drift(_batch_run(_critical_windows(lambda w: 19.0 if w < 3 else 90.0, per_window=4)), self.W)
        self.assertEqual((d["usable_windows"], d["ratio"], d["exceeded"]), (0, None, False))

    def test_batches_that_overlap_another_batch_on_the_same_device_are_not_clean(self):
        # background runs the whole time beside the critical batches: nothing is clean, so the slow-looking critical
        # service time (the policy's choice, not the device) can never invalidate the run
        crit = _critical_windows(lambda w: 19.0 if w < 3 else 40.0)
        background = [("background", w * 5 + 0.0, 4900.0, "gpu0") for w in range(6)]
        d = service_drift(_batch_run(crit + background), self.W)
        self.assertEqual((d["usable_windows"], d["exceeded"]), (0, False))

    def test_overlap_on_another_device_does_not_spoil_a_clean_batch(self):
        crit = _critical_windows(lambda w: 19.0 if w < 3 else 40.0, device="gpu0")
        background = [("background", w * 5 + 0.0, 4900.0, "gpu1") for w in range(6)]
        d = service_drift(_batch_run(crit + background), self.W)
        self.assertTrue(d["exceeded"])

    def test_failed_batches_and_batches_outside_the_window_do_not_count(self):
        run = _batch_run(_critical_windows(lambda w: 19.0))
        for tag, spec, state in (("f", [("critical", 1.0 + k * 0.1, 500.0, "gpu0") for k in range(30)], S.FAILED),
                                 ("o", [("critical", 35.0 + k, 500.0, "gpu0") for k in range(30)], S.SUCCEEDED)):
            extra = _batch_run(spec, state)
            for rid, row in extra.rows.items():
                run.rows[tag + rid] = row
            for bid, b in extra.batches.items():
                run.batches[tag + bid] = {**b, "request_ids": [tag + r for r in b["request_ids"]]}
        self.assertFalse(service_drift(run, self.W)["exceeded"])
