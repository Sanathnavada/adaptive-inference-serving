import unittest

from adaptive_inference_serving.profile.evaluate import evaluate_predictions
from adaptive_inference_serving.profile.keys import BatchObservation, Estimate, Missing

MS = 1_000_000


def est(p50_ms, p95_ms, confidence="high"):
    return Estimate("r", round(p50_ms * MS), round(p95_ms * MS), MS, 300, 3, confidence, "co_run")


class Cost:
    def __init__(self, solo=None, pair=None):
        self._solo, self._pair = solo or {}, pair or {}

    def solo(self, model_id, samples):
        return self._solo.get((model_id, samples), Missing("no_record:solo"))

    def pair(self, victim, vs, partner, ps):
        return self._pair.get((victim, vs, partner, ps), Missing("no_record:pair"))

    def sizes(self, model_id):
        return ()


def obs(model, samples, service_ms, overlap=0.0, peer=None, peer_samples=None, i=0):
    return BatchObservation("r", f"b{i}", model, samples, 0, 1, round(service_ms * MS), round(service_ms * MS) + MS,
                            overlap, peer, peer_samples)


class EvaluateTest(unittest.TestCase):
    def test_coverage_and_error_are_reported_per_condition(self):
        cost = Cost(solo={("m", 8): est(20, 24)}, pair={("m", 8, "p", 4): est(40, 50)})
        runs = [[obs("m", 8, 20 + (i % 3), i=i) for i in range(30)]
                + [obs("m", 8, 40 + (i % 12), 0.99, "p", 4, i=100 + i) for i in range(20)]]
        rows, summary = evaluate_predictions(cost, runs)
        solo, pair = rows
        self.assertEqual((solo.partner, pair.partner), (None, "p"))
        self.assertEqual(solo.p95_coverage, 1.0)  # observed 20..22 against a predicted p95 of 24
        self.assertLess(solo.median_rel_error_p50, 0.1)
        self.assertEqual(pair.batches, 20)
        self.assertLess(pair.median_rel_error_p50, 0.15)
        self.assertGreater(pair.solo_only_rel_error_p50, 0.9)  # ignoring the partner would be off by about 2x
        self.assertEqual(summary["coverage"], 1.0)

    def test_a_condition_with_no_record_lowers_coverage_instead_of_vanishing(self):
        cost = Cost(solo={("m", 8): est(20, 24)})
        runs = [[obs("m", 8, 20, i=i) for i in range(10)] + [obs("m", 8, 45, 0.99, "p", 4, i=50 + i) for i in range(10)]]
        rows, summary = evaluate_predictions(cost, runs)
        missing = [r for r in rows if not r.estimated]
        self.assertEqual(len(missing), 1)
        self.assertIn("no_record", missing[0].reason)
        self.assertEqual(summary["coverage"], 0.5)

    def test_low_confidence_records_do_not_count_as_estimates(self):
        cost = Cost(solo={("m", 8): est(20, 24, confidence="low")})
        rows, summary = evaluate_predictions(cost, [[obs("m", 8, 20, i=i) for i in range(5)]])
        self.assertFalse(rows[0].estimated)
        self.assertEqual(summary["coverage"], 0.0)

    def test_partly_overlapped_batches_are_counted_not_scored(self):
        cost = Cost(solo={("m", 8): est(20, 24)})
        runs = [[obs("m", 8, 20, i=0), obs("m", 8, 30, 0.3, "p", 4, i=1)]]
        rows, summary = evaluate_predictions(cost, runs)
        self.assertEqual(summary["unclassified_partial_overlap"], 1)
        self.assertEqual(sum(r.batches for r in rows), 1)

    def test_slow_tail_shows_up_as_coverage_below_target(self):
        cost = Cost(solo={("m", 8): est(20, 24)})
        runs = [[obs("m", 8, 20, i=i) for i in range(10)] + [obs("m", 8, 40, i=20 + i) for i in range(10)]]
        rows, _ = evaluate_predictions(cost, runs)
        self.assertEqual(rows[0].p95_coverage, 0.5)


if __name__ == "__main__":
    unittest.main()
