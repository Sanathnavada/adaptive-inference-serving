import unittest

from adaptive_inference_serving.profile.aggregate import CO_RUN_OVERLAP, _condition, _overlap, build_records
from adaptive_inference_serving.profile.keys import BatchObservation, ProfileKey

MS = 1_000_000


def obs(run, i, model, samples, service_ms, overlap=0.0, peer=None, peer_samples=None, overhead_ms=1.0):
    return BatchObservation(run, f"b{i}", model, samples, i * 100 * MS, i * 100 * MS + round((service_ms + overhead_ms) * MS),
                            round(service_ms * MS), round((service_ms + overhead_ms) * MS), overlap, peer, peer_samples)


def solo_run(run, n, service_ms=20.0):
    return ({}, [obs(run, i, "m", 8, service_ms + (i % 5)) for i in range(n)])


class OverlapTest(unittest.TestCase):
    def test_no_other_batch_means_no_overlap(self):
        self.assertEqual(_overlap((0, 100), []), (0.0, None, None))

    def test_partial_and_full_overlap_are_measured_by_union(self):
        frac, model, samples = _overlap((0, 100), [(50, 150, "p", 4)])
        self.assertEqual((frac, model, samples), (0.5, "p", 4))
        frac, _, _ = _overlap((0, 100), [(-10, 200, "p", 4)])
        self.assertEqual(frac, 1.0)

    def test_overlapping_peers_are_not_double_counted(self):
        frac, model, _ = _overlap((0, 100), [(0, 60, "a", 1), (40, 100, "b", 1), (10, 20, "c", 1)])
        self.assertEqual(frac, 1.0)  # union covers everything once
        self.assertIn(model, {"a", "b"})  # the longest single overlap names the peer

    def test_batch_that_only_touches_at_an_endpoint_does_not_overlap(self):
        self.assertEqual(_overlap((0, 100), [(100, 200, "p", 1)])[0], 0.0)


class ConditionTest(unittest.TestCase):
    def test_conditions_by_overlap(self):
        self.assertEqual(_condition(obs("r", 0, "m", 8, 20, overlap=0.0)), (None, None))
        self.assertEqual(_condition(obs("r", 0, "m", 8, 20, overlap=0.049)), (None, None))
        self.assertIsNone(_condition(obs("r", 0, "m", 8, 20, overlap=0.3, peer="p", peer_samples=4)))  # partial: neither
        self.assertEqual(_condition(obs("r", 0, "m", 8, 20, overlap=CO_RUN_OVERLAP, peer="p", peer_samples=4)), ("p", 4))
        self.assertIsNone(_condition(obs("r", 0, "m", 8, 20, overlap=0.9, peer=None)))  # overlap without a known peer


class RecordsTest(unittest.TestCase):
    def test_solo_record_needs_three_repeats_and_enough_observations_for_high_confidence(self):
        runs = [solo_run(f"r{k}", 40) for k in range(3)]  # 120 observations over 3 repeats
        (rec,) = build_records(runs, "streams", "resident", "default")
        self.assertEqual((rec.confidence, rec.repeat_count, rec.n, rec.overlap_status), ("high", 3, 120, "solo"))
        self.assertEqual(rec.key, ProfileKey("streams", "m", 8, None, None, "resident", "default"))
        self.assertGreater(rec.service_p95_ns, rec.service_p50_ns)
        self.assertEqual(rec.overhead_p50_ns, MS)

    def test_two_repeats_or_few_observations_is_low_confidence(self):
        (a,) = build_records([solo_run("r0", 80), solo_run("r1", 80)], "streams", "resident", "default")
        self.assertEqual(a.confidence, "low")  # 160 observations but only 2 repeats
        (b,) = build_records([solo_run(f"r{k}", 20) for k in range(3)], "streams", "resident", "default")
        self.assertEqual(b.confidence, "low")  # 3 repeats but only 60 observations

    def test_runs_with_too_few_observations_do_not_count_as_a_repeat(self):
        runs = [solo_run("r0", 60), solo_run("r1", 60), solo_run("r2", 60), solo_run("r3", 3)]
        (rec,) = build_records(runs, "streams", "resident", "default")
        self.assertEqual(rec.repeat_count, 3)
        self.assertNotIn("r3", rec.run_ids)

    def test_pair_records_are_directional_and_keyed_by_the_partner(self):
        o = [obs("r0", i, "a", 8, 40, overlap=0.99, peer="b", peer_samples=16) for i in range(10)]
        o += [obs("r0", 100 + i, "b", 16, 25, overlap=0.99, peer="a", peer_samples=8) for i in range(10)]
        recs = {r.key.id(): r for r in build_records([({}, o)], "contexts", "host", "default")}
        a = recs["contexts|ax8|bx16|host|default"]
        b = recs["contexts|bx16|ax8|host|default"]
        self.assertEqual((a.overlap_status, b.overlap_status), ("co_run", "co_run"))
        self.assertEqual((a.service_p50_ns, b.service_p50_ns), (40 * MS, 25 * MS))

    def test_batches_that_only_partly_overlapped_are_left_out_of_both_conditions(self):
        o = [obs("r0", i, "a", 8, 40, overlap=0.3, peer="b", peer_samples=16) for i in range(20)]
        self.assertEqual(build_records([({}, o)], "streams", "host", "default"), [])


if __name__ == "__main__":
    unittest.main()
