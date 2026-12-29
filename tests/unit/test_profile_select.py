import unittest

from adaptive_inference_serving.profile.keys import DeviceFingerprint, Missing, ProfileKey, ProfileRecord
from adaptive_inference_serving.profile.select import Workload, rank_modes, score_mode
from adaptive_inference_serving.profile.store import ProfileStore
from adaptive_inference_serving.serving.estimates import Protected, largest_feasible_size

MS = 1_000_000
FP = DeviceFingerprint("gpu", "u", "7.5", "1", "t")
CRIT, BG = "mobilenet_v3_large", "resnet50"
W = Workload(CRIT, 16, 50.0, BG, 8)  # budget 48 ms


def rec(mode, victim, vs, partner, ps, p95_ms, p50_ms=None, overhead_ms=1.0, confidence="high"):
    key = ProfileKey(mode, victim, vs, partner, ps, "resident", "default")
    p50 = round((p50_ms if p50_ms is not None else p95_ms * 0.9) * MS)
    return ProfileRecord(key, 300, 3, p50, round(p95_ms * MS), round(p95_ms * MS), round(p95_ms * MS),
                         round(overhead_ms * MS), 100.0, 0.0 if partner is None else 0.99,
                         "solo" if partner is None else "co_run", confidence, ("r",))


def solos(mode, crit_ms=23.0, bg_ms=60.0):
    return [rec(mode, CRIT, 16, None, None, crit_ms), rec(mode, BG, 8, None, None, bg_ms)]


def store(*records):
    return ProfileStore(FP, list(records), "hash0123456789", {})


class SelectTest(unittest.TestCase):
    def test_mode_whose_co_run_keeps_the_deadline_beats_one_that_misses_it(self):
        s = store(*solos("streams"), rec("streams", CRIT, 16, BG, 8, 80), rec("streams", BG, 8, CRIT, 16, 80),
                  *solos("contexts"), rec("contexts", CRIT, 16, BG, 8, 40), rec("contexts", BG, 8, CRIT, 16, 95))
        ranked = rank_modes(s, s.conditions(), W)
        self.assertEqual([r.mode for r in ranked], ["contexts", "streams"])
        self.assertEqual((ranked[0].verdict, ranked[1].verdict), ("co_run_meets_deadline", "co_run_misses_deadline"))

    def test_among_modes_that_meet_the_deadline_more_background_throughput_wins(self):
        s = store(*solos("a"), rec("a", CRIT, 16, BG, 8, 30), rec("a", BG, 8, CRIT, 16, 120, p50_ms=120),
                  *solos("b"), rec("b", CRIT, 16, BG, 8, 30), rec("b", BG, 8, CRIT, 16, 70, p50_ms=70))
        self.assertEqual([r.mode for r in rank_modes(s, s.conditions(), W)], ["b", "a"])

    def test_among_modes_that_miss_the_least_harm_wins(self):
        s = store(*solos("a"), rec("a", CRIT, 16, BG, 8, 90), rec("a", BG, 8, CRIT, 16, 70),
                  *solos("b"), rec("b", CRIT, 16, BG, 8, 60), rec("b", BG, 8, CRIT, 16, 90))
        self.assertEqual([r.mode for r in rank_modes(s, s.conditions(), W)], ["b", "a"])

    def test_missing_or_low_confidence_cells_are_unknown_and_ranked_last(self):
        s = store(*solos("streams"), rec("streams", CRIT, 16, BG, 8, 80), rec("streams", BG, 8, CRIT, 16, 80),
                  *solos("contexts"), rec("contexts", CRIT, 16, BG, 8, 20, confidence="low"),
                  rec("contexts", BG, 8, CRIT, 16, 50))
        ranked = rank_modes(s, s.conditions(), W)
        self.assertEqual([r.mode for r in ranked], ["streams", "contexts"])
        self.assertEqual(ranked[1].verdict, "unknown")
        self.assertIn("critical_pair=low_confidence", ranked[1].reason)
        self.assertIsNone(ranked[1].critical_corun_p95_ms)

    def test_serial_mode_is_scored_from_its_solo_worst_case(self):
        s = store(*solos("serial", crit_ms=23.0, bg_ms=60.0))
        score = score_mode(s, "serial", "resident", "default", W)
        self.assertEqual(score.verdict, "co_run_misses_deadline")  # wait for a 60 ms batch, then 23 ms, plus overhead
        self.assertAlmostEqual(score.critical_corun_p95_ms, 85.0, places=3)
        quick = store(*solos("serial", crit_ms=10.0, bg_ms=20.0))
        self.assertEqual(score_mode(quick, "serial", "resident", "default", W).verdict, "co_run_meets_deadline")

    def test_serial_cost_model_gives_the_policy_a_worst_case_and_a_batch_quantum(self):
        s = store(rec("serial", CRIT, 16, None, None, 18.5), rec("serial", BG, 8, None, None, 46.0),
                  rec("serial", BG, 4, None, None, 24.0))
        cost = s.cost_model("serial", "resident")
        pair = cost.pair(CRIT, 16, BG, 4)
        self.assertEqual(pair.overlap_status, "serialized")
        self.assertAlmostEqual((pair.p95_ns + pair.overhead_ns) / MS, 18.5 + 24.0 + 2.0, places=3)
        protected = Protected(CRIT, 16, 50 * MS, 2 * MS)
        size, reason = largest_feasible_size(cost, protected, BG)
        self.assertEqual((size, reason), (4, "largest_feasible"))  # 8 would wait 46 ms behind itself and miss

    def test_serial_worst_case_is_unknown_when_a_solo_cell_is_missing(self):
        s = store(rec("serial", CRIT, 16, None, None, 18.5))
        self.assertIsInstance(s.cost_model("serial", "resident").pair(CRIT, 16, BG, 4), Missing)

    def test_conditions_lists_every_mode_placement_and_priority(self):
        s = store(*solos("serial"), *solos("contexts"))
        self.assertEqual(s.conditions(), [("contexts", "resident", "default"), ("serial", "resident", "default")])


if __name__ == "__main__":
    unittest.main()
