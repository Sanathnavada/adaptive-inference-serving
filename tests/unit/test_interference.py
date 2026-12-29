import unittest

from adaptive_inference_serving.profile.keys import Estimate, Missing
from adaptive_inference_serving.serving.batching import Proposal
from adaptive_inference_serving.serving.estimates import (Protected, critical_harm, largest_feasible_size, queue_exposure,
                                      remaining_finish_ns)
from adaptive_inference_serving.serving.interference import InterferencePolicy
from adaptive_inference_serving.serving.policies import Action, DeviceView, Defer, SlotView, Snapshot

MS = 1_000_000
CRIT, BG = "mobilenet_v3_large", "resnet50"


def est(p95_ms, overhead_ms=1.0, confidence="high", rid="r"):
    return Estimate(rid, round(p95_ms * MS * 0.9), round(p95_ms * MS), round(overhead_ms * MS), 300, 3, confidence,
                    "co_run")


class Table:
    """A hand-written cost model: {(victim, vs, partner, ps): Estimate}. Anything absent is Missing."""

    def __init__(self, pairs, sizes):
        self.pairs, self._sizes = pairs, sizes

    def solo(self, model_id, samples):
        return Missing("no_record:solo")

    def pair(self, victim, vs, partner, ps):
        return self.pairs.get((victim, vs, partner, ps), Missing(f"no_record:{victim}x{vs}|{partner}x{ps}"))

    def sizes(self, model_id):
        return self._sizes.get(model_id, ())


PAIRS = {(CRIT, 16, BG, 2): est(30, rid="m16|r2"), (CRIT, 16, BG, 4): est(40, rid="m16|r4"),
         (CRIT, 16, BG, 8): est(65, rid="m16|r8")}
TABLE = Table(PAIRS, {BG: (2, 4, 8), CRIT: (16,)})
PROTECTED = Protected(CRIT, 16, 50 * MS, 2 * MS)  # budget 48 ms


def policy(cost=TABLE, when_exposed="admit"):
    p = InterferencePolicy(PROTECTED, when_exposed=when_exposed)
    p.bind_cost_models({"gpu0": cost} if cost else {}, "loaded:test" if cost else "fallback:none")
    return p


def prop(model, cls, samples, deadline=None, seq=1):
    return Proposal(model, cls, (f"{model}-{seq}",), samples, deadline, 0, seq, "immediate")


def device(slots, models=(CRIT, BG)):
    return DeviceView("gpu0", 0, True, frozenset(models), tuple(slots))


def idle(n=2):
    return [SlotView(i, False) for i in range(n)]


def running_critical(slot_id=0, dispatch_ns=0, deadline_ns=50 * MS, samples=16):
    return SlotView(slot_id, True, CRIT, "critical", samples, dispatch_ns, deadline_ns=deadline_ns)


def snap(slots, now=0, queued=None):
    return Snapshot(now, (device(slots),), queued or {})


class EstimatesTest(unittest.TestCase):
    def test_harm_is_ok_exceeds_or_unknown_and_never_assumed_safe(self):
        budget = 48 * MS
        self.assertEqual(critical_harm(TABLE, CRIT, 16, BG, 4, budget).state, "ok")
        v = critical_harm(TABLE, CRIT, 16, BG, 8, budget)
        self.assertEqual((v.state, v.finish_ns), ("exceeds", 66 * MS))  # p95 65 ms plus 1 ms overhead
        self.assertEqual(critical_harm(TABLE, CRIT, 16, BG, 1, budget).state, "unknown")
        low = Table({(CRIT, 16, BG, 4): est(10, confidence="low")}, {})
        self.assertEqual(critical_harm(low, CRIT, 16, BG, 4, budget).state, "unknown")  # low confidence is unknown

    def test_boundary_exactly_at_the_budget_is_ok(self):
        t = Table({(CRIT, 16, BG, 4): est(47, overhead_ms=1.0)}, {})
        self.assertEqual(critical_harm(t, CRIT, 16, BG, 4, 48 * MS).state, "ok")
        t = Table({(CRIT, 16, BG, 4): est(47.001, overhead_ms=1.0)}, {})
        self.assertEqual(critical_harm(t, CRIT, 16, BG, 4, 48 * MS).state, "exceeds")

    def test_remaining_time_never_drops_below_the_floor(self):
        self.assertEqual(remaining_finish_ns(40 * MS, MS, 10 * MS, MS), 31 * MS)
        self.assertEqual(remaining_finish_ns(40 * MS, MS, 90 * MS, MS), 2 * MS)  # ran past p95: not assumed done

    def test_quantum_is_the_largest_feasible_size(self):
        self.assertEqual(largest_feasible_size(TABLE, PROTECTED, BG), (4, "largest_feasible"))

    def test_quantum_reports_why_no_size_qualifies(self):
        tight = Protected(CRIT, 16, 20 * MS, 2 * MS)
        self.assertEqual(largest_feasible_size(TABLE, tight, BG), (None, "no_size_fits_budget"))
        empty = Table({}, {BG: (2, 4)})
        self.assertEqual(largest_feasible_size(empty, PROTECTED, BG), (None, "unknown_for_every_size"))
        self.assertEqual(largest_feasible_size(empty, PROTECTED, "encoder6"), (None, "no_profile_for:encoder6"))


class QuantumTest(unittest.TestCase):
    def test_only_background_models_other_than_the_protected_one_get_a_cap(self):
        p = policy()
        self.assertEqual(p.batch_cap(BG, "background"), (4, "largest_feasible"))
        self.assertIsNone(p.batch_cap(BG, "critical"))
        self.assertIsNone(p.batch_cap(CRIT, "background"))

    def test_no_profile_means_no_cap(self):
        self.assertIsNone(policy(cost=None).batch_cap(BG, "background"))

    def test_rebinding_a_cost_model_discards_cached_caps(self):
        p = policy()
        self.assertEqual(p.batch_cap(BG, "background")[0], 4)
        p.bind_cost_models({"gpu0": Table({}, {BG: (2, 4)})}, "loaded:other")
        self.assertEqual(p.batch_cap(BG, "background"), (None, "unknown_for_every_size"))


class PerCardTest(unittest.TestCase):
    """A profile describes one card: each device uses its own cost model and a device without one is a strict gate."""
    SLOWER = Table({(CRIT, 16, BG, 2): est(30, rid="slow|r2"), (CRIT, 16, BG, 4): est(60, rid="slow|r4")},
                   {BG: (2, 4, 8), CRIT: (16,)})

    @staticmethod
    def two_cards(slots_a, slots_b):
        views = (DeviceView("gpu0", 0, True, frozenset((CRIT, BG)), tuple(slots_a)),
                 DeviceView("gpu1", 1, True, frozenset((CRIT, BG)), tuple(slots_b)))
        return Snapshot(0, views, {})

    def test_the_cap_is_the_smallest_of_the_per_card_caps_and_says_so(self):
        p = InterferencePolicy(PROTECTED)
        p.bind_cost_models({"gpu0": TABLE, "gpu1": self.SLOWER}, "loaded:a+b")
        self.assertEqual(p.batch_cap(BG, "background"), (2, "largest_feasible|min_over_2_devices"))

    def test_a_card_without_a_profile_adds_no_cap_of_its_own(self):
        p = InterferencePolicy(PROTECTED)
        p.bind_cost_models({"gpu0": TABLE}, "fallback:gpu1: no store")
        self.assertEqual(p.batch_cap(BG, "background"), (4, "largest_feasible"))

    def test_each_card_is_admitted_by_its_own_profile(self):
        p = InterferencePolicy(PROTECTED)
        p.bind_cost_models({"gpu0": TABLE, "gpu1": self.SLOWER}, "loaded:a+b")
        both_running = [running_critical(), SlotView(1, False)]
        a = p.choose(self.two_cards(both_running, both_running), [prop(BG, "background", 4)])
        self.assertIsInstance(a, Action)
        self.assertEqual(a.device_uuid, "gpu0")  # 4 samples fit gpu0's profile; gpu1's own profile says 4 would miss
        self.assertIn("co_run_within_margin", a.reason)

    def test_a_card_without_a_profile_holds_background_next_to_critical_work(self):
        p = InterferencePolicy(PROTECTED)
        p.bind_cost_models({"gpu0": TABLE}, "fallback:gpu1: no store")
        busy_a = [running_critical(0), running_critical(1)]  # gpu0 has no free slot
        d = p.choose(self.two_cards(busy_a, [running_critical(), SlotView(1, False)]), [prop(BG, "background", 2)])
        self.assertIsInstance(d, Defer)
        self.assertIn("no_profile", d.reason)


class AdmissionTest(unittest.TestCase):
    def choose(self, p, slots, proposals, now=0):
        return p.choose(snap(slots, now), proposals)

    def test_critical_is_dispatched_first_and_never_held(self):
        a = self.choose(policy(), idle(), [prop(BG, "background", 4, seq=1), prop(CRIT, "critical", 16, 50 * MS, 2)])
        self.assertIsInstance(a, Action)
        self.assertEqual(a.proposal.traffic_class, "critical")

    def test_idle_device_admits_a_batch_that_fits_the_critical_budget(self):
        a = self.choose(policy(), idle(), [prop(BG, "background", 4)])
        self.assertIsInstance(a, Action)
        self.assertIn("idle_feasible_for_arrival", a.reason)

    def test_idle_device_with_an_exposed_batch_is_admitted_and_logged_by_default(self):
        a = self.choose(policy(), idle(), [prop(BG, "background", 8)])
        self.assertIsInstance(a, Action)
        self.assertIn("idle_exposed:exceeds", a.reason)

    def test_exposed_batch_is_held_when_configured_to_hold(self):
        d = self.choose(policy(when_exposed="hold"), idle(), [prop(BG, "background", 8)])
        self.assertIsInstance(d, Defer)
        self.assertIn("idle_exposed", d.reason)

    def test_unknown_size_is_exposed_not_assumed_safe(self):
        d = self.choose(policy(when_exposed="hold"), idle(), [prop(BG, "background", 1)])
        self.assertIsInstance(d, Defer)
        self.assertIn("unknown", d.reason)

    def test_running_critical_allows_a_co_run_whose_measured_cost_fits(self):
        a = self.choose(policy(), [running_critical(), SlotView(1, False)], [prop(BG, "background", 4)], now=10 * MS)
        self.assertIsInstance(a, Action)  # remaining 40-10 plus 1 overhead: finishes at 41 ms, budget 48 ms
        self.assertEqual(a.reason, "co_run_within_margin")

    def test_running_critical_blocks_a_co_run_that_would_make_it_late(self):
        d = self.choose(policy(), [running_critical(), SlotView(1, False)], [prop(BG, "background", 8)], now=10 * MS)
        self.assertIsInstance(d, Defer)
        self.assertIn("critical_in_flight_would_miss", d.reason)

    def test_running_critical_with_unknown_pair_blocks_risky_co_run(self):
        d = self.choose(policy(), [running_critical(), SlotView(1, False)], [prop(BG, "background", 1)])
        self.assertIsInstance(d, Defer)
        self.assertIn("unknown_pair_risk", d.reason)

    def test_running_critical_with_low_confidence_pair_blocks_co_run(self):
        low = Table({(CRIT, 16, BG, 4): est(10, confidence="low", rid="low")}, {BG: (4,)})
        d = self.choose(policy(low), [running_critical(), SlotView(1, False)], [prop(BG, "background", 4)])
        self.assertIsInstance(d, Defer)
        self.assertIn("unknown_pair_risk:low", d.reason)

    def test_critical_already_past_p95_is_not_assumed_finished(self):
        slots = [running_critical(dispatch_ns=0), SlotView(1, False)]
        d = self.choose(policy(), slots, [prop(BG, "background", 4)], now=47 * MS)
        # remaining floor 1 ms plus 1 ms overhead: 49 ms, over deadline 50 minus 2 ms margin
        self.assertIsInstance(d, Defer)

    def test_critical_without_a_deadline_in_flight_is_protected(self):
        slots = [running_critical(deadline_ns=None), SlotView(1, False)]
        d = self.choose(policy(), slots, [prop(BG, "background", 4)])
        self.assertIsInstance(d, Defer)
        self.assertIn("without_deadline", d.reason)

    def test_waiting_critical_is_protected_by_its_own_deadline(self):
        # the critical model's only instance is busy (so it cannot start), a second critical batch waits
        slots = [running_critical(), SlotView(1, False)]
        waiting = prop(CRIT, "critical", 16, deadline=30 * MS, seq=2)
        d = self.choose(policy(), slots, [waiting, prop(BG, "background", 4, seq=3)], now=0)
        self.assertIsInstance(d, Defer)  # a 4-sample partner costs 41 ms, the waiting batch has only 28 ms
        self.assertIn("critical_waiting_would_miss", d.reason)

    def test_without_a_profile_the_policy_is_a_strict_gate_and_says_so(self):
        p = policy(cost=None)
        a = self.choose(p, idle(), [prop(BG, "background", 4)])
        self.assertIsInstance(a, Action)
        self.assertIn("no_profile", a.reason)
        d = self.choose(p, [running_critical(), SlotView(1, False)], [prop(BG, "background", 4)])
        self.assertIsInstance(d, Defer)
        self.assertIn("no_profile", d.reason)

    def test_every_decision_carries_its_reason_in_the_trace(self):
        a = self.choose(policy(), idle(), [prop(BG, "background", 4)])
        self.assertTrue(a.reason)
        self.assertEqual(a.policy, "interference")

    def test_bad_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            InterferencePolicy(PROTECTED, when_exposed="sometimes")


if __name__ == "__main__":
    unittest.main()


class SoloTable(Table):
    def __init__(self, pairs, sizes, solos):
        super().__init__(pairs, sizes)
        self.solos = solos

    def solo(self, model_id, samples):
        return self.solos.get((model_id, samples), Missing(f"no_record:solo:{model_id}x{samples}"))


SOLOS = {(CRIT, 16): est(19.4, rid="m16"), (BG, 2): est(14, rid="r2"), (BG, 4): est(24, rid="r4"),
         (BG, 8): est(47, rid="r8")}
QTABLE = SoloTable(PAIRS, {BG: (2, 4, 8), CRIT: (16,)}, SOLOS)
RATE = 15.0


class QueueExposureTest(unittest.TestCase):
    def test_exposure_is_rate_times_the_window_where_an_arrival_misses(self):
        # size 4: co-run 40+1 ms, next solo 19.4+1 ms (background ends first): window 41+20.4-48 = 13.4 ms
        e = queue_exposure(QTABLE, PROTECTED, BG, 4, RATE, 0.3)
        self.assertEqual(e.state, "ok")
        self.assertAlmostEqual(e.window_ns / MS, 13.4)
        self.assertAlmostEqual(e.expected_misses, RATE * 0.0134)
        self.assertEqual(queue_exposure(QTABLE, PROTECTED, BG, 4, RATE, 0.1).state, "exceeds")

    def test_a_short_batch_has_no_window_and_zero_exposure(self):
        tight = Protected(CRIT, 16, 80 * MS, 2 * MS)
        e = queue_exposure(QTABLE, tight, BG, 4, RATE, 0.0)
        self.assertEqual((e.state, e.window_ns, e.expected_misses), ("ok", 0, 0.0))

    def test_next_batch_is_slowed_again_when_the_background_batch_outlasts_the_critical_one(self):
        long_bg = SoloTable(PAIRS, {BG: (4,)}, {**SOLOS, (BG, 4): est(60, rid="r4")})
        e = queue_exposure(long_bg, PROTECTED, BG, 4, RATE, 1.0)
        self.assertAlmostEqual(e.window_ns / MS, 41 + 41 - 48)

    def test_any_missing_measurement_is_unknown(self):
        no_solo = SoloTable(PAIRS, {BG: (4,)}, {})
        self.assertEqual(queue_exposure(no_solo, PROTECTED, BG, 4, RATE, 1.0).state, "unknown")
        self.assertEqual(queue_exposure(QTABLE, PROTECTED, BG, 1, RATE, 1.0).state, "unknown")

    def test_quantum_follows_the_budget_and_the_rate(self):
        self.assertEqual(largest_feasible_size(QTABLE, PROTECTED, BG, RATE, 0.3)[0], 4)
        self.assertEqual(largest_feasible_size(QTABLE, PROTECTED, BG, RATE, 0.1)[0], 2)
        self.assertEqual(largest_feasible_size(QTABLE, PROTECTED, BG, RATE, 0.01),
                         (None, "no_size_fits_miss_budget"))
        self.assertEqual(largest_feasible_size(QTABLE, PROTECTED, BG, 5.0, 0.1)[0], 4)  # a lower rate allows more
        self.assertEqual(largest_feasible_size(QTABLE, PROTECTED, BG)[0], 4)  # no budget: the worst-case rule


def qpolicy(budget=0.1, when_exposed="admit", window_s=10.0):
    p = InterferencePolicy(PROTECTED, when_exposed=when_exposed, miss_budget=budget,
                           arrival_window_ns=round(window_s * 1e9))
    p.bind_cost_models({"gpu0": QTABLE}, "loaded:test")
    return p


def feed(p, rate_per_s, seconds, start_ns=0):
    step = round(1e9 / rate_per_s)
    t = start_ns
    for _ in range(round(rate_per_s * seconds)):
        p.on_arrival(CRIT, "critical", t)
        t += step
    return t


class QueueAwarePolicyTest(unittest.TestCase):
    def test_rate_is_unknown_until_enough_arrivals_and_the_decision_says_so(self):
        p = qpolicy()
        self.assertIsNone(p.arrival_rate_per_s(0))
        a = p.choose(snap(idle(), 0), [prop(BG, "background", 8)])
        self.assertIsInstance(a, Action)  # worst-case rule applies (idle, exposed, admit)
        feed(p, RATE, 0.3)  # 4 arrivals
        self.assertIsNone(p.arrival_rate_per_s(300 * MS))
        a = p.choose(snap(idle(), 300 * MS), [prop(BG, "background", 4)])
        self.assertIn("rate_unknown", a.reason)

    def test_rate_is_measured_over_the_window_and_old_arrivals_leave_it(self):
        p = qpolicy(window_s=2.0)
        end = feed(p, 10.0, 5.0)
        self.assertAlmostEqual(p.arrival_rate_per_s(end), 10.0, delta=0.6)
        self.assertEqual(p.arrival_rate_per_s(end + 10_000_000_000), None)  # everything aged out

    def test_only_critical_arrivals_of_the_protected_model_count(self):
        p = qpolicy()
        for t in range(20):
            p.on_arrival(BG, "background", t * 10 * MS)
            p.on_arrival(CRIT, "background", t * 10 * MS)
        self.assertIsNone(p.arrival_rate_per_s(300 * MS))

    def test_cap_tracks_the_measured_rate(self):
        p = qpolicy(budget=0.1)
        feed(p, 15.0, 6.0)
        self.assertEqual(p.batch_cap(BG, "background")[0], 2)
        slow = qpolicy(budget=0.1)
        feed(slow, 5.0, 6.0)
        self.assertEqual(slow.batch_cap(BG, "background")[0], 4)

    def test_an_exposed_size_is_held_next_to_critical_work_and_follows_when_exposed_when_idle(self):
        p = qpolicy(budget=0.1)
        now = feed(p, RATE, 6.0)
        a = p.choose(snap(idle(), now), [prop(BG, "background", 4)])  # idle: admitted by when_exposed, logged
        self.assertIsInstance(a, Action)
        self.assertIn("idle_queue_exposure_exceeds", a.reason)
        d = p.choose(snap([running_critical(0, dispatch_ns=now, deadline_ns=now + 50 * MS), SlotView(1, False)], now),
                     [prop(BG, "background", 4)])
        self.assertIsInstance(d, Defer)
        self.assertIn("queue_exposure_exceeds", d.reason)
        hold = qpolicy(budget=0.1, when_exposed="hold")
        now = feed(hold, RATE, 6.0)
        self.assertIsInstance(hold.choose(snap(idle(), now), [prop(BG, "background", 4)]), Defer)

    def test_a_size_within_budget_is_admitted_with_the_exposure_in_the_reason(self):
        p = qpolicy(budget=0.1)
        now = feed(p, RATE, 6.0)
        a = p.choose(snap(idle(), now), [prop(BG, "background", 2)])
        self.assertIsInstance(a, Action)
        self.assertIn("queue_ok", a.reason)

    def test_critical_is_still_dispatched_first(self):
        p = qpolicy()
        now = feed(p, RATE, 6.0)
        a = p.choose(snap(idle(), now), [prop(BG, "background", 2, seq=1), prop(CRIT, "critical", 16, now + 50 * MS, 2)])
        self.assertEqual(a.proposal.traffic_class, "critical")

    def test_budget_and_window_are_validated(self):
        with self.assertRaises(ValueError):
            InterferencePolicy(PROTECTED, miss_budget=1.5)
        with self.assertRaises(ValueError):
            InterferencePolicy(PROTECTED, miss_budget=0.1, arrival_window_ns=0)

    def test_without_a_budget_the_worst_case_rule_is_unchanged(self):
        p = policy()
        feed(p, RATE, 6.0)
        self.assertEqual(p.batch_cap(BG, "background"), (4, "largest_feasible"))
