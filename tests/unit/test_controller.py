import unittest

from adaptive_inference_serving.config import ControlConfig, validate_control
from adaptive_inference_serving.errors import ConfigError, ControlError
from adaptive_inference_serving.serving.batching import BatchLimits
from adaptive_inference_serving.serving.controller import (MIN_SERVICE_SAMPLES, AdaptiveController, ControlLimits, ControlState, Mode,
                                       WindowStats, WindowTracker, wilson_bounds)
from adaptive_inference_serving.serving.policies import NS, OfferedRequest, Outcome
from test_scheduling import MS, Harness

WINDOW = 5 * NS


def offer(rid, deadline_ns, cls="critical", samples=1, model="m"):
    return OfferedRequest(rid, model, cls, samples, deadline_ns)


def outcome(rid, state, terminal_ns, deadline_ns=None, dispatch_ns=None, cls="critical", samples=1):
    return Outcome(rid, "m", cls, samples, deadline_ns, state, dispatch_ns, terminal_ns)


class WindowCohortTest(unittest.TestCase):
    def setUp(self):
        self.t = WindowTracker(WINDOW)

    def judged(self, rid, state, terminal, deadline=100 * MS, dispatch=1 * MS, offered_at=0):
        self.t.offered(offer(rid, deadline), offered_at)
        self.t.dispatched((rid,), dispatch)
        self.t.terminal(outcome(rid, state, terminal, deadline, dispatch))

    def test_a_request_counts_only_after_its_deadline_passes(self):
        self.judged("a", "succeeded", 20 * MS)  # finished early, deadline 100 ms
        s = self.t.stats(50 * MS)
        self.assertEqual((s.matured, s.on_time, s.misses), (0, 0, 0))
        s = self.t.stats(100 * MS)  # the deadline itself: judged now
        self.assertEqual((s.matured, s.on_time, s.misses), (1, 1, 0))

    def test_late_finish_unfinished_and_every_failure_are_misses(self):
        self.judged("late", "succeeded", 130 * MS)
        self.t.offered(offer("open", 100 * MS), 0)  # never finishes
        self.judged("failed", "failed", 30 * MS)
        self.judged("expired", "expired", 90 * MS)
        self.t.offered(offer("rejected", 100 * MS), 0)
        self.t.terminal(outcome("rejected", "rejected", 0, 100 * MS))
        s = self.t.stats(200 * MS)
        self.assertEqual((s.matured, s.on_time, s.misses), (5, 0, 5))
        self.assertEqual(s.miss_ratio, 1.0)

    def test_finishing_exactly_at_the_deadline_is_on_time(self):
        self.judged("edge", "succeeded", 100 * MS)
        self.assertEqual(self.t.stats(100 * MS).on_time, 1)

    def test_client_cancellations_are_counted_apart_from_both_sides(self):
        self.t.offered(offer("c", 100 * MS), 0)
        self.t.terminal(outcome("c", "canceled", 40 * MS, 100 * MS))
        self.judged("ok", "succeeded", 30 * MS)
        s = self.t.stats(150 * MS)
        self.assertEqual((s.matured, s.on_time, s.misses, s.canceled), (1, 1, 0, 1))

    def test_a_request_finishing_after_it_was_judged_is_not_counted_twice_and_is_released(self):
        self.t.offered(offer("slow", 100 * MS), 0)
        self.assertEqual(self.t.stats(150 * MS).misses, 1)
        self.assertEqual(self.t.tracked, 1)  # still open: it keeps counting toward queue depth
        self.t.terminal(outcome("slow", "succeeded", 180 * MS, 100 * MS, 120 * MS))
        s = self.t.stats(200 * MS)
        self.assertEqual((s.matured, s.misses), (1, 1))
        self.assertEqual(self.t.tracked, 0)

    def test_old_judgements_leave_the_window(self):
        self.judged("a", "failed", 10 * MS, deadline=100 * MS)
        self.judged("b", "succeeded", 3 * NS, deadline=3200 * MS, offered_at=3 * NS, dispatch=3 * NS)
        s = self.t.stats(4 * NS)
        self.assertEqual((s.matured, s.misses), (2, 1))
        s = self.t.stats(5500 * MS)  # a's deadline (0.1 s) is now older than the 5 s window, b's (3.2 s) is not
        self.assertEqual((s.matured, s.misses), (1, 0))
        s = self.t.stats(8300 * MS)  # b's deadline is older than 5 s too
        self.assertEqual(s.matured, 0)
        self.assertIsNone(s.miss_ratio)

    def test_traffic_without_a_deadline_or_not_critical_is_ignored(self):
        self.t.offered(offer("bg", None, cls="background"), 0)
        self.t.offered(offer("nodeadline", None), 0)
        self.assertEqual(self.t.tracked, 0)
        self.assertEqual(self.t.stats(NS).matured, 0)


class WindowPresentTest(unittest.TestCase):
    def setUp(self):
        self.t = WindowTracker(WINDOW)

    def test_queue_depth_and_oldest_slack_cover_only_queued_work(self):
        self.t.offered(offer("a", 80 * MS), 0)
        self.t.offered(offer("b", 50 * MS), 10 * MS)
        self.t.offered(offer("c", 90 * MS), 20 * MS)
        self.t.dispatched(("a",), 30 * MS)
        self.t.terminal(outcome("c", "expired", 40 * MS, 90 * MS))
        s = self.t.stats(45 * MS)
        self.assertEqual((s.queue_depth, s.oldest_slack_ns), (1, 5 * MS))  # only b is still waiting
        self.assertEqual(self.t.stats(70 * MS).oldest_slack_ns, -20 * MS)  # overdue: negative slack

    def test_empty_window_has_no_slack_no_rate_and_no_coverage(self):
        s = self.t.stats(NS)
        self.assertEqual((s.queue_depth, s.oldest_slack_ns, s.arrival_rate_per_s, s.p95_service_ns, s.coverage),
                         (0, None, None, None, 0.0))

    def test_arrival_rate_needs_two_offers_and_uses_the_observed_span(self):
        self.t.offered(offer("a", 10 * NS), 0)
        self.assertIsNone(self.t.stats(NS).arrival_rate_per_s)
        for i in range(1, 10):
            self.t.offered(offer(f"r{i}", 10 * NS), i * 100 * MS)
        s = self.t.stats(NS)  # 10 offers over the 1 s observed so far
        self.assertAlmostEqual(s.arrival_rate_per_s, 10.0)
        self.assertAlmostEqual(s.coverage, 0.2)
        self.assertEqual(self.t.stats(20 * NS).coverage, 1.0)

    def test_service_p95_is_unknown_until_enough_successes_then_nearest_rank(self):
        for i in range(MIN_SERVICE_SAMPLES - 1):
            self.t.offered(offer(f"r{i}", NS), 0)
            self.t.terminal(outcome(f"r{i}", "succeeded", (i + 2) * MS, NS, 1 * MS))
        self.assertIsNone(self.t.stats(100 * MS).p95_service_ns)
        self.t.offered(offer("r9", NS), 0)
        self.t.terminal(outcome("r9", "succeeded", 50 * MS, NS, 1 * MS))
        self.assertEqual(self.t.stats(100 * MS).p95_service_ns, 49 * MS)  # five samples: nearest rank 5 is the largest

    def test_background_samples_count_successes_inside_the_window_only(self):
        self.t.terminal(outcome("g1", "succeeded", 1 * NS, cls="background", samples=4))
        self.t.terminal(outcome("g2", "failed", 2 * NS, cls="background", samples=8))
        self.t.terminal(outcome("g3", "succeeded", 3 * NS, cls="background", samples=2))
        self.assertEqual(self.t.stats(4 * NS).background_samples, 6)
        self.assertEqual(self.t.stats(7 * NS).background_samples, 2)  # g1 (1 s) is older than 5 s, g3 (3 s) is not

    def test_memory_bound_is_a_loud_error_and_a_bad_window_is_refused(self):
        t = WindowTracker(WINDOW, max_tracked=2)
        t.offered(offer("a", NS), 0)
        t.offered(offer("b", NS), 0)
        with self.assertRaisesRegex(ControlError, "bound"):
            t.offered(offer("c", NS), 0)
        with self.assertRaises(ControlError):
            WindowTracker(0)


class LimitsAndStateTest(unittest.TestCase):
    def test_ladder_must_be_positive_ascending_and_unique(self):
        for bad in ((), (4, 2), (2, 2), (0, 2), (-1,)):
            with self.assertRaises(ControlError, msg=str(bad)):
                ControlLimits(bad)
        with self.assertRaises(ControlError):
            ControlLimits((2, 4), max_background_credits=-1)

    def test_initial_state_defaults_to_the_top_rung_and_all_credits(self):
        limits = ControlLimits((2, 4, 8), 2)
        s = ControlState.initial(limits, None, None, 7)
        self.assertEqual((s.mode, s.background_max_batch, s.background_credits, s.last_change_ns, s.version),
                         (Mode.BALANCED, 8, 2, 7, 0))

    def test_change_validates_bumps_the_version_and_never_mutates(self):
        limits = ControlLimits((2, 4, 8), 1)
        s0 = ControlState.initial(limits, 4, None, 0)
        s1 = s0.change(limits, 500, mode=Mode.PROTECT, background_max_batch=2)
        self.assertEqual((s1.mode, s1.background_max_batch, s1.version, s1.last_change_ns), (Mode.PROTECT, 2, 1, 500))
        self.assertEqual((s0.mode, s0.background_max_batch, s0.version), (Mode.BALANCED, 4, 0))
        for kwargs in ({"background_max_batch": 3}, {"background_credits": -1}, {"background_credits": 2}):
            with self.assertRaises(ControlError, msg=str(kwargs)):
                s0.change(limits, 600, **kwargs)
        with self.assertRaises(ControlError):
            ControlState.initial(limits, 6, None, 0)


class ControlledGateTest(unittest.TestCase):
    BOTH = (("gpuA", ["resnet50", "mobilenet_v3_large"]),)

    def script(self, policy):
        """One scripted run of the strict-gate scenarios; returns the placements after each step."""
        h = Harness(policy, devices=self.BOTH)
        steps = []
        h.add("c1", model="mobilenet_v3_large", samples=1, deadline=100 * MS)
        h.add("bg1", model="resnet50", cls="background", samples=1)
        h.s.dispatch(0)
        steps.append(h.placements())  # critical runs; background is gated
        h.add("c2", model="mobilenet_v3_large", samples=1, deadline=100 * MS)
        h.finish(h.sent[0], 10 * MS)
        h.s.dispatch(10 * MS)
        steps.append(h.placements())  # critical c2 queued: background still gated, c2 dispatched
        h.finish(h.sent[1], 20 * MS)
        h.s.dispatch(20 * MS)
        steps.append(h.placements())  # no critical left: background starts
        h.add("c3", model="mobilenet_v3_large", samples=1, deadline=200 * MS)
        h.s.dispatch(21 * MS)
        steps.append(h.placements())  # a new critical request does not wait for the background batch in flight
        return steps

    def test_with_a_fixed_default_state_it_places_exactly_like_the_static_gate(self):
        self.assertEqual(self.script("controlled_gate"), self.script("static_gate"))

    def test_background_cap_comes_from_the_state_and_is_journaled_with_its_version(self):
        h = Harness("controlled_gate", devices=self.BOTH)
        policy = h.s.policy
        self.assertEqual(policy.batch_cap("resnet50", "background"), (8, "control_v0:balanced"))
        self.assertIsNone(policy.batch_cap("mobilenet_v3_large", "critical"))
        policy.apply(policy.state.change(policy.limits, 1, mode=Mode.PROTECT, background_max_batch=2))
        self.assertEqual(policy.batch_cap("resnet50", "background"), (2, "control_v1:protect"))

    def test_the_cap_shrinks_real_batches_and_a_new_state_never_touches_a_submitted_one(self):
        h = Harness("controlled_gate", devices=self.BOTH)
        h.s.limits["background"] = BatchLimits(8, 0)
        for i in range(8):
            h.add(f"b{i}", model="resnet50", cls="background", samples=1)
        h.s.dispatch(0)
        self.assertEqual(h.sent[0].total_samples, 8)  # the top rung (8) lets the whole queue go
        policy = h.s.policy
        policy.apply(policy.state.change(policy.limits, 1, background_max_batch=2))
        self.assertEqual(h.sent[0].total_samples, 8)  # in flight: unchanged
        h.finish(h.sent[0], 5 * MS)
        for i in range(8, 14):
            h.add(f"b{i}", model="resnet50", cls="background", samples=1, now=6 * MS)
        h.s.dispatch(6 * MS)
        self.assertEqual(h.sent[1].total_samples, 2)  # the next proposal honors the new cap
        self.assertEqual(h.s._cap_notes[("resnet50", "background")]["cap_reason"], "control_v1:balanced")

    def test_zero_credits_hold_all_background_work_and_restoring_them_releases_it(self):
        h = Harness("controlled_gate", devices=self.BOTH)
        policy = h.s.policy
        policy.apply(policy.state.change(policy.limits, 1, background_credits=0))
        h.add("bg", model="resnet50", cls="background", samples=1)
        self.assertEqual(h.s.dispatch(2), 0)
        self.assertEqual(h.sent, [])
        policy.apply(policy.state.change(policy.limits, 3, background_credits=1))
        self.assertEqual(h.s.dispatch(4), 1)

    def test_credits_cap_concurrent_background_batches_on_a_device(self):
        h = Harness("controlled_gate", devices=self.BOTH)
        h.add("r", model="resnet50", cls="background", samples=1)
        h.add("m", model="mobilenet_v3_large", cls="background", samples=1)
        h.s.dispatch(0)
        self.assertEqual(len(h.sent), 1)  # one credit: the second background model waits although a slot is free
        h.finish(h.sent[0], 5 * MS)
        h.s.dispatch(5 * MS)
        self.assertEqual(len(h.sent), 2)

    def test_critical_queued_for_one_device_does_not_gate_background_on_another(self):
        h = Harness("controlled_gate", devices=(("gpuA", ["resnet50"]), ("gpuB", ["mobilenet_v3_large"])))
        h.add("c", model="resnet50", samples=1, deadline=100 * MS)
        h.add("bg", model="mobilenet_v3_large", cls="background", samples=1)
        h.s.dispatch(0)
        self.assertEqual(sorted((p[0], p[1]) for p in h.placements()), [("bg", "gpuB"), ("c", "gpuA")])


class SchedulerFeedsTheTrackerTest(unittest.TestCase):
    def test_lifecycle_reaches_the_window_statistics(self):
        h = Harness("controlled_gate", devices=(("gpuA", ["mobilenet_v3_large"]),))
        policy = h.s.policy
        h.add("c1", model="mobilenet_v3_large", deadline=100 * MS)
        h.add("c2", model="mobilenet_v3_large", deadline=100 * MS)
        self.assertEqual(policy.window_stats(1 * MS).queue_depth, 2)
        h.s.dispatch(2 * MS)
        self.assertEqual(policy.window_stats(3 * MS).queue_depth, 1)
        h.finish(h.sent[0], 10 * MS)
        h.s.dispatch(10 * MS)
        h.finish(h.sent[1], 150 * MS)  # the second one finishes after its deadline
        s = policy.window_stats(200 * MS)
        self.assertEqual((s.matured, s.on_time, s.misses, s.queue_depth), (2, 1, 1, 0))

    def test_a_refused_critical_request_is_a_miss_at_its_deadline(self):
        h = Harness("controlled_gate", devices=(("gpuA", ["mobilenet_v3_large"]),))
        h.add("c", model="resnet50", deadline=50 * MS)  # no device holds resnet50: rejected
        s = h.s.policy.window_stats(60 * MS)
        self.assertEqual((s.matured, s.misses), (1, 1))

    def test_other_policies_ignore_the_lifecycle_calls(self):
        h = Harness("static_gate")
        h.add("c", model="mobilenet_v3_large", deadline=50 * MS)
        h.s.dispatch(1)
        self.assertEqual(len(h.sent), 1)


def stats(matured=0, misses=0, queue=0, slack=None, now=0):
    return WindowStats(now, WINDOW, matured, matured - misses, misses, 0, queue, slack, None, None, 0, 1.0)


LIMITS = ControlLimits((2, 4, 8), 1)
CONFIG = ControlConfig()  # the documented defaults: 500 ms ticks, 5% target, 30 judged, 2 high and 4 low ticks, 2 s cooldown
TICK = 500 * MS


class Drive:
    """Feeds an AdaptiveController one tick at a time and keeps the state it returns."""

    def __init__(self, cfg=CONFIG):
        self.state = ControlState.initial(LIMITS, None, None, 0)
        self.c = AdaptiveController(cfg, LIMITS, self.state)
        self.now = 0
        self.log = []

    def tick(self, matured=0, misses=0, queue=0, slack=None, evidence=None):
        self.now += TICK
        w = stats(matured, misses, queue, slack, self.now)
        e = w if evidence is None else evidence
        t = self.c.update(self.now, w, e, self.state)
        self.state = t.state
        self.log.append(t)
        return t

    def knobs(self):
        return (self.state.mode, self.state.background_max_batch, self.state.background_credits)


class WilsonTest(unittest.TestCase):
    def test_small_windows_need_real_evidence_before_a_violation_is_confirmed(self):
        lo, hi = wilson_bounds(2, 30, 1.645)
        self.assertLess(lo, 0.05)  # 2 of 30 is 6.7% raw but is consistent with a rate under 5%
        self.assertGreater(hi, 0.05)
        self.assertGreater(wilson_bounds(5, 30, 1.645)[0], 0.05)  # 5 of 30 is not
        self.assertEqual(wilson_bounds(0, 0, 1.645), (0.0, 1.0))
        lo0, hi0 = wilson_bounds(0, 30, 1.645)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.05)  # zero misses in 30 cannot prove the rate is under 5%


class ControllerDecisionTest(unittest.TestCase):
    def test_a_quiet_start_holds_and_says_why(self):
        d = Drive()
        for _ in range(6):
            t = d.tick(matured=3, misses=0)
        self.assertEqual((t.decision, d.knobs()), ("hold", (Mode.BALANCED, 8, 1)))
        self.assertTrue(t.reason.startswith("insufficient_evidence"))

    def test_too_few_judged_requests_never_trigger_on_the_miss_ratio(self):
        d = Drive()
        for _ in range(8):
            d.tick(matured=10, misses=10)  # every one missed, but only 10 judged
        self.assertEqual(d.knobs(), (Mode.BALANCED, 8, 1))

    def test_two_consecutive_high_ticks_protect_by_one_rung(self):
        d = Drive()
        t = d.tick(matured=40, misses=8)
        self.assertEqual(d.knobs()[1], 8)  # one high tick is not enough
        t = d.tick(matured=40, misses=8)
        self.assertEqual((t.decision, d.knobs()), ("protect", (Mode.PROTECT, 4, 1)))
        self.assertIn("miss_ratio_lower_bound", t.reason)

    def test_misses_the_stream_has_anyway_are_not_blamed_on_the_background(self):
        # 10% raw (4 of 40): high when nothing is expected, ordinary when the stream alone misses about 5%
        flat = Drive()
        floor = Drive(ControlConfig(floor_miss_ratio=0.05))
        for _ in range(3):
            flat.tick(matured=40, misses=7)
            floor.tick(matured=40, misses=7)
        self.assertEqual(flat.state.mode, Mode.PROTECT)
        self.assertEqual(floor.state.mode, Mode.BALANCED)
        d = Drive(ControlConfig(floor_miss_ratio=0.05))
        for _ in range(2):
            t = d.tick(matured=40, misses=14)  # 35%: far above floor plus target
        self.assertEqual(t.decision, "protect")
        self.assertIn(">0.100", t.reason)

    def test_a_single_high_tick_between_calm_ones_changes_nothing(self):
        d = Drive()
        for pattern in (8, 0, 8, 0, 8, 0):
            d.tick(matured=40, misses=pattern)
        self.assertEqual(d.knobs(), (Mode.BALANCED, 8, 1))

    def test_a_deep_queue_protects_at_once_even_with_no_judged_requests(self):
        d = Drive()
        t = d.tick(matured=0, queue=4)
        self.assertEqual((t.decision, t.reason, d.knobs()), ("protect", "severe_queue_depth", (Mode.PROTECT, 4, 1)))

    def test_two_queued_with_the_oldest_nearly_due_protects_at_once(self):
        d = Drive()
        t = d.tick(queue=2, slack=2 * MS)
        self.assertEqual((t.reason, d.knobs()[0]), ("severe_slack", Mode.PROTECT))
        d2 = Drive()
        d2.tick(queue=1, slack=-10 * MS)  # one overdue request alone is not severe: it has already missed
        self.assertEqual(d2.knobs()[0], Mode.BALANCED)

    def test_a_queue_that_grows_two_ticks_running_counts_as_high_risk(self):
        d = Drive()
        for depth in (1, 2, 3):
            d.tick(queue=depth)
        self.assertEqual(d.state.mode, Mode.BALANCED)  # the first high tick
        d.tick(queue=3)
        d.tick(queue=2)  # not growing: streak broken
        self.assertEqual(d.state.mode, Mode.BALANCED)
        for depth in (1, 2, 3):
            t = d.tick(queue=depth)
        self.assertEqual(d.state.mode, Mode.BALANCED)
        t = d.tick(queue=4)  # severe depth reached on top of growth
        self.assertEqual(t.decision, "protect")

    def test_protection_walks_down_the_cap_ladder_then_takes_the_credit_and_stops_at_the_floor(self):
        d = Drive()
        seen = []
        for _ in range(8):
            t = d.tick(queue=4)  # severe every tick
            seen.append((t.decision, d.knobs()[1:]))
        self.assertEqual(seen, [("protect", (4, 1)), ("protect", (2, 1)), ("protect", (2, 0)),
                                ("at_floor", (2, 0)), ("at_floor", (2, 0)), ("at_floor", (2, 0)),
                                ("at_floor", (2, 0)), ("at_floor", (2, 0))])
        self.assertIn("no further protection", d.log[-1].reason)

    def test_restore_needs_low_ticks_and_the_cooldown_then_climbs_credits_first(self):
        d = Drive()
        for _ in range(3):
            d.tick(queue=4)  # down to cap 2 and no credit
        self.assertEqual(d.knobs(), (Mode.PROTECT, 2, 0))
        reasons, steps = [], []
        for _ in range(40):
            t = d.tick(matured=40, misses=0)
            reasons.append(t.reason.split(":")[0])
            if t.changed:
                steps.append((d.now // MS, d.knobs()))
            if d.state.mode is Mode.BALANCED:
                break
        self.assertEqual([k for _, k in steps], [(Mode.RECOVER, 2, 1), (Mode.RECOVER, 4, 1), (Mode.BALANCED, 8, 1)])
        self.assertIn("waiting_for_low_risk", reasons)
        gaps = [b[0] - a[0] for a, b in zip(steps, steps[1:])]
        self.assertTrue(all(g >= 2000 for g in gaps), gaps)  # at least the cooldown between restore steps
        self.assertEqual(d.log[-1].decision, "restored")

    def test_cooldown_holds_a_restore_that_is_otherwise_due(self):
        cfg = ControlConfig(exit_low_ticks=1, cooldown_ms=3000.0)
        d = Drive(cfg)
        d.tick(queue=4)
        reasons = [d.tick(matured=40, misses=0).reason for _ in range(5)]  # ticks at 1.0 to 3.0 s, change was at 0.5 s
        self.assertEqual(reasons, ["cooling_down"] * 5)
        self.assertEqual(d.knobs()[0], Mode.PROTECT)
        d.tick(matured=40, misses=0)  # 3.5 s: three seconds have passed
        self.assertEqual(d.knobs()[0], Mode.BALANCED)

    def test_a_failed_restore_returns_to_protect_and_doubles_the_wait_for_the_next(self):
        d = Drive(ControlConfig(exit_low_ticks=2, cooldown_ms=0.0))
        for _ in range(2):
            d.tick(queue=4)  # cap 2
        while d.knobs()[0] is not Mode.RECOVER:
            d.tick(matured=40, misses=0)
        self.assertEqual(d.knobs(), (Mode.RECOVER, 4, 1))
        d.tick(matured=40, misses=10)
        t = d.tick(matured=40, misses=10)  # high while recovering
        self.assertEqual((t.decision, t.regressions, d.knobs()), ("protect", 1, (Mode.PROTECT, 2, 1)))
        lows = 0
        while d.state.mode is not Mode.RECOVER:
            d.tick(matured=40, misses=0)
            lows += 1
        self.assertEqual(lows, 4)  # exit_low_ticks 2, doubled once

    def test_no_chatter_when_the_miss_ratio_sits_on_the_threshold(self):
        d = Drive()
        changes = 0
        for i in range(60):  # 2 misses of 30 raw 6.7%: above the raw target, inside its uncertainty
            t = d.tick(matured=30, misses=2 if i % 2 else 1)
            changes += t.changed
        self.assertEqual((changes, d.knobs()), (0, (Mode.BALANCED, 8, 1)))

    def test_sustained_overload_ends_at_the_floor_and_says_so_every_tick(self):
        d = Drive()
        for _ in range(30):
            d.tick(matured=60, misses=30, queue=5)
        self.assertEqual(d.knobs(), (Mode.PROTECT, 2, 0))
        self.assertEqual({t.decision for t in d.log[3:]}, {"at_floor"})

    def test_decisions_are_repeatable(self):
        def run():
            d = Drive()
            for i in range(40):
                d.tick(matured=40, misses=8 if i < 12 else 0, queue=4 if i == 3 else 0)
            return [(t.decision, t.reason, t.state) for t in d.log]
        self.assertEqual(run(), run())

    def test_the_event_record_names_the_decision_the_window_and_the_change(self):
        d = Drive()
        t = d.tick(matured=0, queue=5)
        ev = t.as_event()
        self.assertEqual((ev["decision"], ev["changed"], ev["state"]["background_max_batch"],
                          ev["previous"]["background_max_batch"], ev["window"]["queue_depth"]), ("protect", True, 4, 8, 5))
        self.assertNotIn("previous", d.tick(matured=0).as_event())  # a tick that changes nothing carries no diff


class ControlConfigTest(unittest.TestCase):
    def test_bad_settings_are_refused_with_the_key_named(self):
        for kwargs, why in (({"cap_ladder": (4, 2)}, "cap_ladder"), ({"cap": 3}, "cap 3"), ({"credits": -1}, "credits"),
                            ({"tick_ms": 0.0}, "tick_ms"), ({"target_miss_ratio": 1.5}, "target_miss_ratio"),
                            ({"tick_ms": 9000.0}, "tick_ms must not exceed"), ({"min_matured": 0}, "min_matured"),
                            ({"floor_miss_ratio": 0.96}, "floor_miss_ratio")):
            with self.assertRaisesRegex(ConfigError, why, msg=str(kwargs)):
                validate_control(ControlConfig(**kwargs))
        validate_control(ControlConfig())


class EvidenceSinceChangeTest(unittest.TestCase):
    def test_only_requests_judged_after_the_change_count_as_evidence(self):
        t = WindowTracker(WINDOW)
        for i in range(4):  # four misses with deadlines at 100..400 ms
            t.offered(offer(f"m{i}", (i + 1) * 100 * MS), 0)
        for i in range(4):  # four on time with deadlines at 600..900 ms
            t.offered(offer(f"o{i}", (i + 6) * 100 * MS), 0)
            t.terminal(outcome(f"o{i}", "succeeded", 10 * MS, (i + 6) * 100 * MS, 5 * MS))
        s = t.stats(NS)
        self.assertEqual((s.matured, s.misses), (8, 4))
        s = t.stats(NS, since_ns=450 * MS)
        self.assertEqual((s.matured, s.misses), (4, 0))  # the misses were before the change
        self.assertEqual(t.stats(NS).misses, 4)  # asking with a cut does not change the window itself


class AdaptiveGateEndToEndTest(unittest.TestCase):
    """Synthetic pressure through the real scheduler: lateness raises risk, the gate tightens, calm brings it back."""

    CFG = ControlConfig(tick_ms=100.0, window_s=2.0, min_matured=10, cooldown_ms=300.0, exit_low_ticks=2,
                        enter_high_ticks=2)

    class Sink:
        def __init__(self):
            self.events = []

        def append(self, kind, t_ns, request_ids=(), **fields):
            self.events.append((kind, t_ns, fields.get("data")))

    def drive(self, late_until_s, total_s):
        """A critical request every 50 ms against one resident instance. Until `late_until_s` a batch takes 80 ms (the
        instance cannot keep up and a backlog builds), afterwards 10 ms."""
        h = Harness("adaptive", devices=(("gpuA", ["mobilenet_v3_large", "resnet50"]),), control=self.CFG)
        h.ledger.sink = sink = self.Sink()
        pending, n = [], 0
        for step in range(int(total_s * 100)):  # 10 ms steps
            now = step * 10 * MS
            for item in [p for p in pending if p[0] <= now]:
                h.finish(item[1], item[0])
                pending.remove(item)
            if step % 5 == 0:
                h.add(f"c{n}", model="mobilenet_v3_large", samples=1, deadline=now + 50 * MS, now=now)
                n += 1
            h.s.on_tick(now)
            before = len(h.sent)
            h.s.dispatch(now)
            service = 80 * MS if now < late_until_s * 1_000_000_000 else 10 * MS
            pending += [(now + service, b) for b in h.sent[before:]]
        return h, sink

    def test_pressure_tightens_the_gate_and_calm_restores_it_with_every_step_journaled(self):
        h, sink = self.drive(late_until_s=4.0, total_s=14.0)
        controls = [(t, d) for k, t, d in sink.events if k == "control"]
        self.assertGreater(len(controls), 100)  # a record every tick
        decisions = [d["decision"] for _, d in controls if d["changed"]]
        self.assertIn("protect", decisions)
        self.assertIn("restore", decisions)
        self.assertEqual(decisions[-1], "restored")  # and ends back at the baseline
        self.assertEqual(h.s.policy.state.mode, Mode.BALANCED)
        protects = [d for _, d in controls if d["decision"] == "protect"]
        self.assertEqual(protects[0]["previous"]["background_max_batch"], 8)
        self.assertLess(min(d["state"]["background_max_batch"] for _, d in controls), 8)
        versions = [d["state"]["version"] for _, d in controls]
        self.assertEqual(versions, sorted(versions))  # the state only moves forward

    def test_without_pressure_it_never_changes_anything(self):
        h, sink = self.drive(late_until_s=0.0, total_s=8.0)
        self.assertFalse([d for k, _, d in sink.events if k == "control" and d["changed"]])
        self.assertEqual(h.s.policy.state.version, 0)

    def test_a_new_state_applies_to_later_proposals_only(self):
        h, _ = self.drive(late_until_s=4.0, total_s=3.0)
        policy = h.s.policy
        self.assertLess(policy.state.background_max_batch, 8)
        h.s.limits["background"] = BatchLimits(8, 0)
        for i in range(6):
            h.add(f"b{i}", model="resnet50", cls="background", samples=1, now=10_000 * MS)
        before = len(h.sent)
        cap = policy.state.background_max_batch
        policy.apply(policy.state.change(policy.limits, 1, background_credits=1))
        h.s.dispatch(10_000 * MS)
        sent = [b for b in h.sent[before:] if b.model.model_id == "resnet50"]
        self.assertTrue(all(b.total_samples <= cap for b in sent))


if __name__ == "__main__":
    unittest.main()


class ScheduledGateTest(unittest.TestCase):
    """The cap follows the measured critical arrival rate through the table; it drops at once and rises only after calm ticks."""

    CFG = ControlConfig(tick_ms=100.0, window_s=1.0, exit_low_ticks=3, rate_bounds_per_s=(22.0,), rate_caps=(8, 2))

    class Sink:
        def __init__(self):
            self.events = []

        def append(self, kind, t_ns, request_ids=(), **fields):
            self.events.append((kind, t_ns, fields.get("data")))

    def run_rates(self, phases):
        """phases: (seconds, requests per second); one request offered at each arrival, ticks every 100 ms."""
        h = Harness("scheduled_gate", devices=(("gpuA", ["mobilenet_v3_large", "resnet50"]),), control=self.CFG)
        h.ledger.sink = sink = self.Sink()
        caps, now, n = [], 0, 0
        for seconds, rate in phases:
            end = now + round(seconds * NS)
            gap = round(NS / rate)
            next_arrival = now
            while now < end:
                while next_arrival <= now:
                    h.add(f"c{n}", model="mobilenet_v3_large", samples=1, deadline=next_arrival + 500 * MS, now=next_arrival)
                    n += 1
                    next_arrival += gap
                h.s.on_tick(now)
                caps.append((now, h.s.policy.state.background_max_batch))
                now += 100 * MS
        return h, sink, caps

    def test_cap_for_rate_table(self):
        from adaptive_inference_serving.serving.controller import cap_for_rate
        self.assertEqual([cap_for_rate((22.0,), (8, 2), r) for r in (0.0, 21.9, 22.0, 90.0)], [8, 8, 2, 2])
        self.assertEqual([cap_for_rate((10.0, 30.0), (8, 4, 2), r) for r in (5.0, 10.0, 29.0, 30.0)], [8, 4, 4, 2])

    def test_the_cap_follows_the_load_and_every_change_is_journaled(self):
        h, sink, caps = self.run_rates([(3.0, 15.0), (3.0, 30.0), (4.0, 15.0)])
        by_time = dict(caps)
        self.assertEqual(by_time[2_500 * MS], 8)  # quiet: the large cap
        self.assertEqual(by_time[5_900 * MS], 2)  # busy: the small cap, reached within the window length of the change
        self.assertEqual(caps[-1][1], 8)  # quiet again: restored
        changes = [d for k, _, d in sink.events if k == "control"]
        self.assertTrue(changes and all(d["decision"] == "scheduled" and d["changed"] for d in changes))
        self.assertEqual([(d["cap_from"], d["cap_to"]) for d in changes][-2:], [(8, 2), (2, 8)])

    def test_the_drop_is_immediate_but_the_rise_waits_for_calm_ticks(self):
        h, sink, caps = self.run_rates([(2.0, 30.0), (2.0, 15.0)])
        times = [t for k, t, d in sink.events if k == "control"]
        self.assertGreaterEqual(len(times), 1)
        rise = next(t for t, cap in caps if t > 2_000 * MS and cap == 8)
        self.assertGreaterEqual(rise - 2_000 * MS, 300 * MS)  # at least exit_low_ticks ticks after the load fell

    def test_an_unknown_rate_changes_nothing(self):
        h = Harness("scheduled_gate", devices=(("gpuA", ["resnet50"]),), control=self.CFG)
        self.assertEqual(h.s.policy.on_tick(5 * NS), [])
        self.assertEqual(h.s.policy.state.background_max_batch, 2)  # starts at the busiest rate's cap

    def test_config_is_validated(self):
        for kwargs, why in (({"rate_bounds_per_s": (22.0,), "rate_caps": (8,)}, "one more entry"),
                            ({"rate_bounds_per_s": (30.0, 20.0), "rate_caps": (8, 4, 2)}, "ascending"),
                            ({"rate_bounds_per_s": (22.0,), "rate_caps": (8, 3)}, "rungs")):
            with self.assertRaisesRegex(ConfigError, why, msg=str(kwargs)):
                validate_control(ControlConfig(**kwargs))
        from adaptive_inference_serving.serving.policies import PolicyConfig, make_policy
        with self.assertRaisesRegex(ValueError, "rate_caps"):
            make_policy(PolicyConfig("scheduled_gate"))
