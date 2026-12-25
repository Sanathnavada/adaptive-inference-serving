import unittest

from gpulab.errors import ControlError
from gpulab.serving.batching import BatchLimits
from gpulab.serving.controller import (MIN_SERVICE_SAMPLES, ControlLimits, ControlState, Mode, WindowTracker)
from gpulab.serving.policies import NS, OfferedRequest, Outcome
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


if __name__ == "__main__":
    unittest.main()
