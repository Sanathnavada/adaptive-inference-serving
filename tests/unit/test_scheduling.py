import dataclasses
import unittest
from pathlib import Path

from adaptive_inference_serving.config import BatchClassConfig, BatchingConfig, ControlConfig, StagingConfig, load_run_config
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.batching import BatchLimits, Wait, plan_batch
from adaptive_inference_serving.serving.ledger import Ledger
from adaptive_inference_serving.serving.policies import PolicyConfig, SoloCosts, make_policy
from adaptive_inference_serving.serving.queueing import Queued, QueueSet
from adaptive_inference_serving.serving.scheduler import Scheduler
from adaptive_inference_serving.types import Completion, InputSpec, Request, Result, SlotKey, TrafficClass

ROOT = Path(__file__).resolve().parents[2]
REG = ModelRegistry.load(ROOT / "configs/models.toml")
MS = 1_000_000


def req(rid, model="resnet50", samples=1, cls="critical", deadline=None, now=0):
    spec = REG.get_spec(model)
    return Request("t", rid, spec.key, TrafficClass(cls),
                   InputSpec("fixture", (samples, *spec.supported_shapes[0]), spec.input_dtype, "f", 1), samples, now,
                   now, deadline)


def queued(rid, seq, **kw):
    now = kw.pop("admitted", 0)
    return Queued(req(rid, **kw), seq, now)


class QueueTest(unittest.TestCase):
    def test_critical_is_edf_background_is_fifo_and_bounded(self):
        q = QueueSet(max_per_key=3)
        for rid, seq, dl in (("a", 1, 500), ("b", 2, 100), ("c", 3, 300)):
            self.assertTrue(q.enqueue(queued(rid, seq, deadline=dl)))
        self.assertFalse(q.enqueue(queued("d", 4, deadline=1)))  # per-key bound
        self.assertEqual([i.request.request_id for i in q.ordered(("resnet50", "critical"))], ["b", "c", "a"])
        for rid, seq in (("x", 5), ("y", 6)):
            q.enqueue(queued(rid, seq, cls="background"))
        self.assertEqual([i.request.request_id for i in q.ordered(("resnet50", "background"))], ["x", "y"])
        q.remove(["c"])
        self.assertEqual(q.depth(("resnet50", "critical")), 2)

    def test_expiry_reasons(self):
        q = QueueSet(10)
        q.enqueue(queued("late", 1, deadline=100, admitted=0))
        q.enqueue(queued("old", 2, cls="background", admitted=0))
        self.assertEqual(q.expired(50, True, 1000), [])
        self.assertEqual(q.expired(150, True, 1000), [("late", "deadline_expired")])
        self.assertEqual(q.expired(150, False, 100), [("late", "queue_timeout"), ("old", "queue_timeout")])


class BatchingTest(unittest.TestCase):
    spec = REG.get_spec("resnet50")  # allowed batches 1 2 4 8

    def items(self, n, **kw):
        return [queued(f"r{i}", i, **kw) for i in range(n)]

    def test_zero_wait_dispatches_now_but_still_merges_what_is_queued(self):
        p = plan_batch(self.spec, self.items(3), BatchLimits(8, 0), now=10)
        self.assertEqual((p.flush_reason, p.total_samples), ("immediate", 2))  # 3 singles: only 1, 2, 4, 8 are supported

    def test_cap_equal_to_head_is_explicit_no_batching(self):
        p = plan_batch(self.spec, self.items(3), BatchLimits(1, 5 * MS), now=10)
        self.assertEqual((p.flush_reason, p.total_samples), ("no_batch", 1))

    def test_full_batch_flushes_and_respects_supported_sizes(self):
        p = plan_batch(self.spec, self.items(8), BatchLimits(4, 5 * MS), now=0)
        self.assertEqual((p.total_samples, p.flush_reason), (4, "full"))
        # 3 pending single-sample requests: a batch of 3 is not supported, so a prefix of 2 is used once flushed
        p = plan_batch(self.spec, self.items(3), BatchLimits(8, 5 * MS), now=6 * MS)
        self.assertEqual((p.total_samples, p.flush_reason), (2, "max_wait"))

    def test_waits_then_reports_wake_time_instead_of_spinning(self):
        w = plan_batch(self.spec, self.items(1, admitted=100), BatchLimits(8, 5 * MS), now=200)
        self.assertIsInstance(w, Wait)
        self.assertEqual(w.wake_ns, 100 + 5 * MS)

    def test_deadline_pressure_flushes_early(self):
        its = self.items(1, deadline=10 * MS, admitted=0)
        w = plan_batch(self.spec, its, BatchLimits(8, 50 * MS), 0, service_est_ns=1 * MS)
        self.assertEqual(w, Wait(9 * MS))  # wakes when the deadline minus service time arrives, not at the 50 ms wait
        p = plan_batch(self.spec, its, BatchLimits(8, 50 * MS), now=9 * MS, service_est_ns=1 * MS)
        self.assertEqual(p.flush_reason, "deadline")

    def test_cap_never_drops_below_head_request(self):
        its = [queued("big", 0, samples=8)]
        p = plan_batch(self.spec, its, BatchLimits(2, 5 * MS), now=0)
        self.assertEqual((p.total_samples, p.flush_reason), (8, "no_batch"))

    def test_empty_queue(self):
        self.assertIsNone(plan_batch(self.spec, [], BatchLimits(8, 0), 0))


class Harness:
    """Scheduler with recording transport and two fake devices; time is passed in by hand."""

    def __init__(self, policy="uncontrolled", devices=((("gpuA"), ["resnet50", "mobilenet_v3_large"]),
                                                       (("gpuB"), ["resnet50", "mobilenet_v3_large"])),
                 slots=2, pace=None, contexts=False, control=None, staging=False, **cfg_over):
        cfg = load_run_config(ROOT / "configs/fake.toml")
        cfg = dataclasses.replace(cfg, batching=BatchingConfig(BatchClassConfig(1, 0.0), BatchClassConfig(1, 0.0)),
                                  worker_slots=slots, **cfg_over)
        if staging:
            cfg = dataclasses.replace(cfg, staging=StagingConfig(enabled=True))
        self.sent, self.accept, self.terminal, self.holds, self.hold_accept = [], True, [], [], True
        costs = SoloCosts({"resnet50": (4 * MS, 2 * MS), "mobilenet_v3_large": (2 * MS, 1 * MS)})
        pol = make_policy(PolicyConfig(policy, pace_rate_samples_per_s=pace, pace_burst_samples=8,
                                       control=control or ControlConfig()), costs)
        self.ledger = Ledger()
        self.s = Scheduler(cfg, REG, self.ledger, pol, self._send, lambda e, r: self.terminal.append(e.request.request_id),
                           costs, self._send_hold)
        for uuid, models in devices:
            if contexts:  # one worker process per model, each a single slot bound to its model
                self.s.add_device(uuid, 1, models, len(models), list(models))
            else:
                self.s.add_device(uuid, 1, models, slots)

    def _send(self, batch):
        if self.accept:
            self.sent.append(batch)
        return self.accept

    def _send_hold(self, device_uuid, hold):
        if self.hold_accept:
            self.holds.append((device_uuid, hold))
        return self.hold_accept

    def add(self, rid, now=0, **kw):
        r = req(rid, now=now, **kw)
        self.s.submit(r, now)
        return r

    def finish(self, batch, now, status="succeeded"):
        res = tuple(Result(r.request_id, status) for r in batch.requests)
        self.s.on_completion(Completion(batch.batch_id, batch.slot, res, 0, 0, 0, now, now), now)

    def placements(self):
        return [(b.requests[0].request_id, b.slot.device_uuid, b.slot.slot_id) for b in self.sent]


class SchedulerTest(unittest.TestCase):
    def test_fifo_serial_one_in_flight_per_device(self):
        h = Harness("fifo_serial")
        for i in range(5):
            h.add(f"r{i}", samples=2)
        h.s.dispatch(0)
        self.assertEqual(h.placements(), [("r0", "gpuA", 0), ("r1", "gpuB", 0)])  # third waits: no credit
        self.assertEqual(h.s.occupancy(), {"gpuA": 1, "gpuB": 1})
        h.finish(h.sent[0], 10)
        h.s.dispatch(10)
        self.assertEqual(h.placements()[-1][0], "r2")

    def test_round_robin_alternates_devices(self):
        h = Harness("round_robin")
        for i in range(4):
            h.add(f"r{i}", samples=2)
            h.s.dispatch(i)
            h.finish(h.sent[-1], i)
        self.assertEqual([d for _, d, _ in h.placements()], ["gpuA", "gpuB", "gpuA", "gpuB"])

    def test_least_work_avoids_the_busy_device(self):
        h = Harness("least_work")
        h.add("long", samples=8)
        h.s.dispatch(0)
        h.add("short", model="mobilenet_v3_large", samples=1)
        h.s.dispatch(1 * MS)
        self.assertEqual(h.placements()[0][1:], ("gpuA", 0))
        self.assertEqual(h.placements()[1][1], "gpuB")  # gpuA still has residual work

    def test_uncontrolled_uses_all_slots_and_runs_critical_first(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),))
        h.add("bg", model="mobilenet_v3_large", cls="background", samples=2)
        h.add("c1", model="resnet50", samples=2, deadline=100 * MS)
        h.add("bg2", model="mobilenet_v3_large", cls="background", samples=2)
        h.s.dispatch(0)
        self.assertEqual([p[0] for p in h.placements()], ["c1", "bg"])  # critical first, both slots used, bg2 waits
        self.assertEqual(h.s.occupancy(), {"gpuA": 2})

    def test_one_model_instance_never_runs_in_two_slots(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),))
        for i in range(3):
            h.add(f"r{i}", model="resnet50", samples=2, cls="background")
        h.add("m", model="mobilenet_v3_large", samples=2, cls="background")
        h.s.dispatch(0)
        # one resnet batch plus the mobilenet batch; the second resnet waits although a slot is free
        self.assertEqual(sorted(b.model.model_id for b in h.sent), ["mobilenet_v3_large", "resnet50"])
        self.assertEqual(h.s.occupancy(), {"gpuA": 2})

    def test_static_gate_blocks_background_only_while_critical_is_queued_or_running(self):
        h = Harness("static_gate", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),))
        h.add("bg", model="resnet50", cls="background", samples=2)
        h.add("c", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        self.assertEqual([p[0] for p in h.placements()], ["c"])  # background gated while critical queued/in flight
        h.finish(h.sent[0], 5 * MS)
        h.s.dispatch(5 * MS)
        self.assertEqual([p[0] for p in h.placements()], ["c", "bg"])  # released once critical is gone

    def test_static_gate_never_interrupts_an_inflight_background_batch(self):
        h = Harness("static_gate", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),))
        h.add("bg", model="resnet50", cls="background", samples=2)
        h.s.dispatch(0)
        h.add("c", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(1)
        self.assertEqual([p[0] for p in h.placements()], ["bg", "c"])  # critical co-runs; bg keeps its slot
        self.assertEqual(h.s.inflight_batches(), 2)

    def test_paced_limits_background_rate_and_reports_wake(self):
        h = Harness("paced", devices=(("gpuA", ["resnet50"]),), pace=100.0)  # 100 samples/s, burst 8
        for i in range(3):
            h.add(f"bg{i}", cls="background", samples=8)
        h.s.dispatch(0)
        self.assertEqual(len(h.sent), 1)  # burst covers the first batch of 8
        h.finish(h.sent[0], 1 * MS)  # the single resnet instance is free again, but the bucket is empty
        h.s.dispatch(1 * MS)
        self.assertEqual(len(h.sent), 1)
        self.assertEqual(h.s.next_wake_ns(), 80 * MS + 1)  # 7.9 missing samples at 100/s after 1 ms of refill
        h.s.dispatch(80 * MS + 1)
        self.assertEqual(len(h.sent), 2)

    def test_completion_releases_credit_exactly_once_and_duplicates_are_ignored(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50"]),))
        h.add("a", samples=2)
        h.s.dispatch(0)
        b = h.sent[0]
        h.finish(b, 5)
        h.finish(b, 6)  # duplicate
        stale = Completion("b-1", SlotKey("gpuA", 99, 0), (Result("a", "succeeded"),), 0, 0, 0, 7, 7)
        h.s.on_completion(stale, 7)
        self.assertEqual((h.s.occupancy(), h.s.stats.ignored_completions), ({"gpuA": 0}, 2))
        self.assertEqual(h.ledger.counts()["succeeded"], 1)

    def test_occupancy_never_exceeds_slots_under_load(self):
        h = Harness("uncontrolled", slots=2)
        for i in range(20):
            h.add(f"r{i}", model="resnet50" if i % 2 else "mobilenet_v3_large", samples=2)
        h.s.dispatch(0)
        self.assertTrue(all(v <= 2 for v in h.s.occupancy().values()))
        self.assertEqual(sum(h.s.occupancy().values()), 4)

    def test_full_mailbox_leaves_requests_queued_and_retries(self):
        h = Harness("uncontrolled")
        h.accept = False
        h.add("a", samples=2)
        self.assertEqual(h.s.dispatch(0), 0)
        self.assertEqual((h.ledger.get("a").state.value, h.s.stats.ipc_full), ("queued", 1))
        self.assertEqual(h.s.next_wake_ns(), 1 * MS)
        h.accept = True
        self.assertEqual(h.s.dispatch(1 * MS), 1)

    def test_worker_failure_fails_owned_work_and_stops_routing(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50"]),))
        h.add("a", samples=2)
        h.s.dispatch(0)
        h.s.on_worker_failure("gpuA", 5, "heartbeat_timeout")
        self.assertEqual((h.ledger.get("a").state.value, h.ledger.get("a").error_code), ("failed", "worker_failed"))
        self.assertEqual(h.add("b", samples=2) and h.ledger.get("b").state.value, "rejected")  # no ready placement
        self.assertEqual(h.ledger.get("b").error_code, "no_ready_placement")
        h.s.on_worker_failure("gpuA", 6, "again")  # idempotent
        self.assertEqual(h.s.stats.worker_failures, 1)

    def test_bound_slots_only_run_their_model_and_run_in_parallel(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), contexts=True)
        h.add("bg", samples=1, model="resnet50", cls="background")
        h.add("crit", samples=1, model="mobilenet_v3_large")
        self.assertEqual(h.s.dispatch(0), 2)
        by_model = {b.model.model_id: b.slot.slot_id for b in h.sent}
        self.assertEqual(by_model, {"resnet50": 0, "mobilenet_v3_large": 1})  # slot i is bound to model i

    def test_bound_slot_waits_for_its_own_worker_not_a_free_neighbor(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), contexts=True)
        h.add("a", samples=1, model="resnet50", cls="background")
        h.add("b", samples=1, model="resnet50", cls="background")
        self.assertEqual(h.s.dispatch(0), 1)  # the mobilenet slot is free but may not run resnet50
        h.finish(h.sent[0], 1 * MS)
        self.assertEqual(h.s.dispatch(1 * MS), 1)
        self.assertEqual([b.slot.slot_id for b in h.sent], [0, 0])

    def test_static_gate_gates_across_worker_processes_of_one_device(self):
        h = Harness("static_gate", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), contexts=True)
        h.add("crit", samples=1, model="mobilenet_v3_large")
        h.add("bg", samples=1, model="resnet50", cls="background")
        self.assertEqual(h.s.dispatch(0), 1)
        self.assertEqual(h.sent[0].model.model_id, "mobilenet_v3_large")  # background held while critical runs
        h.finish(h.sent[0], 2 * MS)
        self.assertEqual(h.s.dispatch(2 * MS), 1)
        self.assertEqual(h.sent[1].model.model_id, "resnet50")

    def test_one_worker_failure_in_contexts_mode_keeps_the_other_models_serving(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), contexts=True)
        h.add("bg", samples=1, model="resnet50", cls="background")
        h.s.dispatch(0)
        h.s.on_worker_failure("gpuA", 5, "worker_unhealthy", (0,))  # the resnet50 process died
        self.assertEqual((h.ledger.get("bg").state.value, h.ledger.get("bg").error_code), ("failed", "worker_failed"))
        h.add("again", samples=1, model="resnet50", cls="background")
        self.assertEqual(h.ledger.get("again").error_code, "no_ready_placement")
        h.add("ok", samples=1, model="mobilenet_v3_large")
        self.assertEqual(h.ledger.get("ok").state.value, "queued")
        self.assertEqual(h.s.dispatch(6 * MS), 1)
        self.assertTrue(h.s.devices["gpuA"].healthy)
        h.s.on_worker_failure("gpuA", 7, "worker_unhealthy", (0,))  # repeat of the same failure is ignored
        self.assertEqual(h.s.stats.worker_failures, 1)
        h.s.on_worker_failure("gpuA", 8, "worker_unhealthy", (1,))
        self.assertFalse(h.s.devices["gpuA"].healthy)

    def test_a_recovered_worker_serves_again_under_a_new_generation_and_the_old_one_is_ignored(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50"]),))
        h.add("a", samples=2)
        h.s.dispatch(0)
        dead_batch = h.sent[0]
        h.s.on_worker_failure("gpuA", 5, "worker_unhealthy")
        h.s.on_worker_recovered("gpuA", (0, 1), 2, 10)
        self.assertTrue(h.s.devices["gpuA"].healthy)
        h.add("b", samples=2, now=11)
        self.assertEqual(h.s.dispatch(11), 1)
        self.assertEqual(h.sent[1].slot.generation, 2)  # new work carries the new generation
        h.finish(dead_batch, 12)  # a late message from the dead process
        self.assertEqual((h.s.stats.ignored_completions, h.ledger.get("b").state.value), (1, "dispatched"))
        h.finish(h.sent[1], 13)
        self.assertEqual(h.ledger.get("b").state.value, "succeeded")

    def test_in_contexts_mode_only_the_restarted_slot_changes_generation(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), contexts=True)
        h.s.on_worker_failure("gpuA", 5, "worker_unhealthy", (0,))
        h.s.on_worker_recovered("gpuA", (0,), 2, 8)
        h.add("bg", samples=1, model="resnet50", cls="background")
        h.add("crit", samples=1, model="mobilenet_v3_large")
        self.assertEqual(h.s.dispatch(9), 2)
        gens = {b.model.model_id: b.slot.generation for b in h.sent}
        self.assertEqual(gens, {"resnet50": 2, "mobilenet_v3_large": 1})  # the neighbour process is untouched

    def test_recovery_is_refused_for_a_healthy_slot_or_a_generation_that_does_not_advance(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50"]),))
        with self.assertRaisesRegex(ValueError, "not a failed, idle slot"):
            h.s.on_worker_recovered("gpuA", (0,), 2, 1)
        h.s.on_worker_failure("gpuA", 5, "worker_unhealthy")
        with self.assertRaisesRegex(ValueError, "does not advance"):
            h.s.on_worker_recovered("gpuA", (0, 1), 1, 6)
        with self.assertRaisesRegex(ValueError, "unknown device"):
            h.s.on_worker_recovered("nope", (0,), 2, 6)

    def test_slot_models_must_match_slot_count(self):
        h = Harness("uncontrolled")
        with self.assertRaises(ValueError):
            h.s.add_device("gpuC", 1, ["resnet50"], 2, ["resnet50"])

    def test_admission_rejections(self):
        h = Harness("uncontrolled", max_outstanding=2)
        for i in range(3):
            h.add(f"r{i}", samples=2)
        self.assertEqual(h.ledger.get("r2").error_code, "queue_full")
        h.add("bad", samples=3)
        self.assertEqual(h.ledger.get("bad").error_code, "invalid_input")

    def test_drop_expired_only_touches_queued_work(self):
        h = Harness("fifo_serial", devices=(("gpuA", ["resnet50"]),), expiry_policy="drop_expired")
        h.add("running", samples=2, deadline=1 * MS)
        h.add("waiting", samples=2, deadline=1 * MS)
        h.s.dispatch(0)
        h.s.on_tick(5 * MS)
        self.assertEqual((h.ledger.get("running").state.value, h.ledger.get("waiting").state.value),
                         ("dispatched", "expired"))

    def test_batches_merge_compatible_requests_and_keep_order(self):
        h = Harness("uncontrolled", devices=(("gpuA", ["resnet50"]),), slots=1)
        h.s.limits["critical"] = BatchLimits(4, 5 * MS)
        for i in range(4):
            h.add(f"r{i}", samples=1, deadline=100 * MS, now=0)
        h.s.dispatch(0)
        (b,) = h.sent
        self.assertEqual([r.request_id for r in b.requests], ["r0", "r1", "r2", "r3"])
        self.assertEqual((b.slices, b.total_samples), (((0, 1), (1, 2), (2, 3), (3, 4)), 4))


if __name__ == "__main__":
    unittest.main()
