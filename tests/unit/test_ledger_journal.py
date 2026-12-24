import json
import tempfile
import unittest
from pathlib import Path

from gpulab.errors import JournalError, LedgerError
from gpulab.observe.derive import derive_run, load_events
from gpulab.observe.journal import Journal
from gpulab.serving.ledger import Ledger
from gpulab.types import InputSpec, ModelKey, Request, Result, SlotKey, TrafficClass

MK = ModelKey("m", "v1", "fp32", "torch_eager")
SLOT = SlotKey("gpu0", 1, 0)


def req(i, deadline=None, cls=TrafficClass.CRITICAL):
    return Request("run", f"r{i}", MK, cls, InputSpec("fixture", (1, 3), "float32", "f", 0), 1, 100, 100, deadline)


class ListSink:
    def __init__(self):
        self.events = []

    def append(self, kind, t_ns, request_ids=(), **fields):
        self.events.append((kind, t_ns, tuple(request_ids)))


class LedgerTest(unittest.TestCase):
    def queued(self, ledger, i=1, deadline=None):
        ledger.offer(req(i, deadline), 100)
        ledger.admit(f"r{i}", 100)

    def test_happy_path_and_counters(self):
        L = Ledger()
        self.queued(L, 1, deadline=1000)
        self.assertEqual(L.outstanding, 1)
        L.dispatch(["r1"], "b1", SLOT, 200)
        L.complete(Result("r1", "succeeded"), 900)
        e = L.get("r1")
        self.assertTrue(e.deadline_met)
        self.assertEqual((L.outstanding, e.terminal_ns), (0, 900))

    def test_late_is_success_not_failure(self):
        L = Ledger()
        self.queued(L, 1, deadline=500)
        L.dispatch(["r1"], "b1", SLOT, 200)
        L.complete(Result("r1", "succeeded"), 900)
        self.assertFalse(L.get("r1").deadline_met)
        self.assertEqual(L.counts()["succeeded"], 1)

    def test_illegal_transitions_raise(self):
        L = Ledger()
        L.offer(req(1), 100)
        with self.assertRaises(LedgerError):
            L.offer(req(1), 100)  # duplicate id
        with self.assertRaises(LedgerError):
            L.complete(Result("r1", "succeeded"), 100)  # complete before dispatch
        L.admit("r1", 100)
        with self.assertRaises(LedgerError):
            L.admit("r1", 100)
        L.dispatch(["r1"], "b1", SLOT, 150)
        L.complete(Result("r1", "failed", error_code="x"), 200)
        with self.assertRaises(LedgerError):
            L.complete(Result("r1", "succeeded"), 300)  # double completion
        self.assertEqual(L.outstanding, 0)  # not decremented twice

    def test_dispatch_is_all_or_nothing(self):
        L = Ledger()
        self.queued(L, 1)
        L.offer(req(2), 100)  # offered but never admitted
        with self.assertRaises(LedgerError):
            L.dispatch(["r1", "r2"], "b1", SLOT, 150)
        self.assertEqual(L.get("r1").state.value, "queued")

    def test_cancel_queued_vs_dispatched(self):
        L = Ledger()
        self.queued(L, 1)
        self.queued(L, 2)
        L.dispatch(["r2"], "b1", SLOT, 150)
        self.assertTrue(L.cancel("r1", 160))
        self.assertFalse(L.cancel("r2", 160))
        self.assertEqual(L.get("r2").state.value, "dispatched")  # keeps its slot
        self.assertTrue(L.get("r2").client_abandoned)
        self.assertEqual(L.outstanding, 1)

    def test_cutoff_lists_unresolved_only(self):
        L = Ledger()
        self.queued(L, 1)
        self.queued(L, 2)
        L.dispatch(["r2"], "b1", SLOT, 150)
        L.complete(Result("r2", "succeeded"), 200)
        L.offer(req(3), 100)
        L.reject("r3", "queue_full", 100)
        self.assertEqual(L.cutoff(300), ["r1"])

    def test_events_are_emitted(self):
        sink = ListSink()
        L = Ledger(sink=sink)
        self.queued(L, 1)
        L.dispatch(["r1"], "b1", SLOT, 150)
        L.complete(Result("r1", "succeeded"), 200)
        self.assertEqual([e[0] for e in sink.events], ["offered", "admitted", "dispatch", "result"])


class JournalTest(unittest.TestCase):
    def test_writes_contiguous_seq_and_replays(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "events.jsonl"
            j = Journal(path, "run")
            L = Ledger(sink=j)
            L.offer(req(1, 1000), 100)
            L.admit("r1", 100)
            L.dispatch(["r1"], "b1", SLOT, 150, decision_id="d1")
            L.complete(Result("r1", "succeeded"), 400)
            L.cutoff(500)
            j.close()
            ev = load_events(path)
            self.assertEqual([e["seq"] for e in ev], list(range(5)))
            run = derive_run(ev)
            self.assertEqual(run.problems, [])
            self.assertTrue(run.rows["r1"].deadline_met)

    def test_overflow_raises_instead_of_dropping(self):
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "e.jsonl", "run", capacity=1)
            # A capacity-1 queue cannot keep up with a tight producer loop, so it must overflow loudly.
            with self.assertRaises(JournalError):
                for i in range(200_000):
                    j.append("offered", i, [f"r{i}"], data={})
            with self.assertRaises(JournalError):
                j.close()

    def test_nan_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            j = Journal(Path(d) / "e.jsonl", "run")
            j.append("offered", 1, ["r1"], data={"x": float("nan")})
            with self.assertRaises(JournalError):
                j.close()

    def test_replay_flags_illegal_history(self):
        ev = [
            {"schema_version": 1, "run_id": "r", "seq": 0, "kind": "offered", "t_ns": 1, "request_ids": ["a"],
             "batch_id": None, "data": {"model_id": "m", "traffic_class": "critical", "samples": 1,
                                        "intended_ns": 1, "deadline_ns": None}},
            {"schema_version": 1, "run_id": "r", "seq": 1, "kind": "result", "t_ns": 2, "request_ids": ["a"],
             "batch_id": "b", "data": {"status": "succeeded"}},
        ]
        problems = derive_run(ev).problems
        self.assertTrue(any("illegal" in p for p in problems), problems)
        ev[1]["seq"] = 5
        self.assertTrue(any("seq" in p for p in derive_run(ev).problems))


if __name__ == "__main__":
    unittest.main()
