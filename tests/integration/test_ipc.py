import dataclasses
import time
import unittest
from pathlib import Path

from adaptive_inference_serving.runtime.fake_worker import FakeModelCost, FakeWorkerSpec
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.runtime.supervisor import Supervisor
from adaptive_inference_serving.runtime.transport import COMPLETE, ERROR, EXECUTE, HEARTBEAT, PING, READY, STOP, validate_envelope, envelope, EVENTS
from adaptive_inference_serving.runtime.worker import WorkerProcessSpec
from adaptive_inference_serving.types import Batch, InputSpec, Request, SlotKey, TrafficClass

ROOT = Path(__file__).resolve().parents[2]
REG = ModelRegistry.load(ROOT / "configs/models.toml")


def batch(bid, model="resnet50", n=1, gen=1, slot=0, uuid="fake-gpu-0"):
    spec = REG.get_spec(model)
    r = Request("t", f"{bid}-r", spec.key, TrafficClass.CRITICAL,
                InputSpec("fixture", (n, *spec.supported_shapes[0]), spec.input_dtype, "f", 1), n, 0, 0, None)
    return Batch(bid, "d", spec.key, tuple(spec.supported_shapes[0]), (r,), ((0, n),), n, SlotKey(uuid, gen, slot), None, 0)


def spec(**over):
    base = dict(visible_index=0, models=[REG.get_spec("resnet50"), REG.get_spec("mobilenet_v3_large")],
                warm_sizes={"resnet50": [1], "mobilenet_v3_large": [1]}, slot_ids=(0, 1), backend="fake", heartbeat_ms=50)
    return WorkerProcessSpec(**{**base, **over})


def drain(h, want, timeout=10):
    got, end = [], time.monotonic() + timeout
    while time.monotonic() < end and not want(got):
        got += h.poll_events()
        time.sleep(0.002)
    return got


class IpcTest(unittest.TestCase):
    def setUp(self):
        self.sup = Supervisor(mailbox_capacity=4)
        self.addCleanup(self.sup.stop_all, 5)

    def start(self, **over):
        h = self.sup.start(spec(**over))
        self.sup.wait_ready(h, 30)
        return h

    def test_handshake_execute_complete_and_clean_stop(self):
        h = self.start()
        self.assertEqual((h.state, h.device_uuid), ("READY", "fake-gpu-0"))
        self.assertTrue(h.try_send(EXECUTE, "b1", batch=batch("b1"), slot_id=0))
        ev = drain(h, lambda g: any(m["kind"] == COMPLETE for m in g))
        kinds = [m["kind"] for m in ev if m["kind"] != HEARTBEAT]
        self.assertEqual(kinds, ["ACK", "LAUNCH", "COMPLETE"])
        comp = next(m for m in ev if m["kind"] == COMPLETE)["payload"]["completion"]
        self.assertEqual(comp.results[0].status, "succeeded")
        self.assertEqual(self.sup.stop(h, 5), "clean")
        self.assertEqual(h.state, "STOPPED")

    def test_stale_generation_command_is_rejected_by_worker(self):
        h = self.start()
        h.outbox.try_put(envelope(PING, 99))  # command for another generation
        ev = drain(h, lambda g: any(m["kind"] == ERROR for m in g))
        self.assertEqual(next(m for m in ev if m["kind"] == ERROR)["payload"]["code"], "bad_command")

    def test_busy_slot_is_reported_as_error_not_silently_queued(self):
        slow = dataclasses.replace(FakeWorkerSpec.default(), costs={
            k: FakeModelCost(300_000_000, 0) for k in FakeWorkerSpec.default().costs})
        h = self.start(fake_spec=slow)
        h.try_send(EXECUTE, "b1", batch=batch("b1"), slot_id=0)
        h.try_send(EXECUTE, "b2", batch=batch("b2", "mobilenet_v3_large"), slot_id=0)
        ev = drain(h, lambda g: sum(m["kind"] == COMPLETE for m in g) >= 1 and any(m["kind"] == ERROR for m in g))
        err = next(m for m in ev if m["kind"] == ERROR)
        self.assertEqual((err["payload"]["code"], err["batch_id"]), ("submit_failed", "b2"))

    def test_full_mailbox_returns_false_instead_of_blocking(self):
        h = self.start()
        h.outbox._q.queue.clear()
        for _ in range(4):
            h.outbox.try_put("x")
        t0 = time.monotonic()
        self.assertFalse(h.try_send(PING))
        self.assertLess(time.monotonic() - t0, 0.05)
        h.outbox._q.queue.clear()

    def test_long_batch_does_not_cause_a_false_timeout(self):
        slow = dataclasses.replace(FakeWorkerSpec.default(), costs={
            k: FakeModelCost(600_000_000, 0) for k in FakeWorkerSpec.default().costs})
        h = self.start(fake_spec=slow)
        h.try_send(EXECUTE, "b1", batch=batch("b1"), slot_id=0)
        ev = drain(h, lambda g: any(m["kind"] == COMPLETE for m in g))
        beats = [m for m in ev if m["kind"] == HEARTBEAT]
        self.assertGreaterEqual(len(beats), 3)  # heartbeats kept flowing while the batch ran
        self.assertTrue(h.is_alive())

    def test_crash_is_detected_as_unhealthy(self):
        slow = dataclasses.replace(FakeWorkerSpec.default(), costs={
            k: FakeModelCost(5_000_000_000, 0) for k in FakeWorkerSpec.default().costs})
        h = self.start(fake_spec=slow)
        h.try_send(EXECUTE, "b1", batch=batch("b1"), slot_id=0)
        drain(h, lambda g: any(m["kind"] == "ACK" for m in g))
        h.process.kill()
        end = time.monotonic() + 10
        while h.state != "UNHEALTHY" and time.monotonic() < end:
            h.poll_events()
            time.sleep(0.01)
        self.assertEqual(h.state, "UNHEALTHY")
        self.assertFalse(h.is_alive())

    def test_stop_drains_inflight_work_first(self):
        slow = dataclasses.replace(FakeWorkerSpec.default(), costs={
            k: FakeModelCost(200_000_000, 0) for k in FakeWorkerSpec.default().costs})
        h = self.start(fake_spec=slow)
        h.try_send(EXECUTE, "b1", batch=batch("b1"), slot_id=0)
        drain(h, lambda g: any(m["kind"] == "ACK" for m in g))
        h.try_send(STOP)
        ev = drain(h, lambda g: any(m["kind"] == "STOPPED" for m in g))
        kinds = [m["kind"] for m in ev if m["kind"] != HEARTBEAT]
        self.assertLess(kinds.index("COMPLETE"), kinds.index("STOPPED"))

    def test_envelope_validation(self):
        self.assertIsNone(validate_envelope(envelope(READY, 1), EVENTS))
        for bad in (None, {}, {"v": 2}, envelope("NOPE", 1), {**envelope(READY, 1), "gen": "1"}):
            self.assertIsNotNone(validate_envelope(bad, EVENTS))


if __name__ == "__main__":
    unittest.main()
