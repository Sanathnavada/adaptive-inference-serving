import dataclasses
import unittest

from test_scheduling import MS, Harness, REG, ROOT

from adaptive_inference_serving.config import ConfigError, StagingConfig, load_run_config, validate_run_config
from adaptive_inference_serving.runtime.fake_worker import FakeBackend, FakeModelCost, FakeWorkerSpec
from adaptive_inference_serving.runtime.stages import StagingSpec
from adaptive_inference_serving.types import Batch, InputSpec, Request, SlotKey, TrafficClass


class HoldSignalTest(unittest.TestCase):
    def harness(self, **kw):
        return Harness("static_gate", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), staging=True, **kw)

    def test_no_hold_message_without_staging(self):
        h = Harness("static_gate", devices=(("gpuA", ["resnet50"]),))
        h.add("c", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        self.assertEqual(h.holds, [])

    def test_a_running_critical_batch_holds_the_device_and_its_completion_releases_it(self):
        h = self.harness()
        h.add("c", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        self.assertEqual(h.holds, [("gpuA", True)])
        h.finish(h.sent[0], 5 * MS)
        h.s.dispatch(5 * MS)
        self.assertEqual(h.holds, [("gpuA", True), ("gpuA", False)])

    def test_the_state_is_sent_on_changes_only(self):
        h = self.harness()
        h.add("c1", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        h.add("c2", model="resnet50", samples=2, deadline=100 * MS)
        h.s.dispatch(1 * MS)
        h.s.dispatch(2 * MS)
        self.assertEqual(h.holds, [("gpuA", True)])

    def test_a_background_batch_alone_does_not_hold(self):
        h = self.harness()
        h.add("bg", cls="background", samples=2)
        h.s.dispatch(0)
        self.assertEqual(len(h.sent), 1)
        self.assertEqual(h.holds, [])

    def test_a_full_mailbox_is_retried_on_the_next_dispatch(self):
        h = self.harness()
        h.hold_accept = False
        h.add("c", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        self.assertEqual(h.holds, [])
        self.assertEqual(h.s.next_wake_ns(), 1 * MS)
        h.hold_accept = True
        h.s.dispatch(1 * MS)
        self.assertEqual(h.holds, [("gpuA", True)])

    def test_every_hold_change_is_journaled(self):
        from adaptive_inference_serving.observe.journal import Journal  # noqa: F401  (documents the sink the scheduler writes to)

        class Sink:
            def __init__(self):
                self.rows = []

            def append(self, kind, t_ns, request_ids=(), **fields):
                self.rows.append((kind, t_ns, fields.get("data")))

        h = self.harness()
        h.ledger.sink = Sink()
        h.add("c", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        holds = [r for r in h.ledger.sink.rows if r[0] == "hold"]
        self.assertEqual(len(holds), 1)
        self.assertEqual((holds[0][2]["device"], holds[0][2]["hold"], holds[0][2]["critical_running"]), ("gpuA", True, True))

    def test_a_restarted_worker_gets_the_current_state_again(self):
        h = Harness("static_gate", devices=(("gpuA", ["resnet50", "mobilenet_v3_large"]),), staging=True)
        h.add("c", model="mobilenet_v3_large", samples=2, deadline=100 * MS)
        h.s.dispatch(0)
        self.assertEqual(h.holds, [("gpuA", True)])
        h.s.on_worker_failure("gpuA", 1 * MS, "crash")
        h.s.on_worker_recovered("gpuA", (0, 1), 2, 2 * MS)
        h.s.dispatch(3 * MS)
        self.assertEqual(h.holds[-1], ("gpuA", True))


class StagingConfigTest(unittest.TestCase):
    def cfg(self, **over):
        base = load_run_config(ROOT / "configs/fake.toml")
        return dataclasses.replace(base, **over)

    def test_enabled_staging_needs_streams_or_contexts_mode(self):
        cfg = self.cfg(mode="serial", staging=StagingConfig(enabled=True))
        with self.assertRaisesRegex(ConfigError, "serial"):
            validate_run_config(cfg)

    def test_bad_values_name_the_field(self):
        for bad, text in ((StagingConfig(enabled=True, stages=1), "stages"),
                          (StagingConfig(enabled=True, lookahead_stages=-1), "lookahead_stages"),
                          (StagingConfig(enabled=True, hold_max_ms=0.0), "hold_max_ms"),
                          (StagingConfig(enabled=True, classes=("urgent",)), "classes")):
            with self.assertRaisesRegex(ConfigError, text):
                validate_run_config(self.cfg(mode="streams", staging=bad))

    def test_disabled_staging_is_not_validated(self):
        validate_run_config(self.cfg(mode="streams", staging=StagingConfig(enabled=False, stages=1)))


class FakeStagedBackendTest(unittest.TestCase):
    """The fake backend mirrors the real one: stages advance on their own, a hold stops them at a boundary, and the hold
    limit lets the batch through."""

    def setUp(self):
        self.now = 0
        self.spec = REG.get_spec("resnet50")

    def backend(self, hold_max_ms=50.0):
        be = FakeBackend(FakeWorkerSpec({"resnet50": FakeModelCost(0, 20 * MS)}))  # a 2-sample batch takes 40 ms
        be._now = lambda: self.now
        be.prepare(0, (0,), staging=StagingSpec(4, 1, hold_max_ms, ("background",)))
        be.load(self.spec)
        return be

    def batch(self, cls="background"):
        r = Request("t", "r0", self.spec.key, TrafficClass(cls),
                    InputSpec("fixture", (2, *self.spec.supported_shapes[0]), self.spec.input_dtype, "f", 1), 2, 0, 0, None)
        return Batch("b0", "d0", self.spec.key, tuple(self.spec.supported_shapes[0]), (r,), ((0, 2),), 2,
                     SlotKey("fake-gpu-0", 1, 0), None, 0)

    def run_to_end(self, be, handle, step_ns, limit_ns):
        comp = None
        while comp is None and self.now < limit_ns:
            be.advance(handle)
            comp = be.poll(handle)
            self.now += step_ns
        return comp

    def test_an_unheld_staged_batch_takes_its_service_time(self):
        be = self.backend()
        handle = be.submit(self.batch(), 0)
        comp = self.run_to_end(be, handle, MS, 200 * MS)
        self.assertIsNotNone(comp)
        self.assertEqual((comp.stages, comp.hold_ms, comp.forced_releases), (4, 0.0, 0))
        self.assertAlmostEqual(self.now / MS, 40.0, delta=2.0)

    def test_a_hold_stops_the_batch_at_a_stage_boundary_and_release_resumes_it(self):
        be = self.backend()
        be.set_hold(True)
        handle = be.submit(self.batch(), 0)
        self.assertIsNone(self.run_to_end(be, handle, MS, 30 * MS))  # still held after more than one stage
        be.set_hold(False)
        comp = self.run_to_end(be, handle, MS, 200 * MS)
        self.assertIsNotNone(comp)
        self.assertGreater(comp.hold_ms, 10.0)
        self.assertEqual(comp.forced_releases, 0)

    def test_the_hold_limit_releases_a_batch_that_stays_held(self):
        be = self.backend(hold_max_ms=25.0)
        be.set_hold(True)
        comp = self.run_to_end(be, be.submit(self.batch(), 0), MS, 400 * MS)
        self.assertIsNotNone(comp, "a permanent hold must not starve a batch")
        self.assertEqual(comp.forced_releases, 1)

    def test_critical_batches_ignore_the_hold(self):
        be = self.backend()
        be.set_hold(True)
        comp = self.run_to_end(be, be.submit(self.batch("critical"), 0), MS, 200 * MS)
        self.assertEqual((comp.stages, comp.hold_ms), (1, 0.0))


if __name__ == "__main__":
    unittest.main()
