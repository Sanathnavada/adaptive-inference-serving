import time
import unittest

from gpu_support import ROOT, TOL, HAVE_CUDA, decode, make_batch, requires_cuda

if HAVE_CUDA:
    import torch

    from adaptive_inference_serving.runtime.fixtures import FixtureProvider
    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.runtime.stages import StagingSpec
    from adaptive_inference_serving.runtime.torch_backend import TorchBackend
    from adaptive_inference_serving.types import SlotKey

MODELS = ("resnet50", "mobilenet_v3_large", "encoder6")
SIZES = [1, 4]


@requires_cuda
class StagedBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = ModelRegistry.load(ROOT / "configs/models.toml")
        cls.staging = StagingSpec(stages=4, lookahead_stages=1, hold_max_ms=300.0, classes=("background",))
        cls.be = TorchBackend(fixture_mode="host", output_mode="tensor")
        cls.be.prepare(0, (0, 1), staging=cls.staging)
        for m in MODELS:
            spec = cls.reg.get_spec(m)
            cls.be.load(spec)
            cls.be.warm(spec.key, SIZES)
        cls.slot = SlotKey(cls.be.device_uuid, 1, 0)
        cls.fixtures = FixtureProvider()

    @classmethod
    def tearDownClass(cls):
        cls.be.close()

    def tearDown(self):
        self.be.set_hold(False)
        for h in list(self.be._active.values()):
            self.finish(h)

    def finish(self, handle, timeout=30):
        end = time.monotonic() + timeout
        while True:
            self.be.advance(handle)
            comp = self.be.poll(handle)
            if comp is not None:
                return comp
            self.assertLess(time.monotonic(), end, "batch never completed")
            time.sleep(0.0005)

    def batch(self, model_id, samples, n, traffic_class="background"):
        return make_batch(self.reg, model_id, samples, [11, 12][:n], n, self.slot, traffic_class=traffic_class)

    def test_staged_output_matches_the_whole_forward_for_every_model(self):
        for model_id in MODELS:
            spec = self.reg.get_spec(model_id)
            batch = self.batch(model_id, 2, 2)
            comp = self.finish(self.be.submit(batch, 0))
            self.assertGreater(comp.stages, 1, model_id)
            module = self.be._models[model_id][1]
            for req, result in zip(batch.requests, comp.results):
                x = self.fixtures.materialize(req.input).to(self.be.device)
                with torch.inference_mode():
                    ref = module(x).cpu()
                got = decode(result)
                err, scale = (got.float() - ref.float()).abs().max().item(), ref.float().abs().max().item()
                tol = TOL[spec.precision]
                self.assertLessEqual(err, tol["atol"] * 1e-3 + tol["rtol"] * scale, f"{model_id}: error {err:.3e}, scale {scale:.3e}")

    def test_stage_plans_cover_every_unit_once_in_order(self):
        for model_id in MODELS:
            plan = self.be.stage_plans[model_id]
            ranges = plan["unit_ranges"]
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], len(plan["unit_ms"]))
            self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])))
            self.assertLessEqual(len(ranges), self.staging.stages)

    def test_critical_batches_are_not_staged(self):
        comp = self.finish(self.be.submit(self.batch("resnet50", 1, 1, "critical"), 0))
        self.assertEqual((comp.stages, comp.hold_ms), (1, 0.0))

    def test_a_hold_stops_launching_after_the_lookahead_and_release_finishes_the_batch(self):
        self.be.set_hold(True)
        handle = self.be.submit(self.batch("resnet50", 4, 1), 0)
        for _ in range(20):
            self.be.advance(handle)
            time.sleep(0.005)
        st = handle.staged
        self.assertLess(st.next_stage, len(st.stages))
        self.assertLessEqual(st.next_stage, 1 + self.staging.lookahead_stages)
        self.assertIsNone(self.be.poll(handle))
        self.be.set_hold(False)
        comp = self.finish(handle)
        self.assertEqual(comp.forced_releases, 0)
        self.assertGreater(comp.hold_ms, 0.0)

    def test_the_hold_limit_lets_the_batch_through(self):
        be = TorchBackend(fixture_mode="host", output_mode="tensor")
        quick = StagingSpec(stages=4, lookahead_stages=0, hold_max_ms=30.0, classes=("background",))
        be.prepare(0, (0,), staging=quick)
        spec = self.reg.get_spec("mobilenet_v3_large")
        be.load(spec)
        be.warm(spec.key, SIZES)
        try:
            be.set_hold(True)
            batch = make_batch(self.reg, "mobilenet_v3_large", 4, [5], 1, SlotKey(be.device_uuid, 1, 0), traffic_class="background")
            handle = be.submit(batch, 0)
            end = time.monotonic() + 10
            comp = None
            while comp is None:
                be.advance(handle)
                comp = be.poll(handle)
                self.assertLess(time.monotonic(), end, "a batch under a permanent hold never finished")
            self.assertEqual(comp.forced_releases, 1)
            self.assertGreaterEqual(comp.hold_ms, 29.0)
        finally:
            be.close()


if __name__ == "__main__":
    unittest.main()
