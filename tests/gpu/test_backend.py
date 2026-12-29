import os
import time
import unittest
from unittest import mock

from gpu_support import ROOT, TOL, HAVE_CUDA, decode, make_batch, requires_cuda

if HAVE_CUDA:
    import torch

    from adaptive_inference_serving.runtime.fixtures import FixtureProvider
    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.runtime.torch_backend import TorchBackend, build_module, weight_hash
    from adaptive_inference_serving.types import SlotKey

MODELS = ("resnet50", "mobilenet_v3_large", "encoder6")
SIZES = [1, 2, 4, 8]
REGISTRY = os.environ.get("ADAPTIVE_INFERENCE_SERVING_TEST_REGISTRY", "configs/models.toml")  # configs/models_large.toml checks the large-host batch sizes


@requires_cuda
class BackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = ModelRegistry.load(ROOT / REGISTRY)
        cls.be = TorchBackend(fixture_mode="host", output_mode="tensor")
        cls.be.prepare(0, (0, 1))
        cls.infos = {}
        for m in MODELS:
            spec = cls.reg.get_spec(m)
            cls.infos[m] = cls.be.load(spec)
            cls.be.warm(spec.key, [n for n in SIZES if n in spec.allowed_batches] + [max(spec.allowed_batches)])
        cls.slot = [SlotKey(cls.be.device_uuid, 1, i) for i in range(2)]
        cls.ref_fixtures = FixtureProvider()

    @classmethod
    def tearDownClass(cls):
        cls.be.close()

    def tearDown(self):
        for h in list(self.be._active.values()):  # a failed test must not leave a slot busy for the next one
            while self.be.poll(h) is None:
                time.sleep(0.001)

    def run_batch(self, batch, slot_id):
        h = self.be.submit(batch, slot_id)
        deadline = time.monotonic() + 30
        while (c := self.be.poll(h)) is None:
            self.assertLess(time.monotonic(), deadline, "batch never completed")
        return c

    def reference(self, model_id, request):
        module = self.be._models[model_id][1]
        x = self.ref_fixtures.materialize(request.input).to(self.be.device)
        with torch.inference_mode():
            return module(x).cpu()

    def assert_matches(self, model_id, request, result):
        spec = self.reg.get_spec(model_id)
        ref, got = self.reference(model_id, request), decode(result)
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertTrue(torch.isfinite(got.float()).all())
        # Normwise check: random-weight logits range from ~1e-10 (mobilenet) to ~1e2 (resnet), so an absolute
        # tolerance alone is either vacuous or too strict. Error is judged against the output's own scale.
        err = (got.float() - ref.float()).abs().max().item()
        scale = ref.float().abs().max().item()
        tol = TOL[spec.precision]
        self.assertLessEqual(err, tol["atol"] * 1e-3 + tol["rtol"] * scale,
                             f"{model_id}: max error {err:.3e} vs output scale {scale:.3e}")
        return err / scale if scale else 0.0

    # ---- F-01 / F-11: real outputs, reproducible weights ----
    def test_weight_hash_reproducible_and_seed_sensitive(self):
        for m in MODELS:
            spec = self.reg.get_spec(m)
            self.assertEqual(weight_hash(build_module(spec)), self.infos[m].weight_hash)
        import dataclasses
        other = dataclasses.replace(self.reg.get_spec("resnet50"), seed=1)
        self.assertNotEqual(weight_hash(build_module(other)), self.infos["resnet50"].weight_hash)

    def test_each_model_output_shape_and_correctness(self):
        shapes = {"resnet50": (4, 1000), "mobilenet_v3_large": (4, 1000), "encoder6": (4, 128, 512)}
        for m in MODELS:
            with self.subTest(model=m):
                b = make_batch(self.reg, m, 4, [3], 1, self.slot[0])
                c = self.run_batch(b, 0)
                self.assertEqual(c.results[0].status, "succeeded")
                self.assertEqual(c.results[0].shape, shapes[m])
                self.assert_matches(m, b.requests[0], c.results[0])
                self.assertGreater(c.cuda_forward_ms, 0)
                self.assertGreater(c.cuda_h2d_ms, 0)

    def test_batched_equals_individual_requests(self):
        for m in MODELS:
            with self.subTest(model=m):
                b = make_batch(self.reg, m, 1, [1, 2, 3, 4], 2, self.slot[0])
                c = self.run_batch(b, 0)
                errs = [self.assert_matches(m, r, res) for r, res in zip(b.requests, c.results)]
                print(f"\n  {m}: batch-of-4 vs single, max error / output scale = {max(errs):.3e}")

    def test_largest_supported_batch_equals_reference(self):
        for m in MODELS:
            with self.subTest(model=m):
                top = max(self.reg.get_spec(m).allowed_batches)
                b = make_batch(self.reg, m, 1, [top // 2, top - top // 2], 4, self.slot[0])
                c = self.run_batch(b, 0)
                errs = [self.assert_matches(m, r, res) for r, res in zip(b.requests, c.results)]
                print(f"\n  {m}: batch of {top} vs reference, max error / output scale = {max(errs):.3e}")

    def test_different_inputs_give_different_outputs(self):
        b = make_batch(self.reg, "resnet50", 1, [1, 2], 3, self.slot[0])
        c = self.run_batch(b, 0)
        self.assertNotEqual(c.results[0].digest, c.results[1].digest)

    # ---- F-03: stream slots, lifetimes, no device-wide sync ----
    def test_interleaved_slots_100_submits_stay_correct(self):
        order = ["resnet50", "mobilenet_v3_large"] * 60
        pending: dict[int, tuple] = {}
        done = 0
        with mock.patch.object(torch.cuda, "synchronize", side_effect=AssertionError("device-wide sync on hot path")), \
             mock.patch.object(torch.cuda.Event, "synchronize", side_effect=AssertionError("event sync on hot path")):
            n = 0
            while done < len(order):
                for sid in (0, 1):
                    if sid not in pending and n < len(order):
                        # each slot always runs the same model, so two models are genuinely in flight together
                        m = order[sid]
                        b = make_batch(self.reg, m, 2, [n, n + 1], 100 + n, self.slot[sid])
                        pending[sid] = (b, self.be.submit(b, sid), m)
                        n += 1
                self.assertLessEqual(len(self.be._active), 2)  # credits never exceed slots
                for sid in list(pending):
                    b, h, m = pending[sid]
                    if (c := self.be.poll(h)) is not None:
                        for req, res in zip(b.requests, c.results):
                            self.assert_matches(m, req, res)
                        del pending[sid]
                        done += 1
        self.assertEqual(done, 120)

    def test_two_models_in_flight_together_both_correct(self):
        b0 = make_batch(self.reg, "resnet50", 8, [5], 200, self.slot[0])
        b1 = make_batch(self.reg, "mobilenet_v3_large", 8, [6], 201, self.slot[1])
        h0, h1 = self.be.submit(b0, 0), self.be.submit(b1, 1)
        self.assertEqual(len(self.be._active), 2)
        got = {}
        deadline = time.monotonic() + 30
        while len(got) < 2:
            self.assertLess(time.monotonic(), deadline)
            for name, h in (("r", h0), ("m", h1)):
                if name not in got and (c := self.be.poll(h)) is not None:
                    got[name] = c
        self.assert_matches("resnet50", b0.requests[0], got["r"].results[0])
        self.assert_matches("mobilenet_v3_large", b1.requests[0], got["m"].results[0])

    # ---- ownership and error behaviour ----
    def test_guards(self):
        b = make_batch(self.reg, "resnet50", 8, [1], 300, self.slot[0])
        h = self.be.submit(b, 0)
        try:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                self.be.submit(make_batch(self.reg, "mobilenet_v3_large", 1, [1], 301, self.slot[0]), 0)
            with self.assertRaisesRegex(RuntimeError, "already executing"):
                self.be.submit(make_batch(self.reg, "resnet50", 8, [2], 302, self.slot[1]), 1)
            with self.assertRaisesRegex(RuntimeError, "in flight"):
                self.be.unload(b.model)
        finally:
            while self.be.poll(h) is None:
                time.sleep(0.001)
        stale = SlotKey(self.be.device_uuid, 99, 1)
        with self.assertRaisesRegex(RuntimeError, "stale generation"):
            self.be.submit(make_batch(self.reg, "resnet50", 1, [1], 303, stale), 1)
        with self.assertRaisesRegex(RuntimeError, "not warmed"):
            self.be.submit(make_batch(self.reg, "resnet50", 3, [1], 304, self.slot[1]), 1)

    def test_timestamps_are_ordered(self):
        c = self.run_batch(make_batch(self.reg, "mobilenet_v3_large", 4, [9], 400, self.slot[0]), 0)
        self.assertLessEqual(c.worker_received_ns, c.launch_start_ns)
        self.assertLessEqual(c.launch_start_ns, c.launch_end_ns)
        self.assertLessEqual(c.launch_end_ns, c.gpu_done_observed_ns)
        self.assertLessEqual(c.gpu_done_observed_ns, c.result_ready_ns)


    def test_unload_releases_memory_and_reload_restores_identical_outputs(self):
        spec = self.reg.get_spec("mobilenet_v3_large")
        b = make_batch(self.reg, spec.id, 4, [7], 500, self.slot[0])
        before = decode(self.run_batch(b, 0).results[0]).clone()
        used = torch.cuda.memory_allocated()
        self.be.unload(spec.key)
        self.assertLess(torch.cuda.memory_allocated(), used)
        with self.assertRaisesRegex(RuntimeError, "not warmed"):  # an unloaded model cannot be launched
            self.be.submit(make_batch(self.reg, spec.id, 4, [7], 501, self.slot[0]), 0)
        info = self.be.load(spec)
        self.be.warm(spec.key, SIZES)
        self.assertEqual(info.weight_hash, self.infos[spec.id].weight_hash)
        after = decode(self.run_batch(make_batch(self.reg, spec.id, 4, [7], 502, self.slot[0]), 0).results[0])
        self.assertTrue(torch.equal(before, after))

    def test_footprints_measured_and_residency_plan_fits_this_gpu(self):
        from adaptive_inference_serving.runtime.memory import check_residency

        fps = [self.be.measure_footprint(self.reg.key_for(m), SIZES) for m in MODELS]
        for f in fps:
            print(f"\n  {f.model_id}: weights {f.resident_bytes / 2**20:.0f} MiB, peak batch +{f.peak_incremental_bytes / 2**20:.0f} MiB, "
                  f"staging {f.staging_bytes_per_slot / 2**20:.1f} MiB/slot")
            self.assertGreater(f.resident_bytes, 0)
            self.assertGreaterEqual(f.peak_incremental_bytes, 0)
        snap = self.be.memory_snapshot()
        context = snap.device_total_bytes - snap.device_free_bytes - snap.reserved_bytes
        check = check_residency(fps, 2, snap.device_total_bytes, max(context, 0), 0.15, 256 << 20)
        print(f"  plan: {check.reason} (required {check.required_bytes >> 20} MiB)")
        self.assertTrue(check.ok, check.reason)


if __name__ == "__main__":
    unittest.main()
