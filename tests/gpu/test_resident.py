import time
import unittest

from gpu_support import ROOT, HAVE_CUDA, decode, make_batch, requires_cuda

if HAVE_CUDA:
    import torch

    from adaptive_inference_serving.runtime.fixtures import hash_seed
    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.runtime.torch_backend import TorchBackend
    from adaptive_inference_serving.types import SlotKey


@requires_cuda
class ResidentInputTest(unittest.TestCase):
    """Resident mode skips the host copy and runs a fixed deterministic input per (model, batch size)."""

    def test_resident_runs_without_h2d_on_a_fixed_input(self):
        reg = ModelRegistry.load(ROOT / "configs/models.toml")
        spec = reg.get_spec("mobilenet_v3_large")
        be = TorchBackend(fixture_mode="resident", output_mode="tensor")
        be.prepare(0, (0,))
        try:
            be.load(spec)
            be.warm(spec.key, [2])
            slot = SlotKey(be.device_uuid, 1, 0)
            outs = []
            for i, seed in enumerate((1, 2)):  # different request seeds must not change a resident run
                h = be.submit(make_batch(reg, spec.id, 2, [seed], i, slot), 0)
                deadline = time.monotonic() + 30
                while (c := be.poll(h)) is None:
                    self.assertLess(time.monotonic(), deadline)
                self.assertIsNone(c.cuda_h2d_ms)
                outs.append(decode(c.results[0]))
            self.assertTrue(torch.equal(outs[0], outs[1]))
            g = torch.Generator().manual_seed(hash_seed(f"resident:{spec.id}", 2))
            x = torch.randn((2, *spec.supported_shapes[0]), generator=g).to(be.device)
            with torch.inference_mode():
                ref = be._models[spec.id][1](x).cpu()
            err = (outs[0].float() - ref.float()).abs().max().item()
            self.assertLessEqual(err, 1e-4 * ref.float().abs().max().item() + 1e-8)
        finally:
            be.close()


if __name__ == "__main__":
    unittest.main()
