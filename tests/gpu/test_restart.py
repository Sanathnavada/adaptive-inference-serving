import dataclasses
import tempfile
import time
import unittest
from pathlib import Path

from gpu_support import HAVE_CUDA, ROOT, requires_cuda

if HAVE_CUDA:
    from adaptive_inference_serving.config import load_run_config
    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.serving.policies import PolicyConfig
    from adaptive_inference_serving.serving.service import InferenceService
    from adaptive_inference_serving.types import InputSpec, Request, TrafficClass


@requires_cuda
class RealWorkerRestartTest(unittest.TestCase):
    """Run only under an rlock claim: it loads every model on the GPU twice (the worker and its replacement)."""

    def test_a_killed_cuda_worker_is_replaced_on_the_same_gpu_and_serves_again(self):
        cfg = dataclasses.replace(load_run_config(ROOT / "configs/local_resident.toml"), worker_restart_max=1,
                                  worker_restart_backoff_ms=100.0)
        reg = ModelRegistry.load(ROOT / "configs/models.toml")
        out = Path(tempfile.mkdtemp()) / "run"
        out.mkdir()
        svc = InferenceService(cfg, reg, PolicyConfig("uncontrolled"), out, "restart-gpu", "torch", output_mode="digest")
        svc.start()
        try:
            (uuid,) = svc.devices
            victim = svc.sup.workers[0]
            victim.process.kill()
            end = time.monotonic() + 180  # a CUDA worker reloads and warms its models: seconds, not milliseconds
            while time.monotonic() < end:
                st = svc.status()
                if st["stats"]["worker_restarts"] == 1 and st["devices"][uuid]["healthy"]:
                    break
                time.sleep(0.2)
            else:
                self.fail(f"worker did not come back: {svc.status()}")
            spec = reg.get_spec("mobilenet_v3_large")
            req = Request("restart-gpu", "after", spec.key, TrafficClass.CRITICAL,
                          InputSpec("fixture", (2, *spec.supported_shapes[0]), spec.input_dtype, "img", 3), 2,
                          svc.now_ns(), svc.now_ns(), None)
            self.assertEqual(svc.submit_request(req).result(60).status, "succeeded")
            new = svc.sup.workers[len(svc.sup.workers) - 1]
            self.assertEqual((new.device_uuid, new.generation), (victim.device_uuid, victim.generation + 1))
            self.assertEqual(new.ready_info["residency"], victim.ready_info["residency"])  # same weights reloaded
        finally:
            svc.finish(5.0)


if __name__ == "__main__":
    unittest.main()
