import dataclasses
import tempfile
import unittest
from pathlib import Path

from gpu_support import HAVE_CUDA, ROOT, decode, make_batch, requires_cuda

if HAVE_CUDA:
    import torch

    from adaptive_inference_serving.config import load_run_config
    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.runtime.torch_backend import TorchBackend
    from adaptive_inference_serving.serving.policies import PolicyConfig
    from adaptive_inference_serving.serving.service import InferenceService
    from adaptive_inference_serving.types import InputSpec, Request, SlotKey, TrafficClass


def _poll(be, handle):
    import time

    end = time.monotonic() + 30
    while (c := be.poll(handle)) is None:
        assert time.monotonic() < end, "batch did not complete"
    return c


@requires_cuda
class StreamPriorityTest(unittest.TestCase):
    def test_prioritized_streams_give_the_same_outputs_for_both_classes_on_one_slot(self):
        reg = ModelRegistry.load(ROOT / "configs/models.toml")
        spec = reg.get_spec("mobilenet_v3_large")
        be = TorchBackend(output_mode="tensor")
        be.prepare(0, (0,), 1, {"critical": -1, "background": 0})
        try:
            be.load(spec)
            be.warm(spec.key, [2])
            slot = SlotKey(be.device_uuid, 1, 0)
            outs = []
            for i, cls in enumerate(("critical", "background", "critical")):  # one slot switches streams between batches
                h = be.submit(make_batch(reg, spec.id, 2, [7], i, slot, traffic_class=cls), 0)
                outs.append(decode(_poll(be, h).results[0]))
            self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))
            self.assertEqual(be.stream_priorities, {"critical": -1, "background": 0})
        finally:
            be.close()

    def test_out_of_range_priority_is_refused_with_the_device_range(self):
        be = TorchBackend()
        with self.assertRaisesRegex(RuntimeError, r"outside this device's range"):
            be.prepare(0, (0,), 1, {"critical": -99})


@requires_cuda
class ContextsServiceTest(unittest.TestCase):
    def test_contexts_service_runs_every_model_in_its_own_process_and_serves_requests(self):
        # Host fixtures (not resident) so the input-copy path runs in each worker process as well.
        cfg = dataclasses.replace(load_run_config(ROOT / "configs/local_contexts.toml"), fixture_mode="host")
        reg = ModelRegistry.load(ROOT / "configs/models.toml")
        out = Path(tempfile.mkdtemp()) / "run"
        out.mkdir()
        svc = InferenceService(cfg, reg, PolicyConfig("uncontrolled"), out, "ctx-gpu", "torch", output_mode="tensor")
        svc.start()
        try:
            (info,) = svc.devices.values()
            self.assertEqual((info["mode"], info["workers"]), ("contexts", 3))
            handles = []
            for i, model_id in enumerate(("mobilenet_v3_large", "resnet50", "encoder6")):
                spec = reg.get_spec(model_id)
                shape = (1, *spec.supported_shapes[0])
                req = Request("ctx-gpu", f"r{i}", spec.key, TrafficClass.CRITICAL,
                              InputSpec("fixture", shape, spec.input_dtype, "img", 3), 1, svc.now_ns(), svc.now_ns(), None)
                handles.append(svc.submit_request(req))
            results = [h.result(60) for h in handles]
            self.assertEqual([r.status for r in results], ["succeeded"] * 3)
            status = svc.status()
            (dev,) = status["devices"].values()
            self.assertEqual((dev["slots"], dev["healthy"]), (3, True))
        finally:
            svc.finish(5.0)


if __name__ == "__main__":
    unittest.main()
