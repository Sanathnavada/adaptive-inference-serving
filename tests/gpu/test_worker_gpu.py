import subprocess
import time
import unittest

from gpu_support import ROOT, requires_cuda

from adaptive_inference_serving.errors import WorkerStartError
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.runtime.supervisor import Supervisor
from adaptive_inference_serving.runtime.transport import COMPLETE, ERROR, EXECUTE
from adaptive_inference_serving.runtime.worker import WorkerProcessSpec
from adaptive_inference_serving.types import Batch, InputSpec, Request, SlotKey, TrafficClass

REG = ModelRegistry.load(ROOT / "configs/models.toml")


def batch(bid, model, n, uuid, slot, seed=1):
    spec = REG.get_spec(model)
    r = Request("t", f"{bid}-r", spec.key, TrafficClass.CRITICAL,
                InputSpec("fixture", (n, *spec.supported_shapes[0]), spec.input_dtype, "img", seed), n, 0, 0, None)
    return Batch(bid, "d", spec.key, tuple(spec.supported_shapes[0]), (r,), ((0, n),), n, SlotKey(uuid, 1, slot), None, 0)


@requires_cuda
class GpuWorkerTest(unittest.TestCase):
    def test_spawned_child_serves_two_slots_on_the_expected_device(self):
        smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True,
                             text=True, check=True).stdout.split()[0]
        sup = Supervisor()
        self.addCleanup(sup.stop_all, 20)
        spec = WorkerProcessSpec(0, [REG.get_spec("resnet50"), REG.get_spec("mobilenet_v3_large")],
                                 {"resnet50": [2], "mobilenet_v3_large": [2]}, slot_ids=(0, 1), backend="torch",
                                 expected_uuid=smi, heartbeat_ms=200)
        h = sup.start(spec)
        sup.wait_ready(h, 180)
        self.assertEqual(h.device_uuid.removeprefix("GPU-"), smi.removeprefix("GPU-"))
        self.assertEqual(len(h.ready_info["residency"]["resnet50"]), 64)  # weight hash reported by the child
        h.try_send(EXECUTE, "b1", batch=batch("b1", "resnet50", 2, h.device_uuid, 0), slot_id=0)
        h.try_send(EXECUTE, "b2", batch=batch("b2", "mobilenet_v3_large", 2, h.device_uuid, 1), slot_id=1)
        done, end = {}, time.monotonic() + 60
        while len(done) < 2 and time.monotonic() < end:
            for m in h.poll_events():
                self.assertNotEqual(m["kind"], ERROR, m)
                if m["kind"] == COMPLETE:
                    done[m["batch_id"]] = m["payload"]["completion"]
            time.sleep(0.002)
        self.assertEqual(set(done), {"b1", "b2"})
        for c in done.values():
            self.assertEqual(c.results[0].status, "succeeded")
            self.assertEqual(len(c.results[0].digest), 64)
            self.assertGreater(c.cuda_forward_ms, 0)

    def test_expected_uuid_mismatch_fails_startup(self):
        sup = Supervisor()
        self.addCleanup(sup.stop_all, 10)
        spec = WorkerProcessSpec(0, [REG.get_spec("mobilenet_v3_large")], {"mobilenet_v3_large": [1]}, slot_ids=(0,),
                                 backend="torch", expected_uuid="GPU-00000000-0000-0000-0000-000000000000")
        h = sup.start(spec)
        with self.assertRaisesRegex(WorkerStartError, "device_mismatch"):
            sup.wait_ready(h, 180)

    def test_infeasible_memory_plan_refuses_to_start(self):
        sup = Supervisor()
        self.addCleanup(sup.stop_all, 10)
        spec = WorkerProcessSpec(0, [REG.get_spec("resnet50")], {"resnet50": [8]}, slot_ids=(0, 1), backend="torch",
                                 reserve_fraction=0.99)  # leaves no room: the check must fail before READY
        h = sup.start(spec)
        with self.assertRaisesRegex(WorkerStartError, "memory_infeasible"):
            sup.wait_ready(h, 180)


if __name__ == "__main__":
    unittest.main()
