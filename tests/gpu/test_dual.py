"""Two physical GPUs on one host (P6.2). Skipped, with a reason, unless CUDA reports at least two devices; the laptop has one,
so this file runs only on the rented dual-GPU host. It checks device identity, independent workers and identical weights."""

import subprocess
import time
import unittest

from gpu_support import ROOT

from adaptive_inference_serving.errors import WorkerStartError
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.runtime.supervisor import Supervisor
from adaptive_inference_serving.runtime.transport import COMPLETE, ERROR, EXECUTE
from adaptive_inference_serving.runtime.worker import WorkerProcessSpec
from adaptive_inference_serving.types import Batch, InputSpec, Request, SlotKey, TrafficClass

try:
    import torch

    TWO_GPUS = torch.cuda.is_available() and torch.cuda.device_count() >= 2
except Exception:  # noqa: BLE001
    TWO_GPUS = False

requires_two_gpus = unittest.skipUnless(TWO_GPUS, "fewer than two CUDA devices: dual-GPU tests skipped, not passed")
REG = ModelRegistry.load(ROOT / "configs/models.toml")


def uuids() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()
    return [line.split(",")[1].strip() for line in sorted(out, key=lambda x: int(x.split(",")[0]))]


def one_batch(bid, model, n, uuid, seed=1):
    spec = REG.get_spec(model)
    r = Request("t", f"{bid}-r", spec.key, TrafficClass.CRITICAL,
                InputSpec("fixture", (n, *spec.supported_shapes[0]), spec.input_dtype, "img", seed), n, 0, 0, None)
    return Batch(bid, "d", spec.key, tuple(spec.supported_shapes[0]), (r,), ((0, n),), n, SlotKey(uuid, 1, 0), None, 0)


def spec_for(index, expected):
    return WorkerProcessSpec(index, [REG.get_spec("resnet50")], {"resnet50": [2]}, slot_ids=(0,), backend="torch",
                             expected_uuid=expected, heartbeat_ms=200)


@requires_two_gpus
class DualGpuTest(unittest.TestCase):
    def setUp(self):
        self.sup = Supervisor()
        self.addCleanup(self.sup.stop_all, 20)

    def test_each_worker_reports_its_own_physical_gpu_and_the_same_weights(self):
        ids = uuids()
        handles = [self.sup.start(spec_for(i, ids[i])) for i in (0, 1)]
        for h in handles:
            self.sup.wait_ready(h, 180)
        self.assertNotEqual(handles[0].device_uuid, handles[1].device_uuid)
        for i, h in enumerate(handles):
            self.assertEqual(h.device_uuid.removeprefix("GPU-"), ids[i].removeprefix("GPU-"))
        self.assertEqual(handles[0].ready_info["residency"]["resnet50"], handles[1].ready_info["residency"]["resnet50"])

    def test_both_devices_run_a_batch_at_the_same_time(self):
        ids = uuids()
        handles = [self.sup.start(spec_for(i, ids[i])) for i in (0, 1)]
        for h in handles:
            self.sup.wait_ready(h, 180)
        for i, h in enumerate(handles):
            h.try_send(EXECUTE, f"b{i}", batch=one_batch(f"b{i}", "resnet50", 2, h.device_uuid), slot_id=0)
        done, end = {}, time.monotonic() + 60
        while len(done) < 2 and time.monotonic() < end:
            for h in handles:
                for m in h.poll_events():
                    self.assertNotEqual(m["kind"], ERROR, m)
                    if m["kind"] == COMPLETE:
                        done[m["batch_id"]] = h.device_uuid
            time.sleep(0.002)
        self.assertEqual(sorted(done), ["b0", "b1"])
        self.assertEqual(len(set(done.values())), 2)  # one batch finished on each physical device

    def test_a_worker_whose_index_resolves_to_the_other_gpu_stops_with_a_typed_error(self):
        ids = uuids()
        h = self.sup.start(spec_for(0, ids[1]))  # device index 0 but the other card's uuid
        with self.assertRaisesRegex(WorkerStartError, "device_mismatch"):
            self.sup.wait_ready(h, 180)


if __name__ == "__main__":
    unittest.main()
