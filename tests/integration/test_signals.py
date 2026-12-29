import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from adaptive_inference_serving.observe.validate import validate_run

ROOT = Path(__file__).resolve().parents[2]
LONG_SCENARIO = """
name = "long_fake"
duration_s = 120.0
warmup_s = 1.0
drain_timeout_s = 5.0
[[traffic]]
model_id = "mobilenet_v3_large"
traffic_class = "critical"
distribution = "poisson"
rate_per_s = 15.0
request_samples = 16
deadline_ms = 50.0
[[traffic]]
model_id = "resnet50"
traffic_class = "background"
distribution = "poisson"
rate_per_s = 12.0
request_samples = 8
"""


def children_of(pid: int) -> list[int]:
    out = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = Path(f"/proc/{entry}/stat").read_text()
            except OSError:
                continue
            if int(stat.rsplit(")", 1)[1].split()[1]) == pid:
                out.append(int(entry))
    return out


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is not a running worker
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class SignalShutdownTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.procs: list[subprocess.Popen] = []
        self.addCleanup(self._stop_started_runs)
        (self.tmp / "long.toml").write_text(LONG_SCENARIO)

    def _stop_started_runs(self) -> None:
        for proc in self.procs:  # only runs this test started; a failed test must not leave a 2 minute run behind
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

    def start(self, *extra: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-m", "adaptive_inference_serving.cli", "run", "--config", str(ROOT / "configs/fake.toml"),
                                 "--scenario", str(self.tmp / "long.toml"), "--policy", "static_gate", "--live",
                                 "--out", str(self.tmp / "run"), *extra], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.procs.append(proc)
        return proc

    def wait_for_arrivals(self, proc: subprocess.Popen, timeout_s: float = 60.0) -> list[int]:
        end = time.monotonic() + timeout_s
        events = self.tmp / "run/events.jsonl"
        while time.monotonic() < end:
            if proc.poll() is not None:  # read stderr only once the process has ended, or the read blocks
                self.fail(f"run ended early: {proc.stderr.read()}")
            if events.exists() and events.stat().st_size > 20_000 and children_of(proc.pid):
                return children_of(proc.pid)
            time.sleep(0.1)
        self.fail("run did not start producing events")

    def check_partial_run(self, proc: subprocess.Popen, workers: list[int], signame: str) -> None:
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 130, err)
        self.assertIn("partial", err)
        manifest = json.loads((self.tmp / "run/manifest.json").read_text())
        self.assertEqual(manifest["status"], "partial")
        self.assertIn(signame, manifest["invalidation_reason"])
        self.assertEqual(manifest["quality"]["interrupted_by"], signame)
        end = time.monotonic() + 10
        while any(alive(p) for p in workers) and time.monotonic() < end:
            time.sleep(0.1)
        self.assertFalse([p for p in workers if alive(p)], "worker processes survived the interrupt")
        problems = validate_run(self.tmp / "run")  # the journal is consistent; the only complaint is the partial status
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("partial", problems[0])

    def test_sigint_ends_the_run_cleanly_and_marks_it_partial(self):
        proc = self.start()
        workers = self.wait_for_arrivals(proc)
        proc.send_signal(signal.SIGINT)
        self.check_partial_run(proc, workers, "SIGINT")

    def test_sigterm_behaves_like_sigint(self):
        proc = self.start()
        workers = self.wait_for_arrivals(proc)
        proc.send_signal(signal.SIGTERM)
        self.check_partial_run(proc, workers, "SIGTERM")

    def test_http_run_can_be_interrupted_too(self):
        proc = self.start("--ingress", "http")
        workers = self.wait_for_arrivals(proc)
        proc.send_signal(signal.SIGINT)
        self.check_partial_run(proc, workers, "SIGINT")

    def test_signal_during_startup_abandons_the_run(self):
        proc = self.start()
        end = time.monotonic() + 30
        while not (self.tmp / "run/manifest.json").exists() and time.monotonic() < end:
            time.sleep(0.005)
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 130, err)
        status = json.loads((self.tmp / "run/manifest.json").read_text())["status"]
        self.assertIn(status, {"partial"})


class ServeShutdownTest(unittest.TestCase):
    def test_sigterm_stops_the_server_and_finalizes_its_manifest(self):
        tmp = Path(tempfile.mkdtemp())
        proc = subprocess.Popen([sys.executable, "-m", "adaptive_inference_serving.cli", "serve", "--config", str(ROOT / "configs/fake.toml"),
                                 "--out", str(tmp / "serve")], cwd=ROOT, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (proc.poll() is None and proc.kill(), proc.communicate()))
        manifest = tmp / "serve/manifest.json"
        end = time.monotonic() + 60
        while time.monotonic() < end and not (manifest.exists() and children_of(proc.pid)):
            self.assertIsNone(proc.poll())
            time.sleep(0.1)
        time.sleep(1.0)  # let the server finish starting before the signal
        workers = children_of(proc.pid)
        self.assertTrue(workers)
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=60)
        # uvicorn finishes its graceful shutdown, then re-raises the signal, so the exit status is -SIGTERM
        self.assertIn(proc.returncode, (0, -signal.SIGTERM))
        doc = json.loads(manifest.read_text())
        self.assertEqual(doc["status"], "complete")
        self.assertFalse([p for p in workers if alive(p)])


if __name__ == "__main__":
    unittest.main()
