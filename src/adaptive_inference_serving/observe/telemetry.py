"""1 Hz GPU telemetry via nvidia-smi. Missing fields are recorded as null with a reason, never as zero."""

import json
import subprocess
import threading
import time
from pathlib import Path

FIELDS = ["clocks.sm", "power.draw", "temperature.gpu", "memory.used", "utilization.gpu",
          "clocks_throttle_reasons.active"]


class TelemetrySampler:
    def __init__(self, path: str | Path, interval_s: float = 1.0, origin_ns: int | None = None) -> None:
        self._path, self._interval = Path(path), interval_s
        self._origin = time.monotonic_ns() if origin_ns is None else origin_ns
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="telemetry", daemon=True)
        self.samples = 0

    def start(self) -> None:
        self._thread.start()

    def _sample(self) -> dict:
        t = time.monotonic_ns() - self._origin
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu=uuid,{','.join(FIELDS)}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5, check=True).stdout
            rows = []
            for line in out.strip().splitlines():
                vals = [v.strip() for v in line.split(",")]
                row = {"uuid": vals[0]}
                for name, v in zip(FIELDS, vals[1:]):
                    row[name] = None if v in {"[N/A]", "N/A", ""} else v
                rows.append(row)
            return {"t_ns": t, "gpus": rows, "error": None}
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail the run
            return {"t_ns": t, "gpus": [], "error": f"{type(exc).__name__}: {exc}"}

    def _run(self) -> None:
        with open(self._path, "w", encoding="utf-8") as f:
            while True:
                f.write(json.dumps(self._sample(), sort_keys=True) + "\n")
                f.flush()
                self.samples += 1
                if self._stop.wait(self._interval):
                    return

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(10)
