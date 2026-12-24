"""Shared helpers for the CUDA learning experiments. Each script prints one JSON document: environment,
configuration, raw repeat timings and derived numbers, so a result can be audited without rerunning."""

import json
import platform
import statistics
import subprocess
import sys
import time

import torch


def environment() -> dict:
    p = torch.cuda.get_device_properties(0)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "device": p.name, "sm_count": p.multi_processor_count,
            "capability": f"{p.major}.{p.minor}", "total_mem_mib": p.total_memory >> 20, "python": platform.python_version(),
            "gpu_state_at_start": smi}


def timed(fn, warmup: int = 5, reps: int = 15) -> list[float]:
    """Wall time per call in ms, with a full device sync around each call. Experiments only: the serving hot
    path never syncs the device."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def summary(xs: list[float]) -> dict:
    s = sorted(xs)
    return {"n": len(xs), "median_ms": statistics.median(xs), "min_ms": s[0], "max_ms": s[-1]}


def emit(name: str, config: dict, results: dict) -> None:
    json.dump({"experiment": name, "environment": environment(), "config": config, "results": results},
              sys.stdout, indent=2, sort_keys=True)
    print()
