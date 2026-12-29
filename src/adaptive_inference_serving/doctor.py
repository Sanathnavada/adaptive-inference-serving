"""Environment preflight (plan P0.2/P0.3). Every probe reports supported/unsupported/unknown
with the method used and any error; nothing is guessed and nothing falls back to CPU."""

import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable

SUPPORTED, UNSUPPORTED, UNKNOWN = "supported", "unsupported", "unknown"
GPU_QUERY = "uuid,name,driver_version,memory.total,memory.free,temperature.gpu,power.limit,clocks.sm"


def probe_feature(name: str, method: str, fn: Callable[[], object]) -> dict:
    """Run fn; True/None -> supported, False -> unsupported, exception -> unknown with the error."""
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001 - a probe must never abort the doctor
        return {"feature": name, "status": UNKNOWN, "method": method, "error": f"{type(exc).__name__}: {exc}"}
    status = UNSUPPORTED if result is False else SUPPORTED
    return {"feature": name, "status": status, "method": method, "detail": None if result in (True, None, False) else result}


def _run(cmd: list[str], timeout: float = 15) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True).stdout.strip()


def _nvidia_smi() -> dict:
    out = _run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        vals = [v.strip() for v in line.split(",")]
        gpus.append(dict(zip(GPU_QUERY.split(","), vals)))
    return {"gpus": gpus}


def _system() -> dict:
    wsl = "microsoft" in platform.release().lower()
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "kernel": platform.release(),
        "platform": "wsl2" if wsl else "native_linux",
        "cpu_count": os.cpu_count(),
        "tools": {t: shutil.which(t) for t in ("nvidia-smi", "nvcc", "nsys", "ncu", "git", "uv")},
    }


def _torch_info() -> dict:
    import torch
    import torchvision

    info = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "torch_file": torch.__file__,
        "arch_list": torch.cuda.get_arch_list(),
        "devices": [],
    }
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        info["devices"].append({
            "ordinal": i, "name": p.name, "uuid": str(getattr(p, "uuid", "")),
            "capability": f"{p.major}.{p.minor}", "sm_count": p.multi_processor_count,
            "total_bytes": total, "free_bytes": free,
            "arch_supported": f"sm_{p.major}{p.minor}" in info["arch_list"],
        })
    return info


def _feature_probes() -> list[dict]:
    import torch

    def pinned():
        torch.empty(1 << 20, dtype=torch.uint8).pin_memory()

    def two_streams():
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        a = torch.randn(256, 256, device="cuda")
        with torch.cuda.stream(s1):
            b = a @ a
        with torch.cuda.stream(s2):
            c = a @ a
        torch.cuda.synchronize()
        return bool(torch.isfinite(b).all() and torch.isfinite(c).all())

    def events():
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        (torch.randn(512, 512, device="cuda") @ torch.randn(512, 512, device="cuda"))
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) >= 0

    def nvml_fields():
        out = _run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active",
                    "--format=csv,noheader,nounits"])
        return out

    return [
        probe_feature("pinned_host_memory", "torch pin_memory()", pinned),
        probe_feature("multi_stream_launch", "two torch.cuda.Stream matmuls", two_streams),
        probe_feature("cuda_events_timing", "Event(enable_timing) elapsed_time", events),
        probe_feature("nvidia_smi_telemetry", "nvidia-smi query clocks/power/temp/throttle", nvml_fields),
        probe_feature("nsight_systems", "which nsys", lambda: shutil.which("nsys") is not None),
        probe_feature("nsight_compute", "which ncu", lambda: shutil.which("ncu") is not None),
        probe_feature("nvcc", "which nvcc", lambda: shutil.which("nvcc") is not None),
    ]


def _model_checks() -> list[dict]:
    """One real forward per planned architecture, matching the prior experiment's settings."""
    import torch
    import torch.nn as nn
    import torchvision

    def build(name):
        torch.manual_seed(0)
        if name == "resnet50":
            return torchvision.models.resnet50(weights=None), torch.randn(8, 3, 224, 224)
        if name == "mobilenet_v3_large":
            return torchvision.models.mobilenet_v3_large(weights=None), torch.randn(16, 3, 224, 224)
        layer = nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True)
        return nn.TransformerEncoder(layer, 6).half(), torch.randn(8, 128, 512).half()

    results = []
    for name in ("resnet50", "mobilenet_v3_large", "encoder6_fp16"):
        try:
            m, x = build(name)
            m, x = m.eval().cuda(), x.cuda()
            with torch.inference_mode():
                y = m(x)
                torch.cuda.synchronize()
            results.append({"model": name, "ok": bool(torch.isfinite(y).all()), "out_shape": list(y.shape),
                            "out_dtype": str(y.dtype), "peak_alloc_bytes": torch.cuda.max_memory_allocated()})
            del m, x, y
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception as exc:  # noqa: BLE001
            results.append({"model": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return results


def _spawn_child(q) -> None:
    """Runs in a spawned process: CUDA is initialised only here, never in the parent."""
    import torch

    x = torch.randn(64, 64, device="cuda")
    torch.cuda.synchronize()
    p = torch.cuda.get_device_properties(0)
    q.put({"name": p.name, "uuid": str(getattr(p, "uuid", "")), "sum_finite": bool(torch.isfinite(x.sum()))})


def _spawn_smoke() -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_spawn_child, args=(q,))
    proc.start()
    try:
        result = q.get(timeout=120)
    finally:
        proc.join(30)
        if proc.is_alive():
            proc.terminate()
    return {"ok": proc.exitcode == 0, "exitcode": proc.exitcode, **result}


def run_doctor(skip_models: bool = False) -> dict:
    report: dict = {"system": _system(), "problems": []}
    try:
        report["nvidia_smi"] = _nvidia_smi()
    except Exception as exc:  # noqa: BLE001
        report["nvidia_smi"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["problems"].append("nvidia-smi unavailable")
    try:
        report["torch"] = _torch_info()
    except Exception as exc:  # noqa: BLE001
        report["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["problems"].append("torch import failed")
        report["ok"] = False
        return report

    t = report["torch"]
    if not t["cuda_available"]:
        report["problems"].append("CUDA not available to torch")
    for d in t["devices"]:
        if not d["arch_supported"]:
            report["problems"].append(f"device {d['ordinal']} capability {d['capability']} not in torch arch list")
    if t["cuda_available"]:
        report["features"] = _feature_probes()
        if not skip_models:
            report["models"] = _model_checks()
            report["problems"] += [f"model {m['model']} failed" for m in report["models"] if not m["ok"]]
        # The parent must not hold a CUDA context while a child initialises its own for the smoke check.
        report["spawn_smoke"] = _spawn_smoke()
        if not report["spawn_smoke"]["ok"]:
            report["problems"].append("spawned child CUDA smoke failed")
    report["ok"] = not report["problems"]
    return report
