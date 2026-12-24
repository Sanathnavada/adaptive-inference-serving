"""CPU launch cost vs GPU duration for tiny kernels, and what a CUDA graph changes.

`host_ms` is how long the CPU spends issuing the work; `total_ms` is until the GPU finishes. When host_ms is
close to total_ms the GPU is waiting on the CPU, so more streams cannot help."""

import time

import torch

from common import emit, summary


def measure(fn, reps=15):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    host, total = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        host.append((t1 - t0) * 1e3)
        total.append((t2 - t0) * 1e3)
    return {"host": summary(host), "total": summary(total)}


if __name__ == "__main__":
    x = torch.randn(64, 64, device="cuda")
    n_ops = 1000

    def tiny():
        y = x
        for _ in range(n_ops):
            y = y + 1.0
        return y

    res = {"tiny_adds_eager": {"n_ops": n_ops, **measure(tiny)}}
    big = torch.randn(1 << 22, device="cuda")
    res["one_large_add_eager"] = measure(lambda: big + 1.0)
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                tiny()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            out = tiny()
        eager = tiny()
        g.replay()
        torch.cuda.synchronize()
        res["tiny_adds_graph_replay"] = {"n_ops": n_ops, **measure(g.replay),
                                          "max_abs_diff_vs_eager": (out - eager).abs().max().item()}
    except Exception as exc:  # noqa: BLE001 - graphs are optional and labelled unsupported, never assumed
        res["tiny_adds_graph_replay"] = {"status": "unsupported_or_failed", "error": f"{type(exc).__name__}: {exc}"}
    emit("launch_overhead", {"warmup": 5, "reps": 15}, res)
