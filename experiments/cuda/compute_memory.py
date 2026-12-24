"""Compute-bound vs bandwidth-bound work. Elementwise add moves 3 tensors of bytes for ~1 FLOP per element,
so its rate is limited by memory traffic. A square matmul does 2*n^3 FLOPs on 3*n^2 elements, so it is
limited by arithmetic. Reported rates are achieved application throughput, not hardware peaks."""

import torch

from common import emit, summary, timed


def elementwise(mib: int) -> dict:
    n = (mib << 20) // 4
    a, b, c = (torch.randn(n, device="cuda") for _ in range(3))
    t = summary(timed(lambda: torch.add(a, b, out=c), reps=30))
    t["gb_per_s_moved"] = (3 * n * 4 / 1e9) / (t["median_ms"] / 1e3)  # read a, read b, write c
    return t


def matmul(n: int) -> dict:
    a, b = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
    t = summary(timed(lambda: a @ b, reps=20))
    t["tflops"] = (2 * n**3 / 1e12) / (t["median_ms"] / 1e3)
    return t


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    res = {"elementwise": {f"{m}MiB": elementwise(m) for m in (1, 16, 128)},
           "matmul_fp32": {f"n{n}": matmul(n) for n in (256, 1024, 2048)}}
    emit("compute_memory", {"dtype": "float32", "tf32": False}, res)
