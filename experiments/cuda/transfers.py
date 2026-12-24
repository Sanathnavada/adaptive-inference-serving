"""Pageable vs pinned host-to-device copies, and whether a copy overlaps compute on another stream."""

import torch

from common import emit, summary, timed


def bandwidth(mb: int, pinned: bool) -> dict:
    host = torch.empty(mb << 20, dtype=torch.uint8, pin_memory=pinned)
    dev = torch.empty_like(host, device="cuda")
    t = summary(timed(lambda: dev.copy_(host, non_blocking=pinned)))
    t["gb_per_s"] = (mb / 1024) / (t["median_ms"] / 1e3)
    return t


def overlap(mb: int = 64) -> dict:
    host = torch.empty(mb << 20, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty_like(host, device="cuda")
    a = torch.randn(2048, 2048, device="cuda")
    copy_s, comp_s = torch.cuda.Stream(), torch.cuda.Stream()

    def compute():
        for _ in range(6):
            a @ a

    def copy():
        dev.copy_(host, non_blocking=True)

    def serial():
        copy()
        compute()

    def concurrent():
        with torch.cuda.stream(copy_s):
            copy()
        with torch.cuda.stream(comp_s):
            compute()
        torch.cuda.current_stream().wait_stream(copy_s)
        torch.cuda.current_stream().wait_stream(comp_s)

    r = {k: summary(timed(f)) for k, f in (("copy_alone", copy), ("compute_alone", compute), ("serial", serial),
                                             ("concurrent", concurrent))}
    r["speedup_serial_over_concurrent"] = r["serial"]["median_ms"] / r["concurrent"]["median_ms"]
    return r


if __name__ == "__main__":
    res = {f"h2d_{mb}MiB_{'pinned' if p else 'pageable'}": bandwidth(mb, p) for mb in (4, 64) for p in (False, True)}
    res["copy_compute_overlap_64MiB"] = overlap()
    emit("transfers", {"warmup": 5, "reps": 15}, res)
