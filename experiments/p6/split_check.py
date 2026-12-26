"""ADR 004 check: would splitting one ResNet-50 across two GPUs pay? Times, per batch size, the full forward on one GPU, the front half (stem to layer2) and
back half (layer3 to classifier) on their own, and the copy of the stage-boundary activation between the two GPUs. Split latency is front + copy + back;
two independent replicas give twice the throughput with no copy, so splitting only matters if split latency beats the full forward by a margin that covers
the lost throughput. Random seeded weights; performance only. Writes raw timings and the topology to --out.

Usage: python experiments/p6/split_check.py --src cuda:0 --dst cuda:1 --out docs/experiments/p6_split_check.json [--batches 8 16 32 64] [--reps 50]"""

import argparse
import json
import statistics
import subprocess
import time

import torch
import torchvision


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def timed(fn, device: str, reps: int, warmup: int = 10) -> dict:
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter_ns()
        fn()
        sync(device)
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    return {"p50_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples), "reps": reps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="cuda:0")
    ap.add_argument("--dst", default="cuda:1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--reps", type=int, default=50)
    args = ap.parse_args()
    torch.manual_seed(0)
    net = torchvision.models.resnet50(weights=None).eval()
    front = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2).to(args.src)
    back_dst = torch.nn.Sequential(net.layer3, net.layer4, net.avgpool, torch.nn.Flatten(), net.fc).to(args.dst)
    # The halves hold the modules of `net`, so a separate copy of the whole network is timed for the unsplit forward.
    full = torchvision.models.resnet50(weights=None).eval().to(args.src)
    peer = torch.cuda.can_device_access_peer(int(args.src.split(":")[1]), int(args.dst.split(":")[1])) if args.src.startswith("cuda") and args.dst.startswith("cuda") else None
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout if args.src.startswith("cuda") else ""
    rows = []
    with torch.inference_mode():
        for batch in args.batches:
            x = torch.randn(batch, 3, 224, 224, device=args.src)
            mid = front(x)
            t_full = timed(lambda: full(x), args.src, args.reps)
            t_front = timed(lambda: front(x), args.src, args.reps)
            t_copy = timed(lambda: mid.to(args.dst, non_blocking=False), args.dst, args.reps)
            mid_dst = mid.to(args.dst)
            t_back = timed(lambda: back_dst(mid_dst), args.dst, args.reps)
            split = t_front["p50_ms"] + t_copy["p50_ms"] + t_back["p50_ms"]
            rows.append({"batch": batch, "boundary_shape": list(mid.shape), "boundary_mib": mid.numel() * 4 / 2**20, "full": t_full, "front": t_front,
                         "copy": t_copy, "back": t_back, "split_latency_ms": split, "split_over_full": split / t_full["p50_ms"],
                         "copy_over_full": t_copy["p50_ms"] / t_full["p50_ms"]})
            print(f"batch {batch}: full {t_full['p50_ms']:.2f} ms, front {t_front['p50_ms']:.2f}, copy {t_copy['p50_ms']:.2f} ({mid.numel() * 4 / 2**20:.0f} MiB), "
                  f"back {t_back['p50_ms']:.2f}, split {split:.2f} ms ({split / t_full['p50_ms']:.2f} of full)", flush=True)
    json.dump({"src": args.src, "dst": args.dst, "peer_access": peer, "topology": topo, "torch": torch.__version__, "rows": rows},
              open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
