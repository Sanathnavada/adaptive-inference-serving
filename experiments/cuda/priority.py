"""Does CUDA stream priority protect a latency-sensitive model from a saturating background model?

Critical: MobileNetV3 batch 16 on Poisson arrivals (15/s, 50 ms target). Background: ResNet-50 batch 8, closed loop,
a fixed number of batches always queued. Inputs are device resident, so this measures compute scheduling only (the
serving path adds copies). Conditions share one arrival trace and run in shuffled order per repetition:
  crit_only   critical alone (the achievable floor)
  bg_only     background alone (its throughput ceiling)
  equal       both streams default priority
  priority    critical stream high priority (-1), background default (0)
Priority is a block-scheduler preference, not preemption: a running block keeps its SM. Whether it helps here is
what this script measures."""

import argparse
import random
import time

import torch
import torchvision

from common import emit

torch.backends.cudnn.benchmark = False
DEADLINE_MS = 50.0


def build(name, batch):
    m = getattr(torchvision.models, name)().eval().cuda()
    torch.manual_seed(0)
    x = torch.randn(batch, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        for _ in range(3):
            m(x)
    torch.cuda.synchronize()
    return m, x


def arrivals(rate, duration, seed):
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            return out
        out.append(t)


def run_condition(cond, crit, bg, trace, duration, bg_depth):
    crit_prio = -1 if cond == "priority" else 0
    sc, sb = torch.cuda.Stream(priority=crit_prio), torch.cuda.Stream(priority=0)
    use_crit, use_bg = cond != "bg_only", cond != "crit_only"
    (cm, cx), (bm, bx) = crit, bg
    bg_inflight, crit_inflight, lat, bg_done = [], [], [], 0
    t0, nxt = time.perf_counter(), 0
    end = t0 + duration
    while True:
        now = time.perf_counter()
        if now >= end and not crit_inflight and not bg_inflight:
            break
        if now < end:
            while use_crit and nxt < len(trace) and t0 + trace[nxt] <= now:
                ev = torch.cuda.Event()
                with torch.cuda.stream(sc), torch.inference_mode():
                    cm(cx)
                    ev.record(sc)
                crit_inflight.append((t0 + trace[nxt], ev))
                nxt += 1
            while use_bg and len(bg_inflight) < bg_depth:
                ev = torch.cuda.Event()
                with torch.cuda.stream(sb), torch.inference_mode():
                    bm(bx)
                    ev.record(sb)
                bg_inflight.append(ev)
        while crit_inflight and crit_inflight[0][1].query():
            intended, _ = crit_inflight.pop(0)
            lat.append((time.perf_counter() - intended) * 1e3)
        while bg_inflight and bg_inflight[0].query():
            bg_inflight.pop(0)
            if time.perf_counter() <= end:
                bg_done += 1
        time.sleep(0.0002)
    lat.sort()
    q = lambda p: lat[min(len(lat) - 1, max(0, int(p * len(lat)) - 1))] if lat else None  # noqa: E731
    return {"critical_n": len(lat), "miss_rate": sum(x > DEADLINE_MS for x in lat) / len(lat) if lat else None,
            "p50_ms": q(0.5), "p95_ms": q(0.95), "p99_ms": q(0.99),
            "background_samples_per_s": bg_done * bx.shape[0] / duration}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rate", type=float, default=15.0)
    ap.add_argument("--bg-depth", type=int, default=2)
    a = ap.parse_args()
    crit, bg = build("mobilenet_v3_large", 16), build("resnet50", 8)
    conds = ["crit_only", "bg_only", "equal", "priority"]
    raw = {c: [] for c in conds}
    for rep in range(a.reps):
        trace = arrivals(a.rate, a.duration, 1000 + rep)
        order = conds[:]
        random.Random(rep).shuffle(order)
        run_condition("bg_only", crit, bg, [], 2.0, a.bg_depth)  # settle clocks before each block
        for c in order:
            r = run_condition(c, crit, bg, trace, a.duration, a.bg_depth)
            r["rep"] = rep
            raw[c].append(r)
            time.sleep(2.0)
    try:
        prio_range = torch.cuda.Stream.priority_range()
    except Exception as exc:  # noqa: BLE001
        prio_range = f"unavailable: {exc}"
    emit("priority", {"rate": a.rate, "duration_s": a.duration, "reps": a.reps, "bg_depth": a.bg_depth,
                      "deadline_ms": DEADLINE_MS, "priority_range": prio_range}, raw)


if __name__ == "__main__":
    main()
