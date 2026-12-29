"""Mechanism probe for staged background execution (ADR 007): how long does a critical batch take when it arrives while a
background batch is running, with and without staging and a hold? One device, two slots, no scheduler: the backend is driven
directly, so the numbers isolate what staging changes. Usage: probe.py [--trials N] [--seed S] [--out FILE.json]"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.runtime.stages import StagingSpec
from adaptive_inference_serving.runtime.torch_backend import TorchBackend
from adaptive_inference_serving.types import Batch, InputSpec, Request, SlotKey, TrafficClass

ROOT = Path(__file__).resolve().parents[2]
NOW = time.monotonic_ns


def make_batch(reg, model_id, samples, traffic_class, slot, batch_no):
    spec = reg.get_spec(model_id)
    r = Request("probe", f"{model_id}-{batch_no}", spec.key, TrafficClass(traffic_class),
                InputSpec("fixture", (samples, *spec.supported_shapes[0]), spec.input_dtype, "f", batch_no), samples, 0, 0, None)
    return Batch(f"b{batch_no}", f"d{batch_no}", spec.key, tuple(spec.supported_shapes[0]), (r,), ((0, samples),), samples,
                 slot, None, 0)


def drive(be, handles, until, done=None):
    """Poll and advance every handle not yet in `done` until `until(done)` is true; `done` maps handle index to (completion, ns)."""
    done = {} if done is None else done
    while not until(done):
        for i, h in enumerate(handles):
            if i in done:
                continue
            be.advance(h)
            c = be.poll(h)
            if c is not None:
                done[i] = (c, NOW())
        time.sleep(0.0002)
    return done


def trial(be, reg, rng, held, batch_no, staged):
    be.set_hold(False)
    slot_b, slot_c = SlotKey(be.device_uuid, 1, 0), SlotKey(be.device_uuid, 1, 1)
    bg = be.submit(make_batch(reg, "resnet50", 8, "background", slot_b, batch_no), 0)
    t_bg = NOW()
    wait_s = rng.uniform(0.003, 0.040)
    t_end = time.monotonic() + wait_s
    while time.monotonic() < t_end:  # the background batch is running; it advances on its own
        be.advance(bg)
        time.sleep(0.0002)
    if held:
        be.set_hold(True)
    t_c = NOW()
    crit = be.submit(make_batch(reg, "mobilenet_v3_large", 16, "critical", slot_c, batch_no + 1), 1)
    done = drive(be, [bg, crit], lambda d: 1 in d)
    crit_ms = (done[1][1] - t_c) / 1e6
    be.set_hold(False)
    done = drive(be, [bg, crit], lambda d: 0 in d, done)
    bg_ms = (done[0][1] - t_bg) / 1e6
    return crit_ms, bg_ms


def solo(be, reg, model_id, samples, traffic_class, n, batch_no):
    out = []
    for i in range(n):
        slot = SlotKey(be.device_uuid, 1, 0)
        t0 = NOW()
        h = be.submit(make_batch(reg, model_id, samples, traffic_class, slot, batch_no + i), 0)
        drive(be, [h], lambda d: 0 in d)
        out.append((NOW() - t0) / 1e6)
    return out


def summarize(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median": round(statistics.median(xs), 2), "p90": round(xs[int(0.9 * (len(xs) - 1))], 2),
            "max": round(xs[-1], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=19900)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    reg = ModelRegistry.load(ROOT / "configs/models.toml")
    result = {"trials": args.trials, "seed": args.seed, "variants": {}}
    variants = (("unstaged", None, False), ("staged_lookahead0", 0, True), ("staged_lookahead1", 1, True),
                ("staged_lookahead1_no_hold", 1, False))
    for name, lookahead, held in variants:
        be = TorchBackend(fixture_mode="resident", output_mode="digest")
        staging = None if lookahead is None else StagingSpec(4, lookahead, 1000.0, ("background",))
        be.prepare(0, (0, 1), staging=staging)
        for m in ("resnet50", "mobilenet_v3_large"):
            spec = reg.get_spec(m)
            be.load(spec)
            be.warm(spec.key, [1, 8, 16] if m == "mobilenet_v3_large" else [1, 8])
        rng = random.Random(args.seed)
        for k in range(5):  # burn-in, not recorded
            trial(be, reg, rng, held, 100 + 2 * k, staging is not None)
        crit, bg = [], []
        for k in range(args.trials):
            c, b = trial(be, reg, rng, held, 1000 + 2 * k, staging is not None)
            crit.append(c)
            bg.append(b)
        bg_solo = solo(be, reg, "resnet50", 8, "background", 20, 5000)
        crit_solo = solo(be, reg, "mobilenet_v3_large", 16, "critical", 20, 6000)
        result["variants"][name] = {"critical_latency_ms": summarize(crit), "background_total_ms": summarize(bg),
                                    "background_alone_ms": summarize(bg_solo), "critical_alone_ms": summarize(crit_solo)}
        be.close()
        print(name, json.dumps(result["variants"][name]), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
