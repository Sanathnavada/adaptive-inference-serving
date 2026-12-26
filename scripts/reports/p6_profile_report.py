"""Summarises profile stores: solo service time per model and size, and the slowdown of each victim next to each partner (pair service p50 over solo
service p50, same mode), per mode. Compares several stores side by side so two cards, or a card and the laptop, can be read together.

Usage: python scripts/reports/p6_profile_report.py LABEL=path/to/profile.json [LABEL=...]"""

import json
import statistics
import sys


def load(path):
    d = json.load(open(path))
    recs = d["records"]
    solo = {}
    pairs = []
    for r in recs:
        k = r["key"]
        if k["partner"] is None:
            solo[(k["mode"], k["victim"], k["victim_samples"])] = r
    for r in recs:
        k = r["key"]
        if k["partner"] is None:
            continue
        s = solo.get((k["mode"], k["victim"], k["victim_samples"]))
        if s is None:
            continue
        pairs.append((k["mode"], k["victim"], k["victim_samples"], k["partner"], k["partner_samples"],
                      r["service_p50_ns"] / s["service_p50_ns"], r["median_overlap_fraction"], r["confidence"]))
    return d["fingerprint"], solo, pairs


def main(args):
    stores = {}
    for a in args:
        label, path = a.split("=", 1)
        stores[label] = load(path)
    for label, (fp, solo, pairs) in stores.items():
        print(f"== {label}: {fp['name']}, driver {fp['driver_version']}, torch {fp['torch_version']}, {len(solo)} solo cells, {len(pairs)} pair cells")
        for mode in sorted({m for m, *_ in pairs}):
            sl = [p[5] for p in pairs if p[0] == mode]
            ov = [p[6] for p in pairs if p[0] == mode]
            low = sum(1 for p in pairs if p[0] == mode and p[7] != "high")
            print(f"   {mode}: victim slowdown median {statistics.median(sl):.2f}x, min {min(sl):.2f}x, max {max(sl):.2f}x; median overlap fraction {statistics.median(ov):.2f}; non-high confidence cells {low}")
        print("   solo service p50 ms (mode, model, samples):")
        for (mode, model, n), r in sorted(solo.items()):
            if mode == "streams":
                print(f"     {model} x{n}: {r['service_p50_ns'] / 1e6:.2f} ms, {r['samples_per_s']:.0f} samples/s")
    if len(stores) >= 2:
        labels = list(stores)
        a, b = stores[labels[0]], stores[labels[1]]
        ka = {(p[0], p[1], p[2], p[3], p[4]): p[5] for p in a[2]}
        diffs = [abs(ka[(p[0], p[1], p[2], p[3], p[4])] - p[5]) / ka[(p[0], p[1], p[2], p[3], p[4])] for p in b[2] if (p[0], p[1], p[2], p[3], p[4]) in ka]
        if diffs:
            print(f"== slowdown agreement {labels[0]} vs {labels[1]} over {len(diffs)} shared pair cells: median difference {statistics.median(diffs) * 100:.1f}%, largest {max(diffs) * 100:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
