# P4 v2: queue-aware interference rule (GTX 1650, WSL2)

Plan, fixed before any v2 run (the result follows below once the runs exist).

Why: the v1 rule admitted background work from one critical batch's pair service time only, and lost to a static gate
with background batch 4 (`docs/experiments/p4_evaluation.md`). The mechanism it missed is textbook queueing: a request
that arrives while a batch is running waits for the rest of it, and a co-running background batch lengthens that batch.
No published system gives a ready rule for this setup (USHER, iGniter, Roomie and Strait model interference but target
other workloads; Clockwork avoids co-running altogether), so only this device's constants are measured.

Rule: admit and cap a background batch of k samples only while `rate * window` stays within `miss_budget`, where
`window = service_co + service_next - (deadline - margin)` after a critical batch starts, `service_co` is the measured
pair p95 plus controller overhead, `service_next` is the solo p95 plus overhead (or `service_co` when the background
batch outlasts the critical one), and `rate` is the critical arrival rate measured over a 10 s window
(`serving/estimates.py: queue_exposure`, `serving/interference.py`). Until 8 arrivals are seen the worst-case rule applies
and each decision says so.

Steps and decision rules:
1. Profile ResNet-50 batches of 1 and 2 and MobileNet 16 (`configs/profiles/local_quantum.toml`) into a copy of the
   campaign, so the cap can choose sizes below 4. Store: `~/archives/gpulab/profile_local_v2_2026-12-25`.
2. Calibrate `miss_budget` in {0.05, 0.10, 0.20} per mode on seeds 12000 to 12002 (`configs/suites/p4v2_calib_*.toml`).
   Choose the budget with the lowest median critical miss among those whose median background throughput is at least
   97% of the static gate with background batch 4 on the same seeds; if none qualifies, the lowest miss overall.
3. Held-out comparison on new seeds 13000 to 13004: v1 interference, v2 at the chosen budget and the tuned static gate,
   per mode, one run at a time. Report per-seed results, medians with min to max, and the same queue split as v1. A
   result where v2 still loses to the gate is reported as such.

## Profile and calibration result

The profile of ResNet-50 batches of 1 and 2 finished with 30 of 30 runs complete and every record high confidence. A
batch of 1 or 2 slows the critical MobileNet batch less than a batch of 4 did (pair p95 about 22 to 32 ms against a 50 ms
deadline), so the cap has real choices below 4.

Calibration on seeds 12000 to 12002, median over seeds. The reference is the static gate with background batch 4 on the
same seeds (streams: critical miss 11.1%, background 110.0 samples/s; contexts: 11.8%, 108.2 samples/s).

| mode | budget | critical miss % | background samples/s | at least 97% of gate background |
|---|---|---|---|---|
| streams | 0.05 | 5.6 | 86.4 | no |
| streams | 0.10 | 19.6 | 90.8 | no |
| streams | 0.20 | 17.6 | 91.1 | no |
| contexts | 0.05 | 6.5 | 83.4 | no |
| contexts | 0.10 | 14.9 | 88.7 | no |
| contexts | 0.20 | 19.9 | 109.0 | yes |

By the rule above: streams has no qualifying budget, so the lowest miss overall wins, 0.05. Contexts has one qualifying
budget, 0.20, so it is chosen even though its miss is above the gate's. The chosen streams budget keeps only 79% of the
gate's background rate, so its lower miss is a different operating point, not a like-with-like win; the held-out report
states both numbers. Miss does not fall steadily as the budget tightens (streams 0.10 is worse than 0.20), which is within
the spread of 3 seeds and is not read as a trend.

Held-out suites: `configs/suites/p4v2_eval_{streams,contexts}.toml` (v1 and v2, both on the v2 profile store so only
queue-awareness differs) and `p4v2_eval_{streams,contexts}_bgcap4.toml` (gate), seeds 13000 to 13004.
