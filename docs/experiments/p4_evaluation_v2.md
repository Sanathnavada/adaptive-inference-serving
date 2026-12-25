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
