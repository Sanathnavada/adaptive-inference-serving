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

## Held-out result

Method as planned above: seeds 13000 to 13004, identical arrivals per seed across policies, one run at a time under an
`rlock` timing claim, the v1 and v2 rules both on the v2 profile store so only queue-awareness differs. Two runs were
added after the first held-out numbers were seen and are not pre-registered: a static gate with background batch 2
(matched background work) and the critical stream alone (the floor, `configs/scenarios/p4_units2_critical_only.toml`,
the same seeded critical arrivals). Raw runs are in `~/archives/gpulab/p4v2_eval_2026-12-25`; `scripts/reports/p4v2_report.py`
recomputes the table.

Critical miss percent, median with min to max over seeds, and background samples per second:

| Mode | Policy | Critical miss % | Background samples/s |
|---|---|---|---|
| streams | floor, no background work | 3.6 (2.7 to 5.1) | 0 |
| streams | gate, background batch 4 | 10.9 (5.6 to 13.3) | 109.0 |
| streams | gate, background batch 2 | 4.3 (2.8 to 7.4) | 87.3 |
| streams | interference v1 | 24.1 (22.4 to 25.2) | 115.4 |
| streams | interference v2, budget 0.05 | 7.7 (5.2 to 12.5) | 90.1 |
| contexts | floor, no background work | 4.6 (1.1 to 5.2) | 0 |
| contexts | gate, background batch 4 | 8.9 (7.0 to 11.8) | 110.6 |
| contexts | gate, background batch 2 | 5.8 (3.3 to 6.7) | 87.2 |
| contexts | interference v1 (4 of 5 seeds) | 33.8 (32.4 to 35.2) | 118.0 |
| contexts | interference v2, budget 0.20 | 19.8 (15.0 to 21.0) | 111.6 |

Findings:
1. **The queue-aware rule fixes most of v1's problem but does not beat a static gate at matched background work.** In
   streams it cuts misses from 24.1% to 7.7%, but the gate with background batch 2 keeps about the same background rate
   (87 against 90) with 4.3% misses, lower in 4 of 5 seeds. In contexts the rule misses 19.8% against 8.9% for the gate
   with batch 4 at the same background rate (111.6 against 110.6), higher in all 5 seeds.
2. **A background batch of 2 comes close to the floor.** The gate with batch 2 misses 4.3% (streams) and 5.8% (contexts)
   against floors of 3.6% and 4.6%; in streams it is above the floor on 4 of 5 seeds, by up to 4 points. What remains is
   mostly critical requests queuing behind the critical model's own batches, which no background policy removes. The
   price is about 20% less background work than batch 4.
3. **The rule loses by starting background work beside active critical work.** In streams 98% of its background batches
   had size 2, the control's size, yet it missed 7.7% against 4.3%; in contexts 96% had size 4, the gate's size, with
   19.8% against 8.9%. About 450 (streams) and 750 (contexts) background batches were started next to critical work.
   They bought 1 to 3% more background throughput and cost 3 to 11 points of misses. Same batch size on both sides, so
   the difference is the co-run starts (observed); that they delay the critical queue is the inferred mechanism.
4. **The budget rarely bound in streams.** Of 5571 background dispatches, 3500 were idle admissions whose exposure was
   over the budget at every profiled size and went through under `when_exposed = admit`. `hold` was never calibrated and
   would starve background work, so the budget tunes only the co-run decisions.
5. **v1 is worse on the v2 store in contexts** (33.8%) than on the first store and seeds (25.2%), so the v1 figure here
   is not comparable with `p4_evaluation.md`; the store gained smaller background sizes the worst-case rule handles
   poorly. It is kept as the v1 reference for the v2 comparison only.

Data quality and corrections. Runs rejected by the generator-lag gate (p99 lag 3.9 to 5.0 ms against 2.5 ms; normal runs
sit near 0.1 ms) were re-run on the same seeds and the rejected directories are kept as `.attempt-*`: contexts v2 seed
13004 and streams floor seeds 13000 and 13001 (the streams floor was then re-run whole, 5 of 5, at the P5.0 commit). Contexts v1 seed
13002 was rejected twice and is left out (4 of 5). One streams control run (seed 13003) slowed 2.3 times partway through
(no other run exceeded 1.3), was set aside as `.attempt-1-suspect-midrun-slowdown` and re-run; the GPU telemetry under
WSL2 returns no clocks or temperature, so throttling cannot be excluded. Two of my own mistakes were caught late and
fixed: the first contexts held-out suite pointed at the streams config, so those runs were in the wrong mode and are
kept as `p4v2_eval_contexts.WRONG-streams-config`; the first contexts batch 2 control ran with batch 4
(`.WRONG-cap-4`). Suites can now declare `expect_mode` and `expect_background_max_samples` and fail to load when the
config disagrees. Some timed runs overlapped small unclaimed work from other sessions (a download, a client); the lag
gate rejects the visible cases, milder noise stays.

Limits. One scenario (smooth Poisson critical traffic at one load, one deadline) on one GPU; real critical traffic is
burstier, which raises the floor and makes co-run starts riskier. The batch 2 control was chosen after seeing held-out
numbers, so the final campaign must pick its static cap on calibration seeds. Calibration used 3 seeds, so the budget
choice is noisy. Profiles describe this device only.

Consequence: P4 acceptance is met (real profiles, decisions use them, held-out comparisons, fallback; no requirement to
beat the baseline). The `interference` policy stays supported and configurable, but the baseline to beat in P5 is the
strict gate with a small calibrated background cap, and co-run admission becomes an explicit, separately measured
control (ADR 005). Where the original claim should hold, as a hypothesis not tested here: a device with spare compute
beside a critical batch (a larger GPU, MPS or SM reservation), or critical batches that are short against their
deadline, would make co-run starts cheap; on this GPU a critical batch takes about 21 ms of a 50 ms deadline and fills
the device.

