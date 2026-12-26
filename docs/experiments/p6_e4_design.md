# P6 E4 design and decision rules: routing and background control on two RTX 3090 (written before the calibration runs)

Question: with both cards holding every model, which routing and admission policy keeps the most deadlines while background work keeps progressing, and does
the adaptive controller beat a tuned fixed cap here as it did not on the GTX 1650 (ADR 006)? Same scheduler, queues, workers and trace for every policy.

**Scenario.** Critical MobileNetV3, 16-sample requests, Poisson 240 per second in total (120 per card if balanced, 57% of one card's service rate), deadline 50 ms
(the single-card floor at that load and deadline is about 0.4% on a 3090, `docs/experiments/p6_host_profiles.md` and the floor runs). Background: ResNet-50,
2-sample requests, closed loop, 8 outstanding. Config `configs/dual_large.toml` (streams) and `configs/dual_large_contexts.toml` (contexts), both with the card
identity check on the host. Floor: the same critical stream alone on both cards (`p6_dual_r240_d50_floor`), 3 calibration seeds.

**Rules fixed now, before the numbers.**
1. The baseline fixed cap per mode is chosen by the P5.3 rule (`scripts/reports/p5_3_report.py --floor`): among `controlled_gate` caps 4, 8 and 16 the one with
   the highest background throughput whose median miss ratio over the calibration seeds is at most the floor plus 2 points; if none qualifies, the lowest median miss.
2. Calibration seeds 17000 and 17001 (floor 17100 to 17102). Held-out seeds 18000 to 18004, five per cell, never used to choose a cap or a setting.
3. Held-out policies per mode: `round_robin`, `least_work`, `uncontrolled` (routing without background control), the chosen cap, and `adaptive` with
   `floor_miss_ratio` the measured floor rounded up to the next half point and `target_miss_ratio` 0.02, the miss ratio tolerated above the floor (the P5.3 setting).
4. Compare at matched background throughput with paired per-seed differences, per `scripts/reports/p5_3_report.py`; no p99 claims. A run invalid for generator lag or
   drift is re-run by the suite (up to 2).
5. The `interference` policy is not in this comparison: a profile store is bound to one card identity, so one profile cannot cover two cards (a gap, see the
   plan). It runs on one card, where the store is valid, in a later step.

Not claimed: anything about uneven demand or placement (E5), bursty traffic, or other models as the critical class.

## Harness finding made while calibrating (before any result was used)

The first calibration pass on the streams config lost 3 of 6 runs to the generator-lag gate (late arrivals 1.1% to 1.5% against a 1% limit; 8 to 31 ms p99 lag) and the gate was
hit most by the cap that generates the most background requests, so it would have biased the cap choice. Recording garbage-collection pauses in the controller process showed
full collections of 90 to 216 ms (4 to 6 per run) while the ledger held tens of thousands of rows. `run_live` now collects and freezes before the window, defers full collections
until the run ends and records `gc_pause_max_ms`, `gc_collections_by_generation` and `gc_full_collections_deferred` in the quality block. Same cap and seeds afterwards: p99 lag 0.0 ms,
no late arrival, longest pause 0.7 ms, both runs complete on the first try. The pre-fix outputs are kept (`e4_*.pre_gc_fix` on the host and in the archive) and are not used.

Consequences: earlier laptop results (P4, P5) ran without this setting; their runs passed the lag gate, so any stall was below it, but the pauses were not measured. The serve mode
(`gpulab serve`) has the same long-lived controller and is not changed here; it needs its own decision because its retention is bounded differently.

