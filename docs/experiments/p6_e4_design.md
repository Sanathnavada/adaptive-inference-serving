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
(`adaptive-inference-serving serve`) has the same long-lived controller and needed its own decision, because its retention is bounded differently.

Serve mode. A long-lived server cannot defer full collections for ever: cyclic garbage would pile up with no end to the run. Practice matches this: teams that run Python web servers freeze startup objects and
raise young-generation thresholds, and the one that disabled collection outright (Instagram) hit libraries re-enabling it and memory growth, then moved to freezing before fork. Sources: [Close](https://making.close.com/posts/taming-the-python-gc/),
[Rippling](https://www.rippling.com/blog/the-garbage-collector-fights-back), [Instagram](https://instagram-engineering.com/dismissing-python-garbage-collection-at-instagram-4dca40b29172). Serve mode therefore keeps the
interpreter's thresholds, freezes what exists once the workers are ready, and runs a full collection from the scheduler thread when nothing is outstanding and `server.gc_idle_sweep_s` (default 30 s, 0 never) has passed
(`serving/gc_guard.py`, shared with `run_live`, which still defers full collections because a run is bounded). Serve mode drops finished ledger rows, so what a full collection scans is the startup heap, which is frozen,
plus the working set of outstanding requests. On a 300 000 object startup heap one full collection took 53 ms unfrozen and 0.2 ms frozen (CPU micro-measurement, one machine); 3200 requests through `adaptive-inference-serving serve`
on the fake backend gave a longest pause of 0.75 ms, and one idle sweep ran 30 s after the load stopped. The status endpoint reports the same fields as the run quality block. Not measured: a long serve run on real
GPUs, so the idle interval and the claim that retained memory stays flat over days are untested.

## Second scenario: phased load (written before its calibration)

The steady scenario cannot separate caps: the floor and all three caps missed 0.0% in calibration. A phased scenario is the case a controller is for
(`configs/scenarios/p6_dual_phased.toml`): critical MobileNetV3 at 60, 300 and 60 requests per second in total in 12 s phases, 80 ms deadline (busy phase about 71% of one card per card,
where one card alone misses under 1% of an 80 ms deadline, `p6_floor_r150`), the same ResNet-50 closed-loop background. Rules 1 to 5 above apply unchanged: calibration seeds 17200 and 17201
(floor 17300 to 17302), held-out seeds 18200 to 18204, the same six policies, the same selection script (`--scenario p6_dual_phased --seed-base 18200 --tag _phased`).
As in P5.3, a phased scenario only tests the controller if different phases want different caps; with one whole-run figure per run that is not visible here, so if the chosen cap
misses within the floor band the result is reported as a non-inferiority check, not a win. Phases are not scored separately in this comparison.

## Phased scenario replaced by a tighter one (decided after its calibration, before any held-out run)

Calibration of `p6_dual_phased` (80 ms) in streams mode: the critical stream alone and caps 4, 8 and 16 all missed 0.0% on every seed, so, like the steady scenario, it cannot separate
policies on safety; only background throughput differs (cap 8 about 1250 samples per second, cap 4 about 910, cap 16 about 790). Its held-out runs were not started (the chain was stopped
before them) and its calibration outputs are kept as evidence. `p6_dual_phased_tight` is the same load with a 60 ms deadline (`p6_floor_r150` put the critical-only floor under 1% at 71% load
for 60 to 70 ms); its streams floor measured 0.0% on seeds 17500 to 17502, so the floor is clean and a miss is attributable to background work. Calibration seeds 17400 and 17401, held-out
18400 to 18404, the same rules and selection script. If no cap misses anything in a mode's calibration, the chain stops before the held-out runs, because a scenario that cannot separate caps
is not worth held-out time; the owner then decides the scenario.

