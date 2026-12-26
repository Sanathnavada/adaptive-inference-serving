# Archived experiment against the contexts runner, same arrivals

Question: the archived protect experiment reported 20.3% gated misses at 15 req/s; the new `contexts` runner got 15.6%.
Is the runner genuinely better, or is the difference noise or measurement? Method: the archived `bench.py`, `protect.py`
and `analyze_protect.py` were copied (originals untouched) and run beside `experiments/contexts/runner.py` in one GPU
session, same models, same 30 s window, same critical arrival times (the runner drew them with the archived
`random.Random(seed)` generator through `--legacy-seed`), seeds 15000 to 15002, run order shuffled per seed. Raw data and the
copied code are in `~/archives/gpulab/prior_vs_runner_2026-12-24`; driver `scripts/campaigns/run_prior_comparison.py`.

| Condition | Archived code, miss % (3 seeds) | Runner, miss % (3 seeds) |
|---|---|---|
| critical alone | 5.8 (3.9 to 8.1) | 1.1 (0.2 to 2.2) |
| shared | 60.2 (58.6 to 61.5) | 57.6 (56.5 to 59.4) |
| gated | 17.9 (16.9 to 19.3) | 16.1 (12.9 to 20.5) |

Findings:
1. **Same method, same behavior.** Both gates use the same rule (pause background when a critical request has arrived and
   is unfinished, 0.5 ms poll, no hold). With identical arrivals the gated ranges overlap (16.9 to 19.3 against 12.9 to
   20.5), shared is within 3 points, and background throughput matches (about 16 against 16.3 iterations/s). The runner
   is not shown to be better at gating; the earlier 20.3 against 15.6 compared different arrival draws and a 20 s against a
   30 s window.
2. **The archived code overstates misses through wall-clock steps.** It times with `time.time()`. This WSL2 clock steps
   forward about 0.8 s every 32 s (measured: three steps of 879, 849 and 817 ms in 100 s of sampling against the
   monotonic clock). A step during a request inflates its measured execution to about 850 ms while the CUDA-event time stays
   normal (for example 856 ms wall against 16.5 ms in `gpu_ms`). Large queue waits of 0.3 to 1.7 s at the start of two archived critical-alone runs are probably the same effect (inferred, not isolated). The
   archived critical-alone runs, which should be near 1%, show 3.9 to 8.1% from this; execution stalls of 830 to 950 ms appear in 5 of
   9 archived runs and in none of the runner's 9. The archived 20.3% therefore contains a few points of timer artifact, and
   the true gated value on this setup is closer to 16 to 18%.
3. **The runner uses the monotonic clock** (design rule: integer ns, never wall clock for durations), which is not affected.
   This confirms that rule with evidence.
4. Thermal and power limiting (SM clock 1590 to 1640 MHz with background against 1665 to 1700 alone, per the archived GPU
   logs) is a real difference between conditions and is identical for both codes.

Consequence: the archived numbers stay as the historical reference with this caveat; new evidence uses the monotonic
runner. The run-to-run spread (about 4 to 8 points across seeds at 3 repetitions) is larger than the 1.8-point gap between
the two means, so no claim of "better" is made.
