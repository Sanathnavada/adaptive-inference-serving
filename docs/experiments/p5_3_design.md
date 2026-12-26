# P5.3 design and decision rules (written before the calibration runs)

Question. Does the adaptive controller (P5.2) deliver more background work at the same critical miss rate than the best
fixed background cap, when the best cap changes over time? An honest "no" is a valid answer.

**Why calibrate before choosing scenarios.** P5.2 showed the top cap is safe at 120 ms and unsafe at 50 ms, so a scenario
only tests adaptation if the best fixed cap really differs between its phases. Which load and deadline pairs do that is
a measurement on this device, not a guess, so the first step is a grid on calibration seeds (14400 and up): caps 2, 4 and
8 under the strict gate on three steady scenarios (15/s at 80 ms, 30/s at 120 ms, 36/s at 150 ms) plus the critical-only
floor at 36/s. Streams mode only at first; contexts follows if the streams result is clean and time allows.

**Rules fixed now, before the numbers.**
1. Per scenario, the baseline fixed cap is the cap with the highest background throughput among those whose median miss
   ratio over the calibration seeds is at most the scenario's floor plus 2 points; if none qualifies, the cap with the
   lowest median miss. This is the rule from ADR 005 applied per scenario.
2. A phased scenario is useful for the comparison only if two phases have different baseline caps under rule 1. If the
   grid shows one cap wins everywhere, the finding is "a fixed cap is enough on this device and traffic" and the phased
   comparison is reported as a check of non-inferiority (adaptive near the best cap), not as a win.
3. Held-out seeds are 15000 and up, five per cell, never used to choose a cap, floor or controller setting. The
   controller's `floor_miss_ratio` is the P5.0 floor of the scenario's critical stream, rounded up to the next half point.
4. Compare at matched background throughput. Report for each policy the median and the min to max range of critical miss
   ratio and background samples per second per seed block, and the paired difference to the baseline cap per seed. No
   p99 claims from a few hundred requests. Runs invalid for generator lag or drift are re-run by the suite (up to 2).
5. The adaptive controller's settings are not tuned on held-out data. They may be adjusted once on calibration seeds if
   the calibration shows an obvious defect; every such change is recorded here with the reason.
6. Ablation: the same controller with a slower restore (`exit_low_ticks` 8 and `cooldown_ms` 6000), to measure what the
   restore probing costs.

**What would count as a win (thresholds fixed here, computed by `scripts/reports/p5_3_report.py --verdict`):** compared with the
baseline cap on the same seed blocks, a policy
- **wins on safety** if its background throughput is within 1% of the baseline's or higher in every block, and its miss
  ratio is lower in more than half the blocks and not higher by more than 0.5 points in any;
- **wins on throughput** if its median background throughput is at least 5% above the baseline's and its median miss ratio
  is no more than 1 point above;
- **loses** if its median miss ratio is more than 1 point above the baseline's and its median background throughput is not
  at least 5% above, or if its median background throughput is more than 5% below with no lower miss ratio;
- is a **different operating point** if its median background throughput is more than 5% below the baseline's and its
  median miss ratio is lower (less work for fewer misses; neither wins);
- otherwise **no clear difference**.
With five seeds these are descriptions of the observed blocks, not significance tests; the min to max ranges are reported
beside them. Anything else is reported as it is.

**Steady-grid result and the decisions it forced (recorded before any held-out run).** The grid (`~/archives/gpulab/p5_3_cal_2026-12-26`,
two seeds per cell) gave, by rule 1: cap 8 at 15/s with 80 ms (0.6% floor, cap 8 misses 1.4% at 120 background samples per
second) and at 30/s with 120 ms (cap 8 1.3% at 68), but cap 4 at 36/s with 150 ms (floor 0.9%, cap 8 misses 6.9% and its
background throughput, 43, is no higher than cap 4's 44). So the best fixed cap does change with load, which is the
condition rule 2 asks for, and the phased scenario is 15, 36, 15 requests per second at 150 ms (`p5_phased_r36_d150`).
1. **Headroom is small, and a prediction.** Moving from cap 4 to cap 8 buys about 7% more background throughput at light
   load and nothing at the heavy rate, so the most any controller can win over the best fixed cap on this device and these
   models is a few percent of background throughput. Prediction before the held-out runs: adaptive lands within about
   3% of the best fixed cap's background throughput with a miss ratio equal to or somewhat above it (restore probing costs
   misses), and the slow-restore variant has fewer misses and no more background than adaptive. A result outside this
   would be a surprise worth investigating.
2. **One change to the controller's settings, made on calibration data before any held-out run (rule 5).** The baseline rule
   tolerates floor plus 2 points of misses, while the controller's target defaults to 5 points. Comparing a 2-point
   baseline with a 5-point controller would not be like with like, so P5.3 runs the controller with
   `target_miss_ratio = 0.02` (restore below floor plus half of that). The default in `ControlConfig` stays 0.05, the
   design document's SLO value.
3. **Phased scenario baseline** is chosen by rule 1 on its own calibration seeds (14500, 14501) with the floor of 0.5%
   estimated from the steady floors weighted by request share (0.9% over 56% of requests, about 0 elsewhere).
4. Held-out cells: phased (caps 2, 4, 8, adaptive, adaptive-slow, plus the critical-only floor) and heavy steady (caps 2, 4,
   8, adaptive), five seeds each (15000 to 15004 and 15100 to 15104). Streams mode only; contexts only if streams is clean
   and a later review thinks it adds information.

**Phased calibration (recorded before the held-out runs).** The first phased calibration (seeds 14500 and 14501,
`~/archives/gpulab/p5_3_cal_2026-12-26/p5_3_cal_phased`) overlapped my own integration-test run on the machine, and its
first seed block read 4 to 5% missed at every cap against 1 to 2% in the second block. Following the project rule that a
disturbed run is re-run and not averaged, it was repeated on fresh seeds (14502 and 14503, `p5_3_cal_phased2`, machine
quiet). The clean result: misses 0.6% (cap 2), 1.0% (cap 4), 0.7% (cap 8) and background throughput 64, 81 and 89 samples
per second. By rule 1 the baseline cap for the phased scenario is **cap 8**: the whole-run miss ratio stays inside the
floor-plus-2 band at the top rung, because the busy phase is only a third of the run. Consequences, stated now: (a) the
fixed baseline for the phased scenario is the top cap, so adaptive can win on misses (by protecting in the busy phase) but not
on background throughput, which it can only match or lose; (b) cap 4, the best cap in the heavy steady scenario, is a worse
fixed choice here (about 9% less background) and is reported as such; (c) the heavy steady scenario is where a fixed top
cap fails (6.9% missed in calibration) and where the controller must protect, so it is the cleaner test of the mechanism.
The first calibration block is kept on disk, labelled disturbed, and excluded from every decision.
