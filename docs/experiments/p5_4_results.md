# P5.4 held-out: staged background execution and a rate-scheduled cap (GTX 1650, WSL2, streams mode)

Question. Does running background batches as stages with a hold (ADR 007), or a background cap scheduled from the measured
critical arrival rate, beat the best fixed strict-gate cap on held-out seeds, judged by the rules written in `p5_4_design.md`
before any held-out run? Streams mode only; contexts mode was not run.

**Setup.** Three scenarios, five seeds each, never used for any choice: phased load (`p5_phased_r36_d150`, seeds 19000 to
19004), steady load (`p5_steady_r36_d150`, 19100 to 19104) and the shifting load built for this phase (`p5_4_shift`, 15, 30, 15
critical MobileNet requests per second in 12 s phases with 150, 80, 150 ms deadlines, seeds 19400 to 19404). Closed-loop ResNet
background; fixed caps through the strict gate with and without the staged hold (4 stages, lookahead 0, `hold_max_ms` 200);
on the shifting load also `adaptive` (P5.3 settings, floor 1.5%) and `scheduled_gate` (cap 8 below 22 critical requests per
second, cap 2 at or above). A critical-only run on every scenario gives the floor. One timed run on the GPU at a time under
`rlock`; the staged and unstaged suites ran one after the other, not shuffled. Raw runs: `~/archives/gpulab/p5_4_eval_2026-12-26`
and `~/archives/gpulab/p5_4_shift_eval_2026-12-27`. Reproduce with `scripts/reports/p5_4_report.py` and
`scripts/reports/phase_scores.py SCENARIO ROOT... --floor critical-only --baseline cap2`.

## Result

On the shifting load, one staged setting beat the best fixed cap by the registered rule, by a modest margin; nothing else did,
and the adaptive controller lost clearly. On the phased and steady loads staging was a mixed trade.

Shifting load, busy phase (12 to 24 s, floor 2.7%), median of five seeds, against fixed cap 2 (the best fixed cap inside the band):

| policy | background vs cap 2 | busy-phase miss % (cap 2: 3.7) | verdict |
|---|---|---|---|
| staged cap 4 | x1.10 | 3.4 (min 1.8, max 6.7) | wins |
| scheduled (rate table) | x1.21 | 4.6 (3.0 to 7.5) | different operating point (+0.8 points, allowance 0.5) |
| unstaged cap 4 (added after review) | x1.25 | 7.0 (3.3 to 11.0) | loses (+3.4 points) |
| staged cap 8 | x1.24 | 3.7 (3.0 to 9.1) | loses (+1.1 points) |
| adaptive | x1.26 | 6.8 (6.1 to 16.7) | loses (+4.5 points) |
| unstaged cap 8 | x1.33 | 10.5 (9.1 to 17.2) | loses (+8.2 points) |

The unstaged cap 4 arm was added after the review noted it was missing; it ran on the same seeds with nothing tuned. Against it, the staged hold at the same cap cut busy-phase misses from 7.0% to 3.4% and cost about 11% of the background work (62 against 70 samples per second in that phase), so the gain of staged cap 4 is a real effect of staging at a fixed cap, and not only the effect of moving from cap 2 to cap 4. The quiet phases were 0.0% for every policy. A phase-aware oracle over the three phases would give 23.8% more background than
cap 2; the scheduled policy captured about 21% of it at the cost of 0.8 more points of busy-phase misses, staged cap 4 about 10%
at no extra misses.

Steady load, whole run (floor 1.2%): unstaged cap 4 misses 1.5% (background 49 samples/s), staged cap 4 1.8% (43), unstaged cap 8
3.3% (51), staged cap 8 2.6% (49). Staged cap 8 helps against unstaged cap 8 (fewer misses in 4 of 5 seeds, 5% less
background), but unstaged cap 4 already gives fewer misses than staged cap 8 at the same background, so staging does not beat
the best fixed cap there. Phased load: no clear effect (staged cap 4 0.0% against 0.1%, background x0.89; staged cap 8 0.1%
against 0.4%, x0.94), labelled mixed.

Staged runs on the shifting load: about 4000 staged batches at cap 4 and 2200 at cap 8, of which 1530 and 1281 were held, mean
hold 25 and 34 ms, and 18 and 23 forced releases in total (the hold limit expired). The adaptive controller made 4 to 6 changes
per run and still ended the busy phase above the band; the scheduled policy made exactly 3 per run (it starts at cap 2, rises to 8 once the rate is known to be low, drops to 2 in the busy phase and rises again).

## What this does and does not say

- Evidence is five seeds on one saturated GPU. It describes these runs; it is not a significance test, and the wins and
  losses at the margins (0.8 against 0.5 points) are within seed spread (per-seed busy-phase misses of one policy span 2 to 7
  points).
- The shifting scenario was designed so that the best cap differs by phase (calibration seeds 19300 to 19302). It shows what a
  controller can do when headroom exists; it says nothing about loads where no cap costs a deadline, which was most of P6.
- The `scheduled` table has two rate points and was calibrated for this scenario. It shows what a calibrated feedforward cap
  can reach, not that a table generalizes. `adaptive` was not retuned; a better-tuned feedback loop is untested.
- Staging costs background work at every cap (about 5 to 11%) and the hold limit was never tuned; a longer limit or lookahead 1
  could shift the trade. Contexts mode, two cards and MPS were not run with staging.
- The loss of the adaptive controller matches P5.3 (a fixed cap tied or beat it). It reacts to misses after they happen, and
  the busy phase is only 12 s long, which is about the settling time of its window.

## Decision

Staged execution stays a supported option (off by default), together with `scheduled_gate`, because each beat or nearly beat the
best fixed cap on the one load where headroom exists. Staging costs background work where there is no headroom, so it is not a default. The strict gate with a
calibration-chosen cap remains the default; on loads with no headroom it is still the simplest policy that reaches the floor.
Nothing here is cause to remove `adaptive` (rule 12 of CLAUDE.md), but its role is a documented option with the finding that it
did not win in three held-out comparisons.
