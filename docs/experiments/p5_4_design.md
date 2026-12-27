# P5.4 design and decision rules: staged background execution with a hold (written before any run of the comparison)

Question. If a background batch runs as a few stages and is held between stages while critical work is running or about to
start (ADR 007), can the strict gate use the larger background cap with fewer critical misses than the same gate without
staging, at about the same background work? A tie or a loss is a valid answer.

**Mechanism, in one line.** With the plain strict gate a critical request that arrives during a background batch waits for
the rest of that batch (up to about 45 ms for ResNet-50 at 8 samples here). With staging it waits for the running stage
(about 10 ms), because the next stage is not launched while the hold is on.

**Probe first (already run).** `experiments/staging/probe.py`, 60 trials, seed 19900, laptop GPU: a MobileNet critical batch
of 16 arrives 3 to 40 ms into a ResNet background batch of 8. Critical latency alone is 18.5 ms. Unstaged median 32.5 ms,
p90 49.8, max 53.8. Staged with no stage queued ahead (lookahead 0) and the hold: median 23.7, p90 26.8, max 28.1. Staged
with one stage queued ahead (lookahead 1): median 31.4, p90 35.8, no better than staging without the hold (32.1), because
the queued stage still runs. The cost of lookahead 0: a background batch alone takes 48.0 ms against 46.1 (about 4%).
Lookahead 0 is therefore the setting for the comparison; lookahead 1 stays a supported option. This choice came from the
probe, not from scenario seeds.

**Fixed now.** Stages 4, lookahead 0, hold limit 200 ms, background class only (`configs/local_resident_staged_la0.toml`).
Streams mode, the laptop GPU, closed-loop ResNet background, caps 4 and 8 through the strict gate (the largest
background batch the registry allows is 8 samples). Scenarios `p5_phased_r36_d150` (seeds 19000 to 19004) and
`p5_steady_r36_d150` (seeds 19100 to 19104), disjoint from every earlier seed. The same seed gives the same arrival schedule in
the staged and unstaged suites. A critical-only floor runs on the same seeds. No setting is chosen from these seeds, so there is
no separate calibration set; both caps are reported.

**Rules (computed by `scripts/reports/p5_4_report.py`, per scenario, medians over the five seeds, paired per seed).**
1. Staged cap c against unstaged cap c, the same cap and the same seeds. Let d be the change in median critical miss ratio in
   points (negative is better) and r the ratio of median background samples per second (staged over unstaged).
   - **helps:** d is at most -0.3 and r is at least 0.95.
   - **trades:** d is at most -0.3 and r is below 0.95. Then staged cap 8 is compared with unstaged cap 4: it wins only if
     its misses are at most those of unstaged cap 4 plus 0.1 points and its background work is at least 1.05 times that of cap 4.
   - **no effect:** d is within 0.3 points of zero and r is at least 0.95.
   - **hurts:** d is at least 0.3 or r is below 0.8.
   Anything else is reported as mixed, with the numbers.
2. Report forced releases (the hold limit expiring) and held time per background batch. If forced releases are common, the
   hold is not doing what it was meant to do and that is part of the result.
3. Report the critical-only floor; a policy is judged against it, not only against the other policies.
4. Five seeds per cell is a description, not a significance test. No p99 claims. Runs invalid for generator lag or drift are
   re-run by the suite as before.
5. Suites for different configs run one after another, not shuffled together; drift between them is checked with the
   critical-only floor and the monitor's clock and temperature columns.

**What this cannot show.** One GPU that is saturated by one batch, so there is no spare compute for the critical request to run
beside the background one; the staged hold may behave differently on a card with idle SMs, where the unstaged gate is already
near the floor (P6). Contexts mode is not run (a hold between processes would need the same message to each worker, which the
code does, but the time-slicing there already bounds the wait).

## Part 2: a shifting scenario with a tight phase (written before its calibration runs)

**Why.** Scoring the P5.3 phased runs per phase (`scripts/reports/phase_scores.py`, held-out seeds 15000 to 15004, a re-read of data
that already existed) showed that every phase met the baseline rule with the largest cap: in the quiet phases no policy missed a
deadline, and in the busy phase cap 8 missed 1.1% against 0.2% for the critical stream alone, inside the floor plus 2 points.
Under that rule the best cap is 8 in every phase, so a controller that picks the cap per phase has no headroom there, which is
consistent with the adaptive result (ADR 006). A controller can only win where the best cap differs between phases.

**Scenario.** `p5_4_shift`: 15 critical requests per second at a 150 ms deadline, then 30 per second at an 80 ms deadline, then 15
per second at 150 ms again, 12 s phases, closed-loop ResNet background (`p5_4_shift_floor` is the critical stream alone).
Calibration seeds 19300 to 19302 (`p5_4_shift_cal_*` suites): caps 2, 4, 8 without staging, caps 4 and 8 with the staged hold,
and the floor.

**Rule fixed now.** Apply the ADR 005 rule per phase to the unstaged caps (highest background rate among caps whose median
miss ratio in that phase is at most the phase's floor plus 2 points). The scenario is used for a controller comparison only if
both hold: the busy phase's best cap is lower than the quiet phases' best cap, and a controller that always picked each
phase's best cap would deliver at least 10% more background work over the run than the best single cap that stays inside the
band in every phase (`phase_scores.py --floor critical-only`). If either fails, the result is "no headroom for per-phase
control on this device, even with a tight phase", reported as such, and no controller is built or run for it.

**If it passes.** Held-out seeds 19400 to 19404, policies: the calibrated fixed caps, `adaptive` with the P5.3 settings
(unchanged), staged cap 8, and, only if built from what the per-phase table shows, a cap scheduled from the measured critical
arrival rate. Scored per phase and over the run, with the P5.4 rules above. No setting is tuned on the held-out seeds.

## Part 3: held-out comparison on the shifting scenario (written after its calibration, before any held-out run)

**Calibration result (seeds 19300 to 19302, `p5_4_shift_cal_*`, per-phase table from `phase_scores.py --floor critical-only`).**
The rule of part 2 passes. By the per-phase rule the best unstaged cap is 8 in the two quiet phases and 2 in the busy phase (floor
2.6%; cap 2 misses 3.2%, cap 4 5.7%, cap 8 9.1%), and a controller that always picked each phase's best cap would deliver 23.6%
more background work over the run than the best single cap that stays inside the band in every phase (cap 2). The staged hold with
cap 4 stayed within a point of the floor in the busy phase (3.1%) and with cap 8 halved the busy-phase misses of unstaged cap 8
(4.6% against 9.1%), at 5 to 8% less background work in every phase. So the comparison goes ahead.

**Policies, fixed now** (`p5_4_shift_eval_*` suites, held-out seeds 19400 to 19404, the critical-only floor on the same seeds):
- `cap2`: unstaged strict gate, cap 2. This is the baseline: the calibrated best fixed cap inside the band in every phase.
- `cap8`: unstaged strict gate, the largest cap.
- `adaptive`: the P5.3 controller settings unchanged; only `floor_miss_ratio` is this scenario's whole-run floor from the
  calibration floor runs (1.3%, rounded up to the next half point: 0.015), `target_miss_ratio` 0.02 as before.
- `scheduled`: the new `scheduled_gate` (ADR 007 does not cover it; it is a policy, design 8): cap 8 below 22 critical requests per
  second and cap 2 at or above, rate measured over a 3 s window, ticks every 500 ms, a rise only after 4 calm ticks. The bound 22
  is the midpoint of the two rates the scenario uses (15 and 30), the one thing taken from the scenario's design; it is not
  tuned on any run. It was built after the per-phase table showed the best cap depends on the load.
- `staged-cap4` and `staged-cap8`: the staged hold (4 stages, lookahead 0), strict gate with cap 4 and 8.

**Rules (computed by `scripts/reports/phase_scores.py --floor critical-only --baseline cap2`, five seeds, paired per seed).**
The busy phase is the one with the highest floor miss ratio. For each policy against `cap2`, let b be the median ratio of
whole-run background samples and d the median difference of busy-phase miss ratio in points.
- **wins:** b is at least 1.05, d is at most +0.5, and the quiet phases stay within 0.5 points of cap 2.
- **safer:** b is within 0.95 to 1.05 and d is at most -0.5.
- **loses:** b is below 0.95 and d is not below zero, or d is at least +1.0.
- **different operating point:** anything else (less background work for fewer misses, or the reverse).
Report also each policy's busy-phase miss against the floor, the number of control changes of `adaptive` and `scheduled`, and
forced releases of the staged runs. Five seeds is a description, not a significance test. Nothing is tuned on these seeds.

**What this cannot show.** One tight-phase design (30 per second at 80 ms) on one saturated GPU; the table of `scheduled` has two
rate points and was calibrated for this scenario, so it shows what a calibrated feedforward cap can do, not that the table
generalizes. Staged and unstaged suites run one after another, not shuffled together (rule 5 above).
