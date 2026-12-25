# P5.2 control loop: tests and a real-GPU check (GTX 1650, WSL2)

Question. Does the adaptive controller (`adaptive` policy, `serving/controller.py`) change the background cap when
critical deadlines are at risk and give it back when they are not, with every step journaled, and what does the first real
run show?

**Rule as built.** Every `tick_ms` (500) the controller reads the rolling window (5 s) and the evidence judged since its
last change. Risk is high when the Wilson lower bound of the miss ratio exceeds the floor plus the target (`floor_miss_ratio`
is the stream's own miss ratio with no background work, from P5.0; default 0), or the critical queue grew two ticks running.
Risk is severe, and acts at once, when the queue is deep or two requests wait with the oldest nearly due. Protect steps the
cap down one rung (2, 4, 8), then takes the background credit, and reports `at_floor` when nothing is left. Restore needs
`exit_low_ticks` calm ticks (doubled after each failed restore, up to three times) and a cooldown, and gives back the credit
first, then the cap, one step at a time. Each tick writes one `control` journal record with the decision, reason, window,
evidence and the state before and after. All settings live in one `ControlConfig` block (`[policies.control]` in a suite).

**Tests (CPU, fake clock and fake worker).** Unit tests cover the Wilson bound, quiet start, too little evidence, the high
streak, no change on a single high tick, severe queue and slack paths, queue growth, ladder to the floor, restore order and
cooldown, restore failure and the doubled wait, no chatter at the threshold, repeatable decisions, config refusals, evidence
since a change, and the stream's own floor. A scheduler-level test drives the real gate with a backlog and calm: protect, then
restored, every tick journaled, state version only increasing. A fake-worker run (one device, one slot, 20 ms deadline,
background batch of n samples costing 4 + 5n ms) has the top rung missing about 12% and the bottom rung 0%; the controller
found rungs 4 then 2 on its own. The run is byte-for-byte reproducible and validates.

**Real GPU, phased scenario** (`p5_phased`: 15, 30, 15 critical requests per second, 120 ms deadline, closed-loop ResNet
background; one calibration seed, 14200; `~/archives/gpulab/p5_2_check_2026-12-26`). Adaptive, fixed cap 8 and fixed cap 2
all missed under 1% of 651 critical deadlines. The controller made no change, correctly: at a 120 ms deadline the top rung
is already safe (P5.0), so there was nothing to protect. Cap 2 gave up about a quarter of the background work for no gain.

**Real GPU, tight scenario** (`p4_units2`, 50 ms deadline, floor 4.6%, controller told `floor_miss_ratio = 0.045`; one
calibration seed, 14300; `~/archives/gpulab/p5_2_check_burst_2026-12-26`, suite `p5_2_check`):

| policy | critical misses | background samples per second |
|---|---|---|
| fixed cap 8 | 39.1% | 118.8 |
| adaptive | 14.1% | 117.6 |
| fixed cap 2 | 2.9% | 90.7 |

The controller protected three times (cap 8 to 4, window lower bound 0.17 to 0.23 against 0.095) and restored twice (after
windows with 2 or 3 misses). It never needed the lower rung. One seed is an observation, not a comparison. What it shows is
a mechanism that acts on real signals and keeps almost all of cap 8's background work at a third of its misses. What it also
shows is the cost of restoring: each restore returns to cap 8 and the next window pays for it, so adaptive misses 14% where
cap 2 misses 3%. Whether that probing cost is worth the extra background work is what P5.3 measures against the best fixed
cap chosen on calibration seeds.

**Research.** Heracles and Clipper use the same protect-fast, restore-slow shape; I found nothing that measures what restore
probing costs such a controller, so the cost above is this project's own observation. General AIMD material says a sawtooth
is inherent and that a longer cooldown or a hysteresis band narrows it
([Heracles](https://research.google/pubs/heracles-improving-resource-efficiency-at-scale/),
[AIMD overview](https://www.wikipedia.com/wiki/AIMD)). One search round only, and it did not read the papers in full.

**Limits and blind spots.**
- After any change the controller needs `min_matured` newly judged requests before an evidence-based move. At a low arrival
  rate (under about 6 per second with a 5 s window) it only reacts through the severe queue path. P5.3 loads should stay
  above that, or `min_matured` and the window must be lowered together.
- `floor_miss_ratio` is a per-scenario input from calibration, not learned. A wrong floor makes the controller too quiet
  (too high) or too jumpy (too low). P5.3 must set it from the P5.0 floor of each scenario, never from the evaluation data.
- A stalled device raises no risk by itself; the drift gate is the only guard and it marks the run, not the controller.
- Restore always steps one rung toward the baseline; a smarter probe (try the middle rung first, remember the rung that
  failed) is a candidate if P5.3 shows the probing cost dominates. It is not built.
- Not exercised on real hardware: contexts mode, two devices, serve mode retention with the controller attached.

**Phase review (P5.2).**
- Must fix now: none. The tick plumbing, config refactor and journal records pass the unit, fake-worker, live fake, HTTP
  and suite-view tests, and the GPU runs validate.
- Added to the plan (P5.3): choose `floor_miss_ratio` per scenario from the P5.0 floor and the static baseline cap from
  calibration seeds only; keep every load above the rate where evidence refills in one window, or lower `min_matured` and
  the window together; report the restore-probing cost explicitly (misses in the windows after each restore) and include a
  slower-restore variant as an ablation; compare at matched background throughput, not by letting cap 2 starve it.
- Known limits: one seed per real check, streams mode and one device only, the floor is an input not a learned value,
  `max_tracked` overflow stops the scheduler loop with a `ControlError` (bounded, loud, and a known gap for serve mode), and
  the research behind the restore rule is one search round with no source that measures the probing cost.
- Our own bias: the tight scenario and the fake-worker costs were chosen by us to make the top rung hurt, so they show that
  the mechanism works, not how often real traffic needs it.
