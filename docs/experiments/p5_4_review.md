# P5.4 review: what staged execution and the scheduled cap did not test

Written after `p5_4_results.md`. Goal re-read: decide whether any smart piece beats a calibrated strict gate. Evidence strength is
labelled observed, inferred or unchecked.

## Assumptions

- Observed: staged outputs equal the whole forward pass (GPU tests); the hold stops launches and releases after `hold_max_ms`;
  all held-out runs complete and validate.
- Inferred: the gain of staged cap 4 on the shifting load comes from shorter waits for a critical batch arriving mid-background
  (probe: median 32.5 to 23.7 ms). Not isolated per phase beyond the miss counts.
- Unchecked: contexts mode, two cards, MPS and larger models with staging; `hold_max_ms` 200 and 4 stages were fixed from the probe,
  not swept; the 22 per second bound of `scheduled` was a midpoint, not tested at other bounds.

## Seats and bias

- **Someone trying to prove it wrong.** The "win" is 10% more background and 0.3 points fewer busy-phase misses on five seeds with
  a per-seed spread of several points. It is a description, not evidence of a real effect. Unstaged cap 4 was not in the registered shifting suites; it was run afterwards on the same seeds
  (`p5_4_shift_eval_cap4`, nothing tuned) and misses 7.0% in the busy phase against 3.4% for staged cap 4, so the staged gain
  is not only the move from cap 2 to cap 4. Still five seeds and a per-seed spread of several points.
- **Built around our case.** The shifting scenario was designed after P5.3 found no headroom, to have headroom. It shows the
  smart pieces can win when the best cap moves; real traffic that does this is untested.
- **Operator seat.** The hold adds a mechanism that can delay background work for up to `hold_max_ms` per batch. It is journaled
  (every hold change, forced releases, hold time), so an incident can be read from the run directory.
- **One saturated GPU.** The laptop card fills at once; staging gaps and lookahead may behave differently when the card has idle
  capacity (the 3090s).

## What others found (search summaries only, thin evidence)

- Layer-boundary safepoints with a preemption flag exist for LLM co-serving (ConServe, [arXiv 2410.01228](https://arxiv.org/pdf/2410.01228)),
  with small overhead per layer; our stages are the batch-level analogue for CNNs and encoders. REEF
  ([OSDI 22](https://www.usenix.org/system/files/osdi22-han.pdf)) preempts at kernel level, out of reach without interposition.
- A 2026 study on job-level preemption notes the net benefit under realistic workloads is open
  ([arXiv 2605.19593](https://arxiv.org/pdf/2605.19593)), consistent with our mixed steady-load result.
- Berth ([arXiv 2611.25091](https://arxiv.org/pdf/2611.25091)) holds best-effort launches while critical work is in flight, the same
  idea one level lower. I found no head-to-head of feedback, feedforward and static admission under one workload; ElasticSched
  ([arXiv 2612.32288](https://arxiv.org/pdf/2612.32288)) compares against a fixed-share baseline, not a calibrated static cap.

## Findings

Must fix now: none.

Add to the plan:
- P7: staged against unstaged at the same cap on the 3090s, plus a `hold_max_ms` and stage-count
  sweep on calibration seeds, before any claim that staging helps beyond this scenario.
- P7: `scheduled_gate` table fitted from a profile of rate against safe cap instead of two hand-picked points.

Known limits: five seeds per comparison; streams mode only; suites not shuffled together; the hold limit expired a few dozen
times per campaign (the busy stream leaves little idle time, so forced releases are the common path under load).
