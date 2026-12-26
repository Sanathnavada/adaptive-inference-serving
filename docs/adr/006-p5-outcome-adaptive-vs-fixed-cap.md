# ADR 006: P5 outcome; the adaptive controller stays supported, the tuned fixed cap stays the default

Status: accepted (2026-12-26). Evidence: `docs/experiments/p5_3_results.md`, `p5_2_control_loop.md`, `p5_scenario_calibration.md`.

## Context

P5.3 compared the `adaptive` policy with fixed strict-gate caps (2, 4, 8) and a critical-only floor on held-out seeds in
two scenarios, using rules and a prediction written down before the runs. On this device (GTX 1650, WSL2), these three
models and streams mode, adaptive gave up 9 to 21% of the background work of the best fixed caps and missed no fewer
deadlines, so it lost against cap 4 in both scenarios and against the rule 1 baseline (cap 8) in the steady one. Time spent
at low caps bought no extra safety because the whole-run miss ratio was nearly the same at caps 2 and 4. The prediction
(within about 3% of the best fixed cap) was wrong. Contexts mode was not run.

## Decision

1. `adaptive` stays supported and configurable (ADR 003 rule: a local loss does not remove an option). It is not the
   default. The default and the baseline to beat on a new device is the strict gate with a cap chosen from the ladder on
   calibration seeds by the rule 1 procedure, with at least three calibration seeds per scenario, because two seeds picked
   a cap that held-out data disfavoured.
2. The conditions where feedback control should win are recorded as a hypothesis, not a result: a load where the best cap
   changes within a run by more than a ladder step (a busy phase where the top cap fails next to a quiet phase where it is
   safe), larger GPUs where co-run costs differ, and bursty load where a fixed cap is either too strict or too loose. They are tested again in
   P7 on the rented host as one more condition, not by tuning on this laptop.
3. No controller tuning on the held-out seeds, and none to chase the baseline: the controller's settings stay as
   pre-registered. Any change goes through new calibration seeds and a new held-out set.
4. The P5 result is reported as it is in the final campaign: a tuned fixed cap is a hard baseline for adaptive control on
   this class of workload, and the interference predictor and the controller each add measurable machinery that did not pay
   here.

## Phase review (what was not tested, from other seats)

- **Must fix now:** none. Rule 1 was applied as written even though it disagrees with the held-out ordering.
- **Add to the plan:** (P7) re-run the steady and phased comparison on the rented host in both execution modes with three
  calibration seeds, a phased scenario whose busy phase makes the top cap fail, and the contexts-mode controller check;
  a re-run of the steady seed 15103 block for cap 2 and adaptive, whose 8.7% misses a critical-only floor (1.1%) does not explain.
- **Known limits:** one device and one traffic family; five held-out blocks, no significance tests; the floor input to
  the controller is set by hand from P5.0; the steady seed 15103 anomaly is unexplained; research on controller versus
  static baselines found only search summaries and no benchmark of a tuned static cap.
- **Bias check:** all scenarios and models are mine and small; real traffic is burstier and the models differ. A rented
  GPU with more spare compute may change which cap is best and whether starting background work beside critical work pays.
