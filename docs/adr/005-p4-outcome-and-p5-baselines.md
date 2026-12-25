# ADR 005: P4 outcome; the strict small-cap gate is the baseline to beat, co-run admission is a measured control

Status: accepted (2026-12-25). Evidence: `docs/experiments/p4_evaluation.md` and `docs/experiments/p4_evaluation_v2.md`.

## Context

The interference rule (v1, then a queue-aware v2) predicts batch service time well but did not beat a static gate with
a small background batch on held-out seeds. At the same background batch size the rule missed 3 to 11 points more
deadlines, and the only difference between the two is that the rule starts background batches beside active critical
work. A background batch of 2 came within about one point of the critical-only floor in both modes at about 20% less
background work than batch 4. Published work gates best-effort launches while latency-critical work needs the GPU (Berth, arXiv 2611.25091)
and adjusts the best-effort share from measured latency (GPUColo, DySM); no source found benchmarks a tuned static cap
against such controllers, so that comparison is this project's to make. These are search summaries, not full reads.

## Decision

1. The `interference` policy stays supported and configurable; it is not the default. The baseline every adaptive
   policy must beat in P5 is the strict gate (no background start while critical work is queued or running) with a small
   background cap chosen on calibration seeds, never after seeing held-out data.
2. Co-run admission (starting background beside critical work) is an explicit control in P5, evaluated as an ablation
   against the strict gate at the same cap, off unless a profile shows a co-run benefit on the device.
3. P5 reports miss rate against background throughput across caps (2, 4, 8) per mode, plus the critical-only floor,
   because one matched pair of points can mislead.
4. Harness quality gates are added in P5.1: a mid-run device-speed drift gate and bounded automatic re-runs of
   generator-lag rejections, each recorded as an attempt. The drift gate compares critical batches that ran alone on
   their device, because the critical service time of all batches varies up to 1.7 times between windows in healthy
   runs (`docs/experiments/p5_1_gate_checks.md`).

## Review findings (phase review at the end of P4)

Add to the plan: items 3 and 4 above and the cap calibration (P5.3, P5.1); a native Linux run with real GPU telemetry
(clocks, temperature, throttle reasons) before the final campaign (P7). Known limits: one smooth-traffic scenario on one
GPU, a control picked after the held-out result, 3 calibration seeds, an unconfirmed co-run mechanism, WSL2 telemetry
that cannot rule out throttling, and small unclaimed work from other sessions during timed runs. Not verified: the
rule's behavior on bursty or multi-critical traffic, and any device with spare compute beside a critical batch.
