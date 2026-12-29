# P4 held-out evaluation: interference policy against simpler policies (GTX 1650, WSL2)

Question: does an admission and batch-size policy driven by measured pair costs beat simple policies on critical
deadline misses while keeping background progress? Method: scenario `configs/scenarios/p4_units2.toml` (MobileNetV3
critical, Poisson 15 per second, 16 samples, 50 ms; ResNet-50 background as closed-loop 2-sample requests, 4 in flight;
25 s window after 5 s warmup), resident input, 5 seeds (11000 to 11004), identical arrivals per seed across policies, one
run at a time on a machine with no other timed work (`configs/suites/p4_eval_*.toml`). Seeds are disjoint from the
profile (9000 and up) and from pace calibration. Profile: `docs/experiments/p4_profiles.md`. Raw runs and the
index are in `~/archives/gpulab/p4_eval_2026-12-25`; `scripts/reports/p4_report.py` recomputes every table below. All 40 runs are
complete; one `uncontrolled` run was first rejected by the generator-lag gate (1.8% late against 1%) and re-run on the same
arrivals, the rejected directory is kept as `.attempt-*`.

Critical miss percent, median with min to max over 5 seeds, and background samples per second:

| Mode | Policy | Critical miss % | Background samples/s |
|---|---|---|---|
| streams | uncontrolled | 91.3 (86.9 to 98.4) | 130.4 |
| streams | gate, background batch 8 | 39.8 (35.9 to 44.4) | 120.0 |
| streams | gate, background batch 4 | 8.1 (5.6 to 8.4) | 113.2 |
| streams | interference | 24.5 (19.2 to 25.3) | 118.2 |
| contexts | uncontrolled | 57.0 (53.5 to 67.8) | 125.2 |
| contexts | gate, background batch 8 | 20.8 (15.7 to 27.7) | 119.2 |
| contexts | gate, background batch 4 | 8.0 (4.5 to 8.4) | 112.6 |
| contexts | interference | 25.2 (21.6 to 29.4) | 122.4 |

Findings:
1. **The interference policy as built does not beat a tuned static gate.** The gate with a background batch of 4 misses
   8% against 24.5% (streams) and 25.2% (contexts), seed by seed in all 10 pairs. Interference gives 4 to 8% more
   background throughput (118 against 113, 122 against 113). That does not offset three times the misses. In contexts
   mode it is also worse than the untuned gate with batch 8 (25.2% against 20.8%), though with 3% more background work.
   Against uncontrolled and the gate with batch 8 in streams mode it is better (24.5% against 91% and 40%). This is
   a negative result for the first version of the rule, not for profiles.
2. **The profile predicts batch service time well.** On the uncontrolled runs, `adaptive-inference-serving profile-check` finds a p50 error of
   1.0% (streams) and 6 to 7% (contexts) for the pair conditions, p95 coverage of 91 to 97% against a 95% target, and 100%
   of batches covered. Ignoring the partner would be off by 126 to 231%. Prediction accuracy is not the problem.
3. **Misses come from critical requests that queue, not from slowed batches.** Every critical request that waited more
   than 5 ms did so while another critical batch was in flight (one resident instance per model runs one batch at a time).
   Under the gate with batch 4, critical requests whose batch ran beside a background batch missed 0.0% (streams) and 0.8%
   (contexts); the misses are in requests that waited behind the previous critical batch (median wait 17 ms). Under
   interference the same requests waited longer (median 31 ms streams, 27 ms contexts) and 74% (streams) and 78% (contexts)
   of the waits happened while a background batch was also in flight. The admission rule checks one critical batch's service time against the
   deadline and ignores later critical arrivals that queue behind it. That a co-running background batch lengthens the
   in-flight critical batch and so the queue behind it is the likely mechanism; it is inferred from batch times and
   queue states, not isolated by an intervention.
4. **A small background batch with a strict gate is a strong baseline here.** It halves critical service time beside
   background work (batch 4 against 8, see the profile table) and never starts background work next to waiting critical
   work. Tuning it on calibration seeds before the final campaign is required, per the project rules.

Consequence: the admission rule needs a queue-aware term (arrival rate and the critical model's busy fraction), not only
the pair service time. That version must be tuned on calibration seeds and evaluated again on new held-out seeds; the
numbers above stay as the result for the first version. The mode and the profile store are unaffected.
