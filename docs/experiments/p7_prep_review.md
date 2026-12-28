# P7 preparation review: what the one-card session script does not test

Written after the per-card profiles and `scripts/campaigns/a100_session.py`. Goal re-read: decide on a roomier card whether a calibrated strict
gate still matches the best any policy can do, without repeating the P6 mistakes (light load, unchecked limits, idle rental time). Evidence is
labelled observed, inferred or unchecked. The research behind the design is in `p7_a100_plan.md`; this review did not repeat it.

## Assumptions

- Observed: per-card profiles bind and refuse correctly (unit and integration tests with fake workers); the full session ran every stage on fake
  workers (27 runs, all served, the interference runs loaded their profile); the real-card short path ran on the GTX 1650 up to the contexts arm.
- Inferred: the load derivation (heavy-traffic tail for one card serving fixed-size batches, gamma arrivals of cv 1.5) predicts the critical-only
  floor. The rehearsal showed that ignoring burstiness fails (70% busy missed a third of deadlines); the formula itself is checked only by the
  session's own measured floor, which stops the run above 2% after one retry at 70% of the rate.
- Unchecked: MIG can be enabled inside a rented VM; the MPS daemon start and stop (WSL2 has no MPS, so it is the least rehearsed step); the
  contexts arm on a real A100; the interference policy with per-card profiles on two real cards.

## Seats and bias

- **Someone trying to prove it wrong.** The busy load is set where the critical-only floor is about 1%, so any miss beyond it comes from the
  background work. That is the intended design, but it is chosen by my formula and a roomier card may still show no spread between policies.
  Five held-out seeds describe the result and give no significance.
- **Operator seat.** The script stops on a failed run, a run that served no critical or no background request, and a floor above the limit, so
  rental time is not burned on invalid runs. It does not touch the rental: it never stops or destroys an instance, so the owner closes that out.
  A stopped arm can be rerun with `--arms`.
- **Built around our case.** One critical model (ResNet-50), one background model, one card, my own rehearsal and my own formula. A different
  critical model or a burstier trace could rank the policies differently.
- **Realism.** Real traffic is burstier than Poisson ([BurstGPT](https://arxiv.org/html/2401.17644v3)); cv 1.5 is a choice, not a measurement of
  production traffic. Fake-worker rehearsal proves every stage runs and produces no performance evidence.

## Findings

- **Must fix now (done).** The P6 documents said the profile store was bound to one card; the real cause was one cost model and one fingerprint in
  the policy and service. Corrected in the plan, `p6_e4_e5_results.md`, `results_summary.md`, the README and `CLAUDE.md`; the rental timeline is
  in `p6_review.md`.
- **Add to the plan (P7.1).** Run the profile cross-check at the start of the session so a card that differs from the profile is caught early;
  build per-slice MIG workers only if the end-of-session probe shows MIG can be enabled; report the contexts-arm result with the card's memory,
  since it failed on the 4 GB laptop card for a memory reason.
- **Known limits.** Stream priority under the gate is not an arm of this session; the interference policy is not tested on two real cards; the
  full test suite and the GPU test suites were not run for this piece, only the focused tests named in the commit.
