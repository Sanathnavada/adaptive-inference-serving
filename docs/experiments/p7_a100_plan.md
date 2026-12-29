# P7 one-card session (rented A100 or H100): what it decides and how it is run

Question: on a card with spare compute, does the strict gate with a calibration-chosen cap still match the best a policy can do, or does the
interference policy, the adaptive controller or a hardware-style partition (MPS share limits, MIG) beat it? P6 could not say: the two RTX 3090
cards rarely lost deadlines at the loads that fit them, the interference policy never ran on them, and the adaptive controller was tuned once.
A result from one device is evidence about that device only, so this session measures a second, roomier one with the same method.

Design (one scenario family, several policies, one card):

1. **Load from a measurement and queueing theory, not a search.** The session profiles the card (`adaptive-inference-serving profile`, critical model at its batch
   size, background model at the cap ladder), reads the solo batch time, sets the deadline to ten solo p95 batch times (rounded up to 5 ms), and
   sets the busy-phase critical rate to the highest one whose predicted critical-only miss rate is 1%. The prediction is the heavy-traffic tail of
   one card serving fixed-size batches one at a time with gamma arrivals of cv 1.5 (real inference traffic is burstier than Poisson, BurstGPT):
   P(response > D) is about rho * exp(-2 (1 - rho) (D / S - 1) / cv^2). Bursts make this much lower than the 70% busy that was clean on two
   cards: with cv 1.5 and a deadline of four batches the card must stay below about 12% busy, with ten batches about 50%. Quiet phases run at
   30% of the busy rate. The measured critical-only floor is the check: above 2% the session retries once at 70% of the derived rate and
   otherwise stops. The laptop rehearsal measured 32% at 70% busy and a four-batch deadline, which is how this was found.
2. **Calibration seeds (20000+).** Background caps 4, 8, 16 and 32 and the interference policy's miss budget 0.05, 0.10 and 0.20, each chosen by
   the P5.3 rule: most background work among settings whose median miss is within 2 points of the critical-only floor.
3. **Held-out seeds (21000+), five per policy.** Streams mode: ungated, the chosen cap, adaptive, interference. Contexts mode: ungated and the cap
   without MPS, then under the MPS daemon, then the background worker limited to 25% and 50% of the SMs. MPS share limits are the software stand-in for
   a hardware partition. Verdicts use `p5_3_report.verdict` as before; per-seed values with min to max, never pooled.
4. **MIG probe, last** (`--try-mig`): enable MIG, record the outcome, always restore. A MIG comparison needs per-slice workers, which the code
   does not support yet (a worker sees one MIG instance, selected through `CUDA_VISIBLE_DEVICES=MIG-<uuid>`); it is built only if the probe shows
   MIG can be enabled on the rented card.

Run: `scripts/campaigns/a100_session.py --out DIR` on the host, `--rehearsal` on the laptop (fake workers, short phases; proves every stage runs,
produces no performance evidence); `--short` runs the real-card path with short phases (card identity, real profile, MPS check). Each stage logs to `session.log`; the session stops on any failed run, on a run that served no critical or
no background request, and on a load whose floor is too high. Estimated 2 to 2.5 hours of card time from the P6 run lengths (setup excluded).

What the research changed (search summaries, not full reads):

- Published GPU-sharing systems ([Tally](https://arxiv.org/html/2410.07381v3), [LithOS](https://arxiv.org/html/2504.15465v1)) compare with MPS,
  MIG and time slicing and report critical p99 against background throughput; the same two axes are used here. They intercept kernels, which this
  project does not, so the comparable class is MPS and MIG.
- MIG cannot be assumed on a rented card. On Ampere (A100) enabling MIG resets the GPU, and inside a passthrough VM the reset is often refused
  ([NVIDIA MIG guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html),
  [forum report](https://forums.developer.nvidia.com/t/a100-mig-supported-hypervisors/264223)); Hopper (H100) needs no reset. The probe is
  cheap, so it runs last, and the headline comparison does not depend on it.
- [MIGPerf](https://arxiv.org/pdf/2301.00407) found MIG is not always better than MPS and is close at small loads, and
  [a 2026 measurement paper](https://arxiv.org/html/2604.08451v1) found interference through shared power limits even under MIG. Hardware
  isolation is therefore not assumed to win.
- NVML "utilisation" only says a kernel was active ([one level deeper](https://arxiv.org/html/2501.16909v2)); load levels here come from solo
  batch times and Nsight counters, never from that figure.

Not tested and known limits: one critical model (ResNet-50) and one background model; two cards, NVLink and placement stay untested;
Triton, CUDA graphs and Nsight Compute are out of scope; five held-out seeds describe the result and do not give significance. A100 SXM4 40 GB
rents for about 0.45 dollars an hour and H100 SXM for about 2.2; the 5 dollar minimum top-up covers either.

Rehearsal (laptop, before any rental): the session script ran every stage on fake workers (`--rehearsal`, 27 runs, all complete and served, the
interference runs loaded their profile) and the real-card path up to the contexts arm on the GTX 1650 (`--short`, results are not evidence).
Rehearsing found, and fixed, four mistakes that would have cost rented hours: a fake config with a request-size limit too small for the larger
batches, a profile lookup that asked for host-resident inputs, a load derivation that ignored arrival burstiness (70% busy missed a third of
deadlines with no background work), and a matrix runner that could not simulate closed-loop background work (suites now take `live = true`). The
`--short` run stopped at the contexts arm: on the 4 GB card no contexts-mode request completed in the short window, so the run was invalid and the
guard stopped the session (it also exposed a report crash on all-invalid cells, now fixed). The same code ran contexts mode on the 3090 host, so
this is read as a laptop limit, not a script defect, and is unverified on the A100. If the contexts arm stops on the rented card, the remaining arms
rerun with `--arms`. MPS arms could not be exercised here (WSL2 has no MPS); the daemon start and stop is the least rehearsed step.

Blind-spot review of this preparation: `p7_prep_review.md`.
