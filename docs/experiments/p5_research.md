# P5 research: what an adaptive controller can add over a tuned static gate

Question: given the P4 result (a strict gate with a small background batch reaches the critical-only floor, and
starting background beside critical work costs misses; `p4_evaluation_v2.md`, ADR 005), what should the adaptive controller
control, from which signals, and what would show it adds value? Sources below are search summaries read in one session,
not full papers; one search per claim is weak evidence and is marked as such.

## What others did

- **Heracles** (Google, ISCA 2015) is the standard feedback design for colocating latency-critical and best-effort work: a
  controller that turns best-effort resources on, holds or cuts them from measured latency against the target, reporting
  about 90% utilization without violations. The slack thresholds and poll interval were not in the summaries, so they are
  not borrowed. [infoscience.epfl.ch](https://infoscience.epfl.ch/record/211885)
- **Clipper** finds the largest batch under the latency target by adding a fixed step until the target is crossed, then
  cutting by 10%; the authors chose a small cut because the best size drifts little, and kept the simple rule over a
  quantile-regression variant that performed the same. DNNScaler reports Clipper settles more slowly.
  [arXiv 1612.03079](https://arxiv.org/pdf/1612.03079), [arXiv 2308.13803](https://arxiv.org/pdf/2308.13803)
- **Berth** (GPU sharing without new preemption) gates when best-effort work may submit kernels and bounds how much is
  queued ahead of a request; this is the same idea as our strict gate with a small cap. [arXiv 2611.25091](https://arxiv.org/pdf/2611.25091)
  **GPUColo** lowers the training share when measured inference latency passes the target, a measured-latency loop.
  [par.nsf.gov](https://par.nsf.gov/servlets/purl/10560010) **PARTIES** and **Caladan** adjust allocations at run time;
  Caladan argues for fast reaction through core allocation. [ASPLOS 2019](https://www.csl.cornell.edu/~delimitrou/papers/2019.asplos.parties.pdf),
  [OSDI 2020](https://pdos.csail.mit.edu/papers/caladan:osdi20.pdf)
- **Anti-oscillation practice** from Kubernetes autoscaling: act quickly in the harmful direction and slowly in the other,
  with a stabilization window (the autoscaler takes the most conservative recommendation over a look-back) and a cooldown.
  [Kubernetes HPA](https://www.kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale)
- **Small windows**: a window's miss ratio is noisy, and the Wald interval fails at zero events; Wilson intervals stay
  usable for few events. [Agresti and Coull](https://math.unm.edu/~james/Agresti1998.pdf)
- **Arrivals**: MLPerf's server scenario uses Poisson arrivals, so our Poisson baseline is standard, but production
  serving papers report burstier traffic (coefficient of variation above 1) and fit Gamma arrivals, and conclusions can
  change with the arrival model. [MLPerf rules](https://github.com/mlperf/inference_policies/blob/master/inference_rules.adoc),
  [ServeGen](https://arxiv.org/pdf/2505.09999)
- **Not found**: any study benchmarking a tuned static cap against such controllers on small inference models. That
  comparison is this project's contribution, so its bar must be a tuned static gate, not an untuned one.

## Alternatives

| Controller | Wins when | Loses when |
|---|---|---|
| Rule-based modes with hysteresis (BALANCED, PROTECT, RECOVER; the plan) | the knob set is small and the safe direction is known, as here | thresholds are set without regard to the floor (below) |
| AIMD on a cap ladder (add one rung while slack, drop on violation, Clipper style) | one scalar knob and fast feedback | several interacting knobs, or noisy windows |
| Model-based (P4 profiles predict the cost) | the model captures the failure mode | queueing, not the slowdown, drives misses (P4) |
| Learned or bandit tuning | many knobs and long runs | few samples per window, hard attribution (design A09) |

The first two are one design here: the knob is a short ladder (background cap 2, 4, 8, and the strict gate always on), so
the plan's mode machine steps the cap one rung at a time. Profiles pick the ladder and the starting rung, not the
decision. Co-run admission stays off (ADR 005) and is a separate ablation.

## Realism checks against our own data

- **The 5% threshold sits on the floor.** The critical stream alone misses 4.6% on these seeds, so a plan default of "high
  risk above 5%" fires in about 40% of windows with no background work at all (binomial arithmetic for window sizes of 30
  to 375 offers), and the Wilson interval for 4 misses in 75 offers runs from 2% to 13%. A controller on that signal would
  sit in PROTECT. Fix: calibrate the P5 scenario deadline (or load) so the critical-only floor is under 1%, then 5% is a
  real signal; also act on the Wilson lower bound over the floor, not the raw ratio. The 50 ms scenario stays as the
  historical case, where the floor is the reported limit.
- **Few events per window.** At 15 requests per second a 5 s window holds about 75 offers, so the plan's 30 matured offers
  is a sound minimum; slow loop on window statistics, fast loop on queue depth and oldest slack, which need no samples.
- **In-flight batches cannot be stopped** (Tally, Berth), so a cap change helps only the next batch; with the cap at 2 a
  background batch is short, which is why a small cap is the cheap protective move.
- **Poisson is cleaner than production.** Bursty arrivals raise the floor and widen the gap between a fixed cap and an
  adaptive one. The trace generator has phase fields (a stream can start and end inside a run) but only Poisson and periodic
  arrivals, so quiet, high and quiet phases need no code, while a Gamma option (coefficient of variation 1, 2, 3 at the
  same mean rate) is a small addition.
- **Expected upside is bounded.** Static caps spanned about 87 to 120 background samples per second at this load (cap 2 to
  8), and cap 8 missed far too often under steady load. An adaptive cap can recover background work only in quiet phases,
  so a realistic gain over the best static cap is on the order of 10 to 20% more background at equal misses on phased load
  and about none on steady load (inference from the measured static points, not a measurement). A result at or near zero is
  a valid outcome.

## What changes in the plan

1. New P5.0: calibrate P5 scenarios first (critical-only floor against rate and deadline), choosing a deadline where the
   floor is under 1%, with the 50 ms case kept as the historical reproduction.
2. P5.2: the controller's signal is the Wilson bound of the window miss ratio over the floor plus a queue and slack fast
   path; the knob is the cap ladder under the strict gate; stronger protection acts at once, restoring is slow with
   cooldown.
3. P5.3: phased-load scenarios from the existing phase fields, a burstiness sweep (new Gamma arrival option), the
   frontier of misses against background work, the tuned static cap as the bar, and the stated outcome that matching the
   best static cap counts as a result.

Not verified: Heracles thresholds, GPUColo and Berth details beyond the summaries, how the cap ladder behaves under bursts,
and any gain from adaptation. Those are what P5 measures.

## Second look after P6: existing systems for sharing a GPU between critical and background work

Asked before a possible second attempt at the smart pieces. Search summaries only (extended and standard web search); the full papers were not read, so figures below are what the summaries state.

- **Hold background launches while critical work is in flight.** [Berth](https://arxiv.org/pdf/2611.25091) controls when the background process may submit kernels and reports meeting SLOs within a few points of running alone against 13 baselines (Orion, Tally, TGS, XSched among them) with 2.7 to 3.5 times their background throughput. Same idea as our strict gate, one level lower: it acts on kernel launches, we act on batch dispatch. It supports the P6 finding that a hold rule is a hard baseline.
- **Kernel-level preemption, slicing and interposition.** [Orion](https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf), REEF (named in the summaries, paper not opened), [Tally](https://export.arxiv.org/pdf/2410.07381), [real-time work-conserving scheduling](https://dl.acm.org/doi/10.1145/3768622), [LithOS](https://www.cs.cmu.edu/~csd-phd-blog/2025/lithos/), [Hummingbird](https://arxiv.org/pdf/2601.04071). They need a layer below the framework (kernel launch interception or slicing). Our controller only decides when whole batches start, so these are out of reach without a different architecture. Their reported weak spots (long background kernels raise preemption latency) are what a small background batch avoids.
- **Prediction-based placement and admission.** [Mosaic](https://arxiv.org/pdf/2610.07504) (kernel-level predictor with online admission control), [PairSight](https://arxiv.org/pdf/2610.23086), [iGniter](https://arxiv.org/pdf/2211.01713), [Mudi](https://dl.acm.org/doi/pdf/10.1145/3689031.3696074), [gpulets](https://www.usenix.org/conference/atc22/presentation/choi-seungbeom) and [Roomie](https://arxiv.org/pdf/2607.16784). This is the family our `interference` policy belongs to. iGniter and Mudi choose batch size together with the resource share, which our background batch bound and `mps_shares` approximate. None of the summaries compare against a tuned static cap.
- **Feedback control.** [ElasticSched](https://arxiv.org/pdf/2612.32288) controls command release and per-stream capacity jointly (edge GPU, Jetson Orin); [Heracles](https://research.google/pubs/heracles-improving-resource-efficiency-at-scale/) is the CPU original. Per-stream capacity maps to our stream priority and per-model MPS share.

What it changes. Nothing found contradicts the P6 result, and the strongest published design is a hold rule. The knobs a second attempt could still use at batch granularity are the hold rule itself, the background batch size, stream priority, the per-model MPS share (native Linux only) and joint control of them. Not found: a published comparison of a tuned static cap against a profile or feedback controller at batch granularity, so that remains this project's contribution. Evidence strength: thin (summaries, mostly other GPUs and workloads).

