# P6 review: what the two-GPU work does and does not show (blind-spot pass after the 3090 campaign)

Re-read: `p6_host_plan.md`, `p6_host_profiles.md`, `p6_e4_design.md`, `p6_e4_e5_results.md`, the implementation plan P6 section, and the finished runs (55 sampled runs re-validated on the laptop with `gpulab validate`, all pass).

## Assumptions

| assumption | status |
|---|---|
| Both cards behave alike, so results from one card carry to the other | observed: cross-check median 0.3% (largest 4%); one contexts profile cell differs 26% between cards |
| Parallel profiling on both cards does not disturb timings | observed (cross-check) |
| The torch cu126 build on the host gives the same relative behaviour as the laptop's cu130 build | unchecked; absolute times are not compared across machines |
| One VM neighbourhood: no other tenant disturbed timing | unchecked; the host sampler logged clocks, power and throttle reasons for every run, the drift gate flagged one-off slowdowns, no throttling alert fired |
| Python garbage-collector stalls affect only the controller | inferred and fixed in `run_live`; serve mode and the earlier laptop campaigns were not re-measured |
| The ResNet-50 scenario is representative of "heavy" critical work | not verified; it is one model mix and one arrival shape |

## Other seats

- **A reader trying to prove it wrong.** Five held-out seeds and one separating scenario are thin. The tie between the tuned cap and the adaptive controller is therefore "no clear difference", not "equal". Seed 18803 misses 4% for every gated policy and also for the critical stream alone, so it says nothing about the policies.
- **Someone with different hardware.** The cards were underloaded by every MobileNet scenario because one stream leaves 30 to 40% of the SMs idle and uses about one issue slot in seven. A smaller or older GPU saturates sooner and may separate the policies in the scenarios that were flat here; the laptop did.
- **A maintainer.** Many one-off scenario and suite files accumulated (`p6_dual_phased*`, `*_tight*`, `*_hot*`). They document dead ends and are cheap, but a clean-up pass should collapse the four flat scenarios into one documented calibration note.
- **An operator.** Two chain failures cost idle time: a process-name check that fails for long names, and a monitor that expired unnoticed. The chain scripts now check by full command line, and a campaign check plus a stop-on-failure guard exist; the alert monitor still expires after 30 minutes and must be re-armed.

## Bias check

The scenarios were set from single-stream measurements, and I chose heavier ones after seeing flat results. That is legitimate for calibration but it means the one separating scenario was found by search, and the held-out comparison on it is the only evidence. The same stack ran each comparison, one timed run at a time, with seeds disjoint from calibration; nobody else checked the numbers.

## Realism

Closed-loop ResNet or transformer background is cleaner than real batch traffic. Real critical traffic is bursty and multi-model, and real tenants share the card.

## Outside evidence (one pass, search summaries and abstracts only)

- MPS raises utilisation and parallelism over time-slicing but does not isolate latency; with default settings a heavy process can hurt others, and a per-process SM cap is the usual fix. An RTX 3090 study found MPS still adds intra-SM contention, mostly to the inference side. This fits our result (MPS beat plain contexts, did not beat gated streams) and suggests testing an SM cap next ([Characterizing Concurrency Mechanisms](https://arxiv.org/pdf/2110.00459)).
- Stream priority only orders dispatch, it does not preempt running blocks; an NVIDIA test shows a large benefit over equal priority and a ceiling compared with an SM partition ([Tally](https://arxiv.org/html/2410.07381v3), [green contexts](https://developer.nvidia.com/blog/control-how-your-gpu-shares-work-with-green-contexts/?type=Games)). This fits our 5.7% to 3.1% and supports keeping `green_contexts` as a supported, untested option.
- I found no published p99 comparison of MPS against time-slicing for pure inference, so the local measurement stands as the nearest evidence.

## Findings

Must fix now: none that invalidates a result.

Add to the plan:
- P6.6 (the interference policy on two cards): make the profile store per device, then run the interference policy and the co-run admission against the cap in the ResNet scenario, where co-running has something to win. Also combine the background batch bound (E6, the cheapest lever found) with the strict gate; it was tested with an ungated background only. The per-process MPS share is built (`mps_shares`) and measured (worse than the gate).
- P6.5 (clean-up): fold the flat scenarios into one calibration note; keep the files.
- Serve mode needs the same garbage-collector treatment (freeze after start, tuned thresholds) or a measurement showing it is not needed.
- P7 final campaign: choose scenarios by the floor and a load that makes background work cost deadlines, using the calibration rule, on both devices; do not reuse the flat loads.

Known limits: placement comparison not run (every placement fits, and the busy phase needs both cards); Nsight Compute did not run on this driver; CUDA graphs, Triton and FP16 behaviour beyond the occupancy probe were not run; contexts mode has no cap calibrated on the ResNet scenario.
