# P6 review: what the two-GPU work does and does not show (blind-spot pass after the 3090 campaign)

Re-read: `p6_host_plan.md`, `p6_host_profiles.md`, `p6_e4_design.md`, `p6_e4_e5_results.md`, the implementation plan P6 section, and the finished runs (55 sampled runs re-validated on the laptop with `adaptive-inference-serving validate`, all pass).

## Assumptions

| assumption | status |
|---|---|
| Both cards behave alike, so results from one card carry to the other | observed: cross-check median 0.3% (largest 4%); one contexts profile cell differs 26% between cards |
| Parallel profiling on both cards does not disturb timings | observed (cross-check) |
| The torch cu126 build on the host gives the same relative behaviour as the laptop's cu130 build | unchecked; absolute times are not compared across machines |
| One VM neighbourhood: no other tenant disturbed timing | unchecked; the host sampler logged clocks, power and throttle reasons for every run, the drift gate flagged one-off slowdowns, no throttling alert fired |
| Python garbage-collector stalls affect only the controller | inferred and fixed in `run_live` and in serve mode (freeze after start, idle sweep); the earlier laptop campaigns were not re-measured |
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
- Serve mode garbage-collector treatment: done (freeze after start, idle sweep; `p6_e4_design.md`). Flat P6 scenarios: indexed in `p6_e4_e5_results.md`; all findings collected in `results_summary.md`.
- P7 final campaign: choose scenarios by the floor and a load that makes background work cost deadlines, using the calibration rule, on both devices; do not reuse the flat loads.

Known limits: placement comparison not run (every placement fits, and the busy phase needs both cards); Nsight Compute did not run on this driver; CUDA graphs, Triton and FP16 behaviour beyond the occupancy probe were not run; contexts mode has no cap calibrated on the ResNet scenario.

## Review of the serve-mode collector guard and the documents

Re-grounded against the code (`serving/gc_guard.py`, `service.py`, `bench/live.py`), the design and the plan. Findings:

- **Must fix now (done).** `run_live` and the new serve guard would have been two copies of the freeze, threshold and pause-monitor code; both now use `GcGuard`. A sweep's own pause is not counted as a pause a request suffers.
- **Assumption, observed.** Freezing makes a full collection cheap when the working set is small (53 ms to 0.2 ms on a 300 000 object heap). Serve mode drops finished ledger rows, so the working set is small.
- **Assumption, inferred and untested.** The 30 s idle interval and flat memory over days. A long serve run on real GPUs is the test; until then the interval is a config value, not a tuned one. A request arriving during a sweep waits for it; with a frozen heap that is sub-millisecond, but a service with a huge unfrozen working set would not get that.
- **Seat: operator in an incident.** Status now shows the pause and sweep counters, so a latency complaint can be checked against collector pauses first.
- **Seat: a larger problem.** Frozen objects are never collected until `stop`; anything created before the freeze and later dropped stays in memory. Startup objects are the models, config and registry, which live for the process, so this is accepted.
- **Bias.** The micro-measurement and the fake-backend serve check were made by me on one machine; the fake backend does not allocate like real tensor descriptors. Known limit, recorded above.
- **Test stability.** `test_live_fake.py` failed once in a full pass and passed nine reruns; the failing test was not captured and stays unidentified. Add to the plan: capture the failing test name when it recurs (P7 harness tidy-up).
- **Documents.** The README now states problem, hypotheses, architecture, commands, requirements, results and limits; `results_summary.md` collects every finding with its report. Every number in the summary was checked against the linked report. Not verified: the 50 ms laptop floor figure (4 to 5%) is taken from the P5.0 report without a re-read of its raw runs.
- **Sources.** [Close](https://making.close.com/posts/taming-the-python-gc/), [Rippling](https://www.rippling.com/blog/the-garbage-collector-fights-back), [Instagram](https://instagram-engineering.com/dismissing-python-garbage-collection-at-instagram-4dca40b29172) (search summaries and one engineering post each; thin evidence for the idle-sweep pattern itself, which no source evaluated).

## Where the rental time went, and why the interference policy did not run

The host ran about nine hours and cost about 3.8 dollars. The narrow result is mostly not a budget limit. Findings:

- **Lost to an unchecked limit.** The first sweep and scale passes served no request: the config's `max_request_bytes` was smaller than the larger
  batches, so every request was rejected and the runs still looked finished. Campaign checks now stop a stage whose runs served nothing.
- **Lost to load search.** About two hours went on finding a load that costs deadlines on the 3090s, because the loads were first set from laptop
  numbers. P7 derives the load from a measured solo batch time and queueing theory instead (`p7_a100_plan.md`).
- **Idle gaps.** Cards sat idle between stages while the next one was prepared by hand; the stages are now one scripted pipeline.
- **The interference policy.** It did not run on two cards for a code reason, not for time: one cost model and one fingerprint (see the plan, P6.6
  gap). Per-card profiles were recorded on the host, so the profile side was ready. This is fixed in code and untested on real cards.
- **Consequence for the conclusions.** Statements that the strict gate was never beaten hold for the policies that ran on these cards. They say
  nothing about the interference policy on a roomier or two-card setup.
