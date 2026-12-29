# Results summary: what the measurements say, in one place

Question the project asked: can measured interference profiles and an SLO controller beat strong, simpler scheduling policies on deadline-compliant throughput while keeping useful background progress?
Short answer on the two devices measured (a GTX 1650 laptop under WSL2, and two RTX 3090 on a native Linux VM): **no. A strict gate with a small background cap chosen on calibration seeds
reached the critical-only floor in every scenario where background work could cost a deadline at all, and nothing built on top of it beat it.** That is a valid result, not a tuned-away one.
Details, setups and limits are in the linked reports; this page only collects the findings and says what each one covers.

Critical miss percent is the share of deadline-bearing critical requests that finished late or not at all, median over seeds with min to max in brackets. The floor is the critical stream alone, no background work.

| Question | Device | Finding | Report |
|---|---|---|---|
| Do extra CUDA streams overlap models? | GTX 1650 (14 SMs) | No gain in any test: the kernels fill the device. | `cuda_lab.md` |
| Is the new contexts runner better than the archived code? | GTX 1650 | No. Same gate, same arrivals, overlapping ranges; the earlier gap was arrival draws, window length and a stepping wall clock. | `prior_comparison.md` |
| Does the profile predict service time? | GTX 1650 | Yes, p50 error 1 to 7%. | `p4_evaluation.md`, `p4_profiles.md` |
| Does the interference rule beat a static gate? | GTX 1650 | No. First rule 24% misses (streams) against 11% for the gate with background batch 4. Queue-aware rule 7.7% against 4.3% for the gate with batch 2 at the same background rate; floor 3.6%. | `p4_evaluation_v2.md`, ADR 005 |
| Does the adaptive controller beat the best fixed cap? | GTX 1650 | No. 9 to 21% less background work, no fewer misses (steady 150 ms: adaptive 1.3% against cap 4 0.7%). | `p5_3_results.md`, ADR 006 |
| Does staged background execution with a hold, or a rate-scheduled cap, beat the best fixed cap? | GTX 1650 | Only on a shifting load where the best cap changes by phase: staged cap 4 gave about 10% more background at no more misses; the scheduled cap about 21% more at 0.8 points more misses; adaptive and unstaged cap 8 lost. On steady and phased loads staging was mixed or no better than a fixed cap 4. | `p5_4_results.md`, ADR 007 |
| Which scenarios can separate policies at all? | GTX 1650 | Only light load with an 80 to 120 ms deadline; at 50 ms the floor itself misses 4 to 5%. | `p5_scenario_calibration.md` |
| How much do models slow each other on a bigger card? | 2x RTX 3090 | Median pair slowdown 1.2 times in streams mode against 1.8 on the laptop; contexts 1.5 times. | `p6_host_profiles.md` |
| Does a gate cap still win on two cards? | 2x RTX 3090 | Yes. ResNet-50 critical stream: cap 16 0.0% (0.0 to 4.4) with 4748 background samples per second; adaptive 0.0%, 4529; least work and round robin 1.5%, about 3270; ungated 5.7%, 3706. Floor on the same seeds: 0.0, 0.0, 0.3, 4.1, 0.0. | `p6_e4_e5_results.md` |
| Do stream priority, contexts mode, MPS or a background batch bound matter? | 2x RTX 3090 | Only when the background is ungated. Priority 5.7% to 3.1%; MPS rescues contexts mode (15.5% to 4.1%); bounding the background batch at 8 samples gives 3.7% and 44% more background work. Under the gate they change nothing. A uniform MPS SM limit on every worker is harmful (64 to 80% misses); a limit on the background worker only helps misses but costs more background work than the gate. | `p6_e4_e5_results.md` |
| How full are the cards? | 2x RTX 3090 | One stream back to back keeps SMs active 33 to 70% of the time and uses 5 to 15% of issue slots, so there is room beside it that models only partly use. | `p6_host_profiles.md` |
| Does splitting one model across two cards pay? | 2x RTX 3090 | No: 1.3 to 1.4 times slower than one card, copies go through host memory. Out of scope. | ADR 004 |

## What the pattern says

- **Where the strict gate wins.** It keeps background batches away from waiting critical work, which removes the main cause of misses (critical requests queuing behind a co-running batch). Prediction, control and
  priority all address the same cost after it has been paid; the gate avoids paying it.
- **Why prediction did not help.** The profile was accurate. The misses came from queueing, not from a wrong service-time estimate.
- **Where the other pieces should still win (hypotheses, untested).** Co-running on a card with spare compute for a critical stream whose batches are short against its deadline; a controller on traffic whose best cap changes by more
  than one rung inside a run (tested on the laptop in P5.4: a feedforward cap and the staged hold gained a little, the feedback controller did not). The 3090 scenarios here never made the busy phase hard enough to test either, and most of them never missed a deadline at all.
- **Modes are device facts, not winners.** `serial`, `streams` and `contexts` swap places between the laptop and the 3090s, which is why they stay configurable and `adaptive-inference-serving select-mode` ranks them from a measured profile.

## Limits that apply to every row

- Two devices, three models with random seeded weights (performance only), five held-out seeds per comparison, medians of five blocks without significance tests.
- Smooth or simply phased open-loop traffic and a closed-loop background; real traffic is burstier.
- The laptop reports no clocks or throttling under WSL2; the 3090 host ran a different torch build (cu126) than the laptop (cu130).
- Not run: the interference policy on two cards (it took a single profile then; per-card profiles are built since, tested on fake workers only), the placement comparison, CUDA graphs, Nsight Compute, a Triton baseline, and a frozen final campaign on a second rental.
