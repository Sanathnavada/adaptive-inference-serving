# Review after P0 to P3: evidence and proposed plan changes

Scope: what the first four phases measured on the GTX 1650 (WSL2), checked against `design.md` and
`implementation_plan.md`. No Fixed requirement needs to change. Everything below is a Recommended-level proposal
awaiting owner approval; none is applied to the design docs yet. Raw data: `~/archives/gpulab/screen_local_2026-12-24`
and `experiments/cuda/results/`.

## 1. What was measured

Screening suite (`configs/suites/screen_local.toml`): MobileNetV3 b16 critical, Poisson 15 req/s, 50 ms target, over
ResNet-50 b8 background at 12 req/s offered (about 90 samples/s). 12 s windows, 3 repetitions, 24 runs, none invalid.
Each cell is the median over repetitions, with the min to max range.

| policy | critical miss % | critical p50 ms | critical p95 ms | background samples/s |
|---|---|---|---|---|
| critical alone (uncontrolled) | 4.4 (2.7 to 7.1) | 23.6 | 49.4 | n/a |
| fifo_serial | 78.8 (64.6 to 86.9) | 129.0 | 344.2 | 91.2 |
| uncontrolled | 62.2 (48.3 to 66.9) | 67.3 | 241.9 | 92.0 |
| paced (rate matched to gate) | 60.3 (48.3 to 66.2) | 64.3 | 183.2 | 83.2 |
| static_gate | 41.7 (41.5 to 43.1) | 43.8 | 72.3 | 91.2 |

Critical queue wait under `static_gate` is 0.2 ms median (57 ms p95); execution median is 24.6 ms.

## 2. Findings

1. **Arrival-aware gating reproduces the historical direction.** It cuts misses from 62% to 42% at almost no
   background cost (91.2 against 92.0 samples/s), and pacing to a similar background rate does not help (60%). This
   matches the old experiment (62% to 20%, pacing 59%). Uncontrolled matches it too (62% against 62%).
2. **The absolute gated miss rate is worse than history (42% against 20%), and the serving path explains most of it.**
   Critical alone has p50 24 ms here against 18.3 ms before. The extra 5 to 6 ms is host to device copy (2.2 ms),
   batch assembly and IPC (1.5 to 2 ms), and result extraction. The gated body sits at 40 to 50 ms, so a 5 ms shift
   pushes a large share over a 50 ms deadline. Medians are similar to history (43.8 against 41.2 ms); the miss rates
   differ because of where the 50 ms line falls. Section 5 tests this and corrects it: the overhead explains only part of the gap.
3. **Extra streams give no overlap and stream priority gives no protection** on this GPU under WSL2
   (`docs/experiments/cuda_lab.md`). With two slots, the system is effectively time-shared. The scheduler's value here
   is in admission timing, not in extracting concurrency.
4. **GPU clocks move a lot** (SM clock between 1335 and 1785 MHz while a run was active, with power and thermal limits). Burn-in before each
   window cut the critical-alone miss from 20% to about 4 to 14% in single runs. Keep it, and record clocks per run.
5. **One unexplained multi-second stall** in 2 of 12 timed runs of the priority experiment (suspected WSL or GPU
   stall). The run quality gates (generator lag, scheduler health) should catch this in real runs; confirm they do.
6. **Code against the new `CLAUDE.md`:** conforming except small gaps fixed this session (type hints, error text).
   Known gap that remains: serve-mode ledger and journal retention is unbounded.

## 3. Research notes

- Stream priority is a block-scheduler preference, not preemption; running blocks keep their SMs
  ([NVIDIA forum](https://forums.developer.nvidia.com/t/how-high-priority-stream-preemption/78183)). Our measurement agrees.
- Related work still fits the design: [USHER, OSDI 2024](https://usenix.org/system/files/osdi24-shubha.pdf)
  (interference-aware batch, replication and placement) and
  [interference-aware batch scheduling, Dec 2025](https://arxiv.org/pdf/2512.18725v1) (not read in full). I found no
  head-to-head of streams against time-slicing for multi-model SLOs, so that gap stands.
- Default GPU time-slicing is incompatible with MPS (compute mode differs). Time-slice length is an undocumented
  `nvidia-smi compute-policy` setting; do not rely on it.

## 4. Proposed changes (need approval)

| # | Change | Why | Docs touched |
|---|---|---|---|
| 1 | Derive deadlines from the measured serving-path solo p95 (for example 2.5x to 3x), keep 50 ms only as a labelled historical reproduction | finding 2; design section 10 already asks for device-specific SLOs | implementation plan P4, P5; scenarios |
| 2 | Add a `resident_input` fixture mode (input already on device) so the historical boundary can be reproduced and the serving overhead measured separately | design 6.1 lists both boundaries; only host input exists | plan P3; `runtime/` |
| 3 | Bring the `contexts` runner (`experiments/contexts/runner.py`) and P0.4 reproduction forward to before P4 | separate processes may time-slice differently from streams; needed to explain finding 2 and to test F-03 | plan P0.4, P6 |
| 4 | Record in design 4.2 and ADR A01 that streams and priority gave no overlap locally; reframe the P4 hypothesis: on this GPU the interference policy is mainly a better gate (predicted residual blocking plus a background batch quantum), and true co-run benefit is tested on the rented host | finding 3 | design 4.2, 7.3; plan P4 |
| 5 | Make the background batch quantum (small sample-level background batches) a first-class P4 and P5 lever, with its own sample-level scenario | the non-interruptible background batch sets the floor on critical wait | plan P3 scenarios, P4, P5 |
| 6 | Bound serve-mode retention (ledger and journal rotation) before any long serve run | design rule 4 | plan P3 |

Nothing here weakens a Fixed requirement. If approved, I apply 1 to 6 to the design docs with one ADR, then start P4
with items 2 and 3 first.

## 6. Update: every mode through the serving runtime (P3.7)

Same historical shape (MobileNet critical, Poisson 15/s, 50 ms; closed-loop ResNet-50 background), resident input, one
shared trace per seed (15000 to 15002), order shuffled per seed, one GPU job at a time, 24 runs all complete and
validated. Medians with min to max, critical miss rate and critical p50:

| Mode and policy | miss % | p50 ms | background samples/s |
|---|---|---|---|
| streams, critical alone | 3.7 (3.2 to 4.6) | 22.1 | n/a |
| contexts, critical alone | 3.8 (3.6 to 4.1) | 22.7 | n/a |
| streams, uncontrolled | 87.0 (84.0 to 97.3) | 150.8 | 133 |
| streams, static_gate | 34.8 (33.7 to 44.4) | 44.3 | 128 |
| streams with critical priority -3, uncontrolled | 88.7 (86.0 to 96.9) | 163.4 | 133 |
| streams with critical priority -3, static_gate | 41.4 (30.9 to 43.3) | 45.9 | 128 |
| contexts, uncontrolled | 57.5 (54.3 to 61.3) | 60.0 | 127 |
| contexts, static_gate | 17.3 (14.6 to 24.5) | 41.7 | 125 |

Reading, for this GTX 1650 under WSL2 only: the contexts ordering of the P0.4 reproduction holds through the real serving
runtime (gated 17.3 against 34.8, uncontrolled 57.5 against 87.0), so it is not an artifact of the experiment runner.
Stream priority at the highest local level did not help (gated 41.4 against 34.8, within the run-to-run spread), consistent
with priority being a block-scheduling preference that cannot preempt a running block (design 4.2.1). Background
throughput is within about 5% across modes. Three seeds, one device: orientation, not a general claim; P4 profiles
these modes per device and P6 repeats them on the rented host.

## 5. Update: P0.4 reproduction (separate processes against the serving runtime)

The historical shape (MobileNet b16 Poisson 15 req/s, 50 ms; ResNet-50 b8 closed-loop background) was run on the new
`contexts` runner (`experiments/contexts/runner.py`, two spawned processes, driver time-slicing) and on the serving
runtime (`streams`, resident input so the copy cost is excluded), same trace per seed, 3 seeds, order shuffled per seed,
20 s windows. All 18 runs complete and valid. Raw data: `~/archives/gpulab/p04_reproduction_2026-12-24`.

| condition | critical miss % (range) | p50 ms | p95 ms | background samples/s | critical exec p50 / p95 ms |
|---|---|---|---|---|---|
| contexts, critical alone | 1.9 (0 to 3) | 18.3 | 40.0 | n/a | 17.7 / 22.8 |
| contexts, shared | 57.1 (55 to 60) | 63.3 | 163.8 | 129 | 42.0 / 48.2 |
| contexts, gated | 15.6 (15 to 19) | 39.8 | 64.9 | 129 | 28.5 / 44.1 |
| streams, critical alone | 3.1 (3 to 3) | 20.7 | 44.4 | n/a | 19.8 / 25.8 |
| streams, uncontrolled | 89.5 (85 to 97) | 170.3 | 595.2 | 132 | 61.7 / 64.3 |
| streams, static_gate | 42.0 (41 to 45) | 46.4 | 76.9 | 122 | 22.4 / 60.2 |

Findings:
1. **The historical result reproduces** on the new pipeline (the 20 against 16 gap is explained in `docs/experiments/prior_comparison.md`: same behavior at identical arrivals, with wall-clock steps inflating the archived numbers; history: 1.6, 62, 20% misses; 15.4 background it/s against
   129 samples/s here, which is 16 it/s). The earlier "publication gap" suspicion is not seen: arrival publish lag
   had p99 under 4 ms in all contexts runs.
2. **Finding 2 above is only partly right.** With the host copy removed, the serving path costs about 2.4 ms over the
   historical solo path (p50 20.7 against 18.3 ms), but gated misses are still 42% against 15.6%.
3. **Separate contexts isolate the critical model better than streams in one context.** When the background runs,
   critical execution is 42 ms with contexts and 62 ms with streams, and uncontrolled sharing collapses with streams
   (89% misses, p50 170 ms) while contexts degrade to 57%. A gate in the same context cannot interrupt an issued
   background batch, so its tail (p95 execution 60 ms) is the whole remaining batch; with separate contexts the driver
   time-slices and the critical process runs sooner. This is observed, not profiled: the mechanism is inferred.
4. The 0.0 to 3.7 ms generator and publish lags show the arrival path is not the cause in either runtime.

Consequence: design A01 assumed one context per GPU with stream slots as the default and separate processes only as a
comparison. On this GPU the separate-process arrangement protects critical work far better. Change 7 (approved): add `contexts` as a serving execution mode, one worker
process per model per device, the controller keeping the single queue, credits and policy, with `streams` retained as the
comparison. The owner approved it as an additional supported mode (not a replacement for streams): see ADR 002 and ADR 003,
which also covers why streams stays supported and how the mode is chosen per device.

Transport cost (`scripts/http_overhead.py`, sequential MobileNet b16 requests, 200 each, GPU idle): direct service path
p50 22.9 ms, HTTP with digest output 24.7 ms, HTTP with tensor output 25.7 ms. HTTP adds about 1.8 to 2.8 ms.
