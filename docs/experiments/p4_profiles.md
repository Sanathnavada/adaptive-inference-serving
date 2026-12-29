# Local interference profiles (GTX 1650, WSL2)

Question: how much does a model slow down when another model's batch runs at the same time, in each execution mode, and
is that measurable well enough to drive admission? Method: `adaptive-inference-serving profile --profile configs/profiles/local.toml`,
3 models with 2 batch sizes each (ResNet-50 4 and 8, MobileNetV3 8 and 16, encoder 4 and 8), resident input, one run per
(mode, size combination), 8 s window after 2 s warmup, 3 repeats, seeds 9000+. Background streams are closed loop so
both models are always busy. A batch counts as co-run when another batch overlapped at least half of its service
interval. Raw runs and the store are in `~/archives/gpulab/profile_local_2026-12-25` (`runs/`, `profile.json`). All 66
records have high confidence (3 repeats, at least 100 observations). Repeat spread (max to min over median p50) is 1.1% median and 13%
worst across the 42 cells.

The first pass of 50 runs overlapped another program using up to 6 of 8 CPU cores and was discarded and re-run on a
quiet machine (`runs/*.attempt-shared-machine` and `profile.shared-machine.json` keep it). Inflation there reached 3 times
(MobileNet alone, 55 ms against 18.5 ms) and 6 times in one cell.

Victim service time in ms, p50 / p95 (alone, then with the partner running):

| Victim | Alone | streams with partner | contexts with partner |
|---|---|---|---|
| MobileNet x16, partner ResNet x8 | 18.5 / 19.4 | 61.0 / 62.3 | 40.9 / 46.7 |
| MobileNet x16, partner ResNet x4 | 18.5 / 19.4 | 38.8 / 41.1 | 32.5 / 38.3 |
| ResNet x8, partner MobileNet x16 | 46.4 / 47.0 | 60.9 / 61.9 | 75.9 / 81.4 |
| ResNet x4, partner MobileNet x16 | 24.2 / 26.3 | 33.7 / 34.6 | 42.2 / 48.8 |
| MobileNet x16, partner encoder x8 | 18.5 / 19.4 | 143.9 / 145.2 | 56.6 / 82.1 |
| Encoder x8, partner MobileNet x16 | 134.1 / 135.0 | 144.0 / 145.4 | 189.4 / 203.3 |

Findings:
1. **Streams run the two batches in lock step.** Both victims finish at nearly the same time (61.0 and 60.9 ms for
   MobileNet x16 with ResNet x8; 144 ms for both with the encoder). That is close to the sum of the two solo times
   (18.5 + 46.4 = 64.9 and 18.5 + 134 = 152.6), so the pair gains little from sharing the device. It is consistent with
   no SM overlap and kernel-level interleaving; it is inferred, since WSL has no profiler (design 4.2.1).
2. **Contexts favor the short job and make the long one pay.** MobileNet x16 slows 2.2 times (against 3.3 in streams)
   while ResNet x8 slows 1.65 times (against 1.3 in streams). This matches the driver time-slicing between processes
   (inferred; design 4.2.1). The effect is asymmetric, so a profile must be directional.
3. **A smaller background batch protects the critical batch in every mode.** MobileNet x16 against ResNet x4 is 38.8 ms
   (streams) and 32.5 ms (contexts) against 61.0 and 40.9 with ResNet x8. This is the background batch quantum the
   interference policy chooses; the held-out comparison tests whether it beats a static cap.
4. **Solo costs are tight on a quiet machine** (p95 within about 5% of p50, controller overhead about 0.9 to 1.1 ms),
   so the solo p95 is a usable base for deadlines.
5. **Mode ranking is workload dependent.** For MobileNet x16 critical at 50 ms against ResNet x8 background, only
   `contexts` keeps the co-run p95 (47.6 ms with overhead) under the 48 ms budget; against ResNet x4 all three modes
   do. This is the input to `adaptive-inference-serving select-mode`. One GPU, one driver and WSL2: native Linux and larger GPUs repeat it in
   P6.
