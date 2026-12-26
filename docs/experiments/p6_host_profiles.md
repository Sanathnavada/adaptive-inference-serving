# P6 host profiles: where an RTX 3090 fills up and how much models slow each other (2x RTX 3090, native Linux VM)

Question: the GTX 1650 has 14 SMs and its batches fill all of them, so co-running models queued behind each other (P3.7, P4). The 3090 has 82. Does
a second model fit beside the first, and where does one stream alone stop getting faster? Method: three profile campaigns, each run once per card at the
same time (host `configs/profiles/`): the laptop recipe `local.toml` (126 runs per card, batches 4 to 16), a solo saturation sweep `host_sweep.toml`
(each model alone at every supported batch), and a large-batch campaign `host_scale.toml` (batches 16 to 128, solo and every pair, serial, streams and
contexts, 3 repeats, 6 s window). Same code, seeded weights, one run at a time per card. Raw: `~/archives/gpulab/p6_host_2026-12-26`.

Host: two RTX 3090 (82 SMs, 24 GB), driver 575.51.03 (CUDA 12.9, older than the listing said), torch 2.14.1+cu126 (the cu130 build the laptop uses needs a
newer driver), Ubuntu 22.04 VM, root, PCIe gen4 x8 through one bridge, 30 vCPUs. The two cards differ in power limit (350 W and 390 W) but their solo times agree
within 3%. Results from here come from a different torch build than the laptop's.

Valid to run both cards at once: 9 baseline cells re-run on card 0 alone with card 1 idle differ from the both-loaded baseline by a median of 0.3% (largest
4.0%).

## Saturation of one stream (solo, streams mode, p50 service and samples per second)

| Model | Small batch | Mid | Largest | Share of the best rate at the laptop batch |
|---|---|---|---|---|
| ResNet-50 | b8 7.8 ms, 976/s | b16 14.2 ms, 1101/s | b64 47.9 ms, 1326/s | about 74% (b8) |
| MobileNetV3 | b16 4.7 ms, 3147/s | b32 7.7 ms, 3999/s | b128 23.8 ms, 5283/s | about 60% (b16) |
| Transformer encoder | b8 2.4 ms, 2980/s | b16 3.7 ms, 3922/s | b64 10.5 ms, 5878/s | about 50% (b8) |

ResNet-50 stops gaining past about batch 16 (4 times the work for 20% more throughput). MobileNet and the encoder still gain at the largest supported size.
A plateau in one stream's throughput says the card is busy for that stream, not how much room a second stream could use: the pair runs answer that.

## Interference (victim p50 service time next to a saturating partner, over its solo time)

| Campaign and mode | Median | Worst |
|---|---|---|
| Laptop (GTX 1650), streams | 1.78x | 12.4x |
| Laptop, contexts | 1.75x | 3.42x |
| 3090 baseline (laptop batches), streams | 1.23x | 1.70x |
| 3090 baseline, contexts | 1.49x | 1.94x |
| 3090 large batches, streams | 1.47x (card 0), 1.46x (card 1) | 4.39x, 4.16x |
| 3090 large batches, contexts | 1.88x, 1.63x | 2.16x, 2.14x |

1. **At the laptop's batch sizes a 3090 does have room to overlap in streams mode** (median 1.23x against 1.78x), and streams beat contexts there (1.23x
   against 1.49x). The design expectation that streams win when kernels leave SMs idle holds on this card at small batches.
2. **At large batches the advantage shrinks and the tail returns.** The worst streams cases are a small MobileNet or encoder batch beside a ResNet-50 batch
   of 64 (4.4x and 3.8x): a big kernel takes the SMs and the small one waits. Contexts mode bounds the same pairs at about 2.1x (time slicing), the
   laptop's finding in miniature. Neither mode is dropped: which one fits depends on batch sizes and pairs, which is what `select-mode` reads.
3. **The pairs that hurt are the ones with ResNet-50 as partner;** MobileNet and the encoder beside each other overlap well.
4. **Card to card:** typical pairs differ by about 3% (largest 7% in streams); in contexts one cell differs by 26% (encoder b16 beside ResNet-50 b16,
   2.09x against 1.55x), so contexts cells on the two cards are not interchangeable without checking.

## Limits

- Interference is measured with a partner that saturates the card (closed loop), the worst steady case, not a bursty one.
- Medians are over cells, not weighted by how often a pair occurs.
- Batch caps in `configs/models_large.toml` (up to 64 and 128) are this host's choice; output equivalence at those sizes passed on card 0 only.
- The two cards run with different torch and driver versions from the laptop, so the laptop comparison is about the pattern, not exact times.
- Real SM occupancy is not measured: DCGM profiling refuses GeForce cards (error -33). Nsight is the source for that.

## Process note

The first large-batch campaign ran with the default 16 MiB request cap, so every request above that size was rejected while the runs still said complete;
about 37 minutes of both cards were lost. Now `run_live` marks a run that served nothing invalid, `gpulab profile` checks the finished campaign against its
plan (`check_campaign`, `--check-only`), and the host guard stops the pipeline on a failed check (`docs/rental_runbook.md`, guards).
