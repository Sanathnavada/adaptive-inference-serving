# Prior experiments (immutable originals)

Originals stay in `/home/sanath/archives/gpu-interference` (not copied into this repo). Nothing there is modified.

| File | Purpose |
|---|---|
| `bench.py` | One process per model, closed loop. Seed 0, random weights. ResNet-50 batch 8 FP32, MobileNetV3-Large batch 16 FP32, `TransformerEncoder(TransformerEncoderLayer(512, 8, 2048, batch_first=True), 6)` batch 8, length 128, FP16. Output `[B, S, 512]`. |
| `run.py` | Solo and pairwise runs, 20 s, 3 shuffled repeats (`results/20261224-123807`). |
| `protect.py` | MobileNet open-loop Poisson (critical) plus ResNet closed loop (background); policies critical_only, shared, gated, throttled (`protect_results/`). Gate reads arrived/completed counts through shared memory. 30 s windows, 3 repeats, 15/25/40 req/s, 50 ms target. |
| `protect_results/REPORT.md` | Results quoted in `docs/design.md` section 3. |

Environment of record: GTX 1650 4 GB, driver 621.47, WSL2, Python 3.12, torch 2.14.1+cu130.

Known limits stated by the original report: one model pair, one background batch size, no overlap profiling,
a 150 ms arrival-publication gap suspected in one gated run (P0.4 must measure it), power and thermal clock drop
when the background runs (about 1740 to 1755 MHz down to 1590 to 1640 MHz).

Settings to carry into the new encoder model: `batch_first=True`, 6 layers, 8 heads, d_model 512, FFN 2048,
default ReLU and post-norm, eval mode, FP16.
