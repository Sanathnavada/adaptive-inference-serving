# Adaptive Inference Serving

[Read the case study](https://sanathnavada.github.io/adaptive-inference-serving/).

The case-study website lives in `site/index.html`. Changes to `site/` on `main` are published automatically by the GitHub Pages workflow.

A single-host system that serves several real models on one or more NVIDIA GPUs and measures whether interference profiles and an SLO
controller beat simpler scheduling policies. An honest negative result is a valid outcome, and so far it is the outcome: see Results.

Design: [docs/design.md](docs/design.md). Build plan and acceptance: [docs/implementation_plan.md](docs/implementation_plan.md).
Names: the repository and the installed distribution are `adaptive-inference-serving`, the Python package is `adaptive_inference_serving` (under `src/`), and the command is `adaptive-inference-serving`.
Environment: [docs/environment.md](docs/environment.md). Project rules for contributors: [CLAUDE.md](CLAUDE.md).

## The question and the hypotheses

Requests come in two classes: **critical** (has a deadline) and **background** (can wait, but its progress is worth something). The lab asks whether, on a shared GPU,
1. directional solo and pair profiles of the models let a scheduler admit background work without costing critical deadlines, and
2. a bounded feedback controller keeps deadlines while recovering more background work than the best fixed limit.

Each is compared against strong simple policies (FIFO, round robin, least work, an ungated background, a static gate with a small background cap, a paced background) in the same scheduler, on the same seeded arrivals.

## How it is built

One CPU-only **controller process** and one CUDA **worker process** per GPU (or per model per GPU in `contexts` mode).
- The controller owns every piece of state (request ledger, queues, batching, policy, credits). A single scheduler thread is the only writer; HTTP and the benchmark are thin adapters that hand it messages.
- Workers only execute: one command per free slot, no queue, no policy. Execution modes are configurable: `serial`, `streams` (non-default CUDA streams in one process), `contexts` (one process per model), with MPS optional on native Linux.
- Every run writes an append-only journal and an immutable manifest; every reported number is recomputed from the raw files (`adaptive-inference-serving validate`). Time is one monotonic clock in integer nanoseconds.
- Models: ResNet-50, MobileNetV3-Large and a 6-layer transformer encoder with seeded random weights (performance only, never an accuracy claim).

## Quick start

Needs Python 3.12. Core has no third-party dependencies; torch is the optional `gpu` extra (the local venv borrows an install, see `docs/environment.md`), FastAPI and uvicorn serve the API.

```bash
uv venv --python 3.12   # then see docs/environment.md for the torch setup
.venv/bin/adaptive-inference-serving doctor --config configs/local.toml
.venv/bin/python -m unittest discover -s tests/unit
.venv/bin/python -m unittest discover -s tests/integration
```

A run on fake workers needs no GPU and is never performance evidence:

```bash
.venv/bin/adaptive-inference-serving run --config configs/fake.toml --scenario configs/scenarios/historical_15.toml --out runs/demo
.venv/bin/adaptive-inference-serving validate runs/demo
```

On a GPU, compare policies, serve the API on loopback, profile and rank execution modes:

```bash
.venv/bin/adaptive-inference-serving matrix --suite configs/suites/screen_local.toml --out runs/screen
.venv/bin/adaptive-inference-serving serve --config configs/local.toml --policy static_gate --out runs/serve1
.venv/bin/adaptive-inference-serving profile --help ; .venv/bin/adaptive-inference-serving select-mode --help
.venv/bin/adaptive-inference-serving report runs/screen ; .venv/bin/adaptive-inference-serving export runs/screen/<one run>
```

Policies: `fifo_serial`, `round_robin`, `least_work`, `uncontrolled`, `static_gate`, `paced`, `interference`, `controlled_gate`, `adaptive`.

## Results

Short version on the two devices measured (GTX 1650 laptop under WSL2; two RTX 3090 on a native Linux VM): a strict gate with a small background cap, chosen on calibration seeds, reached the
critical-only deadline floor wherever background work could cost a deadline, and neither the profile-driven `interference` policy nor the `adaptive` controller beat it. They stay supported, configurable options.
Priority, MPS and a background batch bound only matter when the background is ungated. Findings, numbers and limits are collected in
[docs/experiments/results_summary.md](docs/experiments/results_summary.md); per-experiment reports are in `docs/experiments/`, decisions in `docs/adr/`.

## Status, scope and limits

P0 to P6 are done and tested; P7 (a frozen final campaign on rented hardware) is not run. Open on the roadmap: the interference policy on two real cards (per-card profiles are built), the placement comparison, CUDA graphs, Nsight Compute and a Triton baseline. A one-card session script for a rented A100 or H100 is ready (`docs/experiments/p7_a100_plan.md`).
Not goals: LLM decoding, tensor or pipeline parallelism, multi-node, training, public serving. Results are evidence about the measured devices and workloads only; `serve` is loopback-only and has no authentication.
`tests/gpu` needs a real GPU and is never run during a timed benchmark. Raw run directories are not in the repository (`runs/` is ignored); `adaptive-inference-serving pack` archives them with checksums.
