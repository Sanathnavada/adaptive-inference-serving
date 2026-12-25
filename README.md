# CoServe: Adaptive GPU Inference Lab

Multi-model GPU serving, interference-aware scheduling and SLO-aware control, built to measure what each
actually buys over simpler policies. Design: [docs/design.md](docs/design.md). Build plan: [docs/implementation_plan.md](docs/implementation_plan.md).
Environment notes: [docs/environment.md](docs/environment.md).

```bash
uv venv --python 3.12   # then see docs/environment.md for the torch setup
.venv/bin/gpulab doctor
.venv/bin/python -m unittest discover -s tests/unit
```

```bash
.venv/bin/python -m unittest discover -s tests/integration
.venv/bin/gpulab run --config configs/fake.toml --scenario configs/scenarios/historical_15.toml --out runs/demo
.venv/bin/gpulab validate runs/demo
```

Serve the API on loopback and run a policy matrix:

```bash
.venv/bin/gpulab serve --config configs/local.toml --policy uncontrolled --out runs/serve1
.venv/bin/gpulab matrix --suite configs/suites/screen_local.toml --out runs/screen
.venv/bin/gpulab calibrate-pace --suite configs/suites/screen_local.toml --scenario configs/scenarios/smoke_mixed.toml --out runs/pace_cal
.venv/bin/gpulab export runs/screen/smoke_mixed__static_gate__rep0
```

Status: P0 (doctor), P1 (contracts, config, traces, ledger, journal, accounting, validation, fake runs) and P2
(real model execution: seeded models with weight hashes, stream-slot backend with event completion and no hot-path
device sync, measured memory plan, spawned CUDA workers with a bounded IPC supervisor, CUDA lab) are done and tested on
the local GTX 1650. P3 (queues, batching, single-writer scheduler actor, six baseline policies, live service, HTTP API, suite runner) is
implemented and tested, including the `contexts` mode (one worker process per model) and a per-class stream priority
option. Benchmarks can also drive the service over loopback HTTP (`--ingress http`), an interrupted run keeps its
evidence as a `partial` run, and `gpulab export` writes CSV views. Pace calibration matches the gated rate on the real GPU within about 4% on median (see CLAUDE.md section 11). Fake runs are labelled
`cpu_fake` and are never performance evidence. First finding: extra CUDA streams gave no throughput gain on this
laptop GPU (see `docs/experiments/cuda_lab.md`).

P4 (profiles and interference-aware scheduling) is built: `gpulab profile` measures solo and pair costs per execution mode
into an immutable, device-fingerprinted store, the `interference` policy uses it to admit background work and bound the
background batch size, `gpulab select-mode` ranks modes for a workload and `gpulab profile-check` compares predictions
with held-out runs. The held-out GPU comparison against the simpler policies showed the profile predicts well but the first admission rule loses to a tuned static gate (`docs/experiments/p4_evaluation.md`). A queue-aware rule cut misses from 24% to 8% but still loses to a static gate with background batch 2 at matched background work (`docs/experiments/p4_evaluation_v2.md`, ADR 005), so the strict small-cap gate is the baseline for P5. P5.0 (scenario calibration, `docs/experiments/p5_scenario_calibration.md`) and P5.1 (window measurements, the controlled gate and the harness quality gates, `docs/experiments/p5_1_gate_checks.md`) are done. P5.2 built the `adaptive` controller (`docs/experiments/p5_2_control_loop.md`) and P5.3 compared it with fixed caps on held-out seeds: it did not beat the best fixed cap on this GPU (`docs/experiments/p5_3_results.md`, ADR 006), so the strict gate with a calibration-chosen cap is the default and `adaptive` stays a supported option. A crashed worker can be restarted (off by default). P6 and P7 need the rented two-GPU host (`docs/rental_runbook.md`).
