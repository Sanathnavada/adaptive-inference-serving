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
```

Status: P0 (doctor), P1 (contracts, config, traces, ledger, journal, accounting, validation, fake runs) and P2
(real model execution: seeded models with weight hashes, stream-slot backend with event completion and no hot-path
device sync, measured memory plan, spawned CUDA workers with a bounded IPC supervisor, CUDA lab) are done and tested on
the local GTX 1650. P3 (queues, batching, single-writer scheduler actor, six baseline policies, live service, HTTP API, suite runner) is
implemented and tested, including the `contexts` mode (one worker process per model) and a per-class stream priority
option; a few P3 leftovers remain (see CLAUDE.md section 11). Fake runs are labelled
`cpu_fake` and are never performance evidence. First finding: extra CUDA streams gave no throughput gain on this
laptop GPU (see `docs/experiments/cuda_lab.md`).
