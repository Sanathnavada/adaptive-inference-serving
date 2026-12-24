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

Status: P0 (doctor) and P1 (contracts, strict config, deterministic traces, ledger, journal, accounting, validation,
fake-worker runs) done on CPU. P2 (real model execution on the GPU) is next. Fake runs are labelled `cpu_fake` and are never
performance evidence.
