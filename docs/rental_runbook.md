# Rental runbook (P6 and P7)

For the owner who rents the two-GPU host. Everything below is prepared on the laptop; nothing here was run on a dual-GPU
host. Costs are estimates from local run times, not prices.

## 1. Choose the host

Required: two NVIDIA GPUs of the same SKU, native Linux (not WSL2, not a shared virtual GPU), root or sudo for Nsight
tools, a driver that supports CUDA 13 wheels (`torch 2.14.1+cu130` is pinned; if the driver is older, install the matching
cu12x wheel and record it in `docs/environment.md`), at least 8 CPU cores, 32 GB RAM, 50 GB free disk, outbound access to
the PyTorch wheel index. The models are small (together about 1 GB resident), so GPU memory is not the constraint; the
restricted-placement experiment imposes an explicit software memory cap and is labelled as such.

Prefer a host that lets you stop it between sessions. Nothing in this repository needs a permanent service.

## 2. What the time goes into

One timed run takes its window plus about 22 s (start, warm-up, drain, cooldown), measured locally. Plan from run counts:

| Block | Runs (local counts) | Roughly |
|---|---|---|
| Preflight, doctor, dual tests (`tests/gpu/test_dual.py`) | | 0.5 h |
| Profile each GPU (solo and pair, every mode) | about 130 runs of 12 s | 1 h per GPU, parallel only if timings are not compared |
| Floor and cap calibration for the chosen scenarios | about 30 runs | 0.5 h |
| E4 dual routing: 5 policies x 5 seeds x 2 scenarios | 50 runs of 36 s | 1 h |
| E5 restricted placement versus planner | 20 runs | 0.4 h |
| E3 adaptive (if P5.3 supports it) | 30 runs | 0.5 h |
| Native Nsight capture (separate from timing) | | 1 h |
| Triton baseline (E7) | | 1.5 h, only if the image and driver match |
| Re-run buffer | 25% | |

A full pass is therefore about 8 to 10 hours of host time. The order matters more than the total: preflight and dual
tests first, then profiling, then E4, E5, E3, and Triton and Nsight last, so an early stop still leaves the required
experiments.

## 3. Steps on the host

```bash
git clone <repo> && cd CoServe && uv venv --python 3.12 && uv pip install -e ".[gpu]"
nvidia-smi -L && nvidia-smi topo -m          # copy each GPU's UUID into configs/dual.toml expected_uuid
.venv/bin/gpulab doctor --config configs/dual.toml --out runs/doctor.json
.venv/bin/python -m unittest discover -s tests/gpu -p "test_dual.py" -v   # must run, not skip
.venv/bin/python -m unittest discover -s tests/unit && .venv/bin/python -m unittest discover -s tests/integration
```

Profile each GPU alone first (`CUDA_VISIBLE_DEVICES=<i>` with one device in the config; this routing is untested here and
the `expected_uuid` check is what proves which card ran; `gpulab profile --profile ... --out ...`), then compare the two stores before treating them as one pool. The placement planner
(`src/gpulab/serving/placement.py`) takes the measured footprints and these profiles. Do not change a policy after the
calibration seeds are chosen: held-out seeds 15000 and above stay untouched until the protocol is frozen.

Before stopping the host, pack and check what you need:

```bash
.venv/bin/gpulab pack runs/ docs/experiments/ --out results.tar.gz
sha256sum results.tar.gz        # copy the line off the host
```

Copy the archive and the Nsight raw files off, then `gpulab unpack results.tar.gz --out restored` on the laptop (it
refuses a bad checksum, a link or a path escape) and `gpulab validate` a few runs from it.

## 4. What the laptop cannot tell you

Clocks, temperature and throttle reasons are unavailable under WSL2; on native Linux the 1 Hz telemetry sampler
(`observe/telemetry.py`, via `nvidia-smi`) records them next to the latency, and a run the drift gate flags is re-run. Whether streams, contexts or MPS wins is a property of the device, so
`gpulab select-mode` is run again on the host and nothing from the laptop ranking is assumed. The "simple small cap wins"
result of P4 and P5 is a laptop result and is retested, not carried over.
