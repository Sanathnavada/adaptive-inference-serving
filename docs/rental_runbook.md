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

### Requirements sheet (match these when picking a configuration)

Measured on the laptop unless marked. "Estimate" means reasoned from the laptop, not measured on a rented host.

| Item | Requirement | Why |
|---|---|---|
| GPUs | 2 whole cards, same SKU, no MIG or vGPU slice | the identity check and the profiles assume one physical card per index |
| GPU generation | compute capability 7.5 or newer (T4, A10, L4, A100, 4090, H100 and newer). Pascal and Volta (P100, V100) are not supported by the pinned wheel | the installed `torch 2.14.1+cu130` lists kernels for 7.5, 8.0, 8.6, 9.0, 10.0, 12.0; Ada cards (L4, 4090, compute 8.9) should run on the 8.0 and 8.6 kernels (estimate, `doctor` proves it) |
| GPU memory | 8 GB per card is enough, 16 GB or more is comfortable | all three models together are about 1 GiB of weights plus working buffers; contexts mode adds one CUDA context per model process on each card (estimate) |
| Driver | NVIDIA 580 or newer on Linux (CUDA 13.0 floor is 580.65; 580.126 or newer is the safe 580 build) | the wheel carries its own CUDA runtime but needs a driver at or above that floor. A host with an older driver (many T4 images ship 535 or 550) needs a wheel built for an older CUDA, which must be found and recorded in `docs/environment.md` |
| OS | native Linux x86_64 (Ubuntu 22.04 or 24.04), not WSL2 | clocks, temperature and throttle reasons, MPS and Nsight need it |
| Python | exactly 3.12 (`requires-python >=3.12,<3.13`); `uv` can fetch it | pinned in `pyproject.toml` |
| CPU | 8 vCPUs recommended, 4 minimum | one scheduler thread, a load generator and the HTTP and journal threads in the controller, plus one worker process per card in streams mode and three per card in contexts mode (six on two cards); a starved generator trips the generator-lag quality gate and the run is rejected |
| RAM | 16 GB recommended, 8 GB minimum (estimate; the host RAM per worker process is measured in `docs/experiments/` once the laptop measurement runs) | each worker process holds its own torch and CUDA host memory |
| Disk | 30 GB free is enough, 50 GB comfortable | torch and its CUDA libraries are about 4.5 GB installed (1.2 GB torch plus 3.2 GB NVIDIA libraries) and about 3 GB to download; each run directory is about 2 to 3 MB, so a reduced campaign is well under 1 GB and the full 500 or so runs about 1.5 GB; Nsight reports are 0.1 to 1 GB each if taken; a Triton container image would add about 20 GB and is not in the reduced plan |
| Network | outbound HTTPS to the PyTorch wheel index and a git or file copy of the repo; SSH in. No inbound ports | the HTTP API binds to loopback only; results leave the host as one `adaptive-inference-serving pack` archive |
| Access | SSH with sudo or root (or a privileged container) | the MPS daemon and Nsight Compute counters need it; without it those two experiments are recorded as not run |
| Persistence | the host can be stopped with its disk kept; otherwise budget about 20 minutes of billed setup per start | the install is the expensive part, runs are not |
| Software | `git`, `uv`, `nvidia-smi`, `tmux` or `nohup` so a dropped SSH session does not kill a run; `nsys` and `ncu` are optional | long suites run for tens of minutes |

How it runs on the host: one command, `adaptive-inference-serving matrix --suite ...`, runs its timed runs one after another, because a timed
run needs the machine to itself. Each run starts the controller and the worker processes, runs a fixed window with
burn-in before it, drains, writes its run directory and exits. Two cards are used by one run together (routing and
placement experiments) or by two profiling runs that are not compared with each other. Nothing needs to stay up between
suites.

### Which GPU and which provider (searched 2026-12-26, search summaries only, prices drift daily)

Why a bigger card than the laptop: the laptop GPU has 14 SMs, and the open question for streams and MPS is what happens
when a card has spare SMs beside a critical batch. Two cards of the same SKU with many more SMs answer that; a second
GTX 1650 class card would not. Two candidates, both two cards of one SKU:

| Option | Why | Watch for |
|---|---|---|
| 2 x RTX 4090 (128 SMs, 24 GB) | cheapest way to get many SMs per card; listed from about 0.35 to 1.2 USD per GPU hour depending on marketplace | consumer cards are often rented inside containers on shared hosts; clocks and neighbours vary |
| 2 x L4 or A10 class (58 to 72 SMs, 24 GB) | datacenter parts, steadier clocks, often a full VM; L4 listed from about 0.2 to 1 USD per GPU hour | fewer SMs, so the spare-SM question is answered less sharply |

**Budget and Indian options (owner's cap: 300 to 400 rupees, about 4 USD; searched 2026-12-26, vendor pages and
summaries only, prices drift).** The full pass below needs 10 to 13 hours of host time, which two cards cannot buy for
400 rupees on any listing found. Two cards at the listed Indian rates (T4 about 30 to 70 rupees per hour, L4 about 36 to 90
rupees per hour, E2E Networks, CloudPe, Tata Communications and others, billed in rupees) cost about 100 to 180 rupees per
hour together, so the cap buys roughly 2 to 4 hours of two cards. The 4090 class prices above are in dollars and, at
the cheapest marketplace rates, would give about 4 to 5 hours; their prices fluctuate and payment from India needs a
card that accepts dollars.

What fits in about 3 hours of two cards, in this order (stop when the money runs out; each block is independently useful):
1. Preflight, doctor and `tests/gpu/test_dual.py` (about 0.5 h). This alone proves the two-GPU path, the device identity
   check, the placement planner's inputs and the worker restart on real hardware, which is what only a second card can show.
2. A reduced profile of each card in streams and serial mode only (about 1 h for both cards if run at the same time and
   their timings are not compared with each other).
3. A reduced E4 dual routing run: 3 policies, 3 seeds, one scenario (about 0.5 h).
4. A reduced E5 restricted placement versus planner (about 0.3 h). Nsight, Triton and the full seed counts do not fit and
   are recorded as not done; the final report says which experiments ran at reduced size.

Free alternative to compare before paying: Kaggle notebooks offer a two-T4 option on a roughly 30 hours per week quota,
at no cost (search summary; one source says the quota is not charged double for two cards). It is a managed notebook,
so root access, the MPS daemon and Nsight Compute counters are unlikely and the Python version is unknown: run the
preflight below inside a notebook first. If two cards of one SKU, Python 3.12 (or `uv`) and the PyTorch wheels all work
there, the dual-GPU tests and blocks 1 to 3 may cost nothing, with the limits noted in the report.

**Preflight before paying for a long session (15 minutes, cheapest tier first).** These are the things I could not
confirm for any provider from the web, so prove them on the host:
1. `nvidia-smi -L` shows two cards of the same name, and `nvidia-smi topo -m` shows how they connect (PCIe or NVLink).
2. You have root or sudo, and it is a VM or a container with `--privileged`, not a restricted container: MPS needs to
   start its daemon, and Nsight Compute needs GPU performance counters (error `ERR_NVGPUCTRPERM` means the host has
   blocked them; only the host owner can open them, so ask support or pick another host). Nsight Systems usually works
   without counters, so Nsight Systems alone is the fallback and P6.4 then records that Nsight Compute was unavailable.
3. `python3 --version` is 3.12 or `uv` can fetch it, and the PyTorch wheel index is reachable.
4. The host lets you stop it and keeps the disk, or you accept a re-setup of about 20 minutes.
5. Run `.venv/bin/adaptive-inference-serving doctor` and `tests/gpu/test_dual.py`; if either fails for an
   environment reason, stop the host and try another before spending more.

Shared marketplaces can add noise from neighbours on the same machine, so each timed block records clocks and
temperature, the drift gate re-runs disturbed runs, and a result that only holds on one block is reported as such.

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
git clone <repo> && cd adaptive-inference-serving && uv venv --python 3.12 && uv pip install -e ".[gpu]"
nvidia-smi -L && nvidia-smi topo -m          # copy each GPU's UUID into configs/dual.toml expected_uuid
.venv/bin/adaptive-inference-serving doctor --out runs/doctor.json
.venv/bin/python -m unittest discover -s tests/gpu -p "test_dual.py" -v   # must run, not skip
.venv/bin/python -m unittest discover -s tests/unit && .venv/bin/python -m unittest discover -s tests/integration
```

Profile each GPU alone first (`CUDA_VISIBLE_DEVICES=<i>` with one device in the config; this routing is untested here and
the `expected_uuid` check is what proves which card ran; `adaptive-inference-serving profile --profile ... --out ...`), then compare the two stores before treating them as one pool. The placement planner
(`src/adaptive_inference_serving/serving/placement.py`) takes the measured footprints and these profiles. Do not change a policy after the
calibration seeds are chosen: held-out seeds 15000 and above stay untouched until the protocol is frozen.

Before stopping the host, pack and check what you need:

```bash
.venv/bin/adaptive-inference-serving pack runs/ docs/experiments/ --out results.tar.gz
sha256sum results.tar.gz        # copy the line off the host
```

Copy the archive and the Nsight raw files off, then `adaptive-inference-serving unpack results.tar.gz --out restored` on the laptop (it
refuses a bad checksum, a link or a path escape) and `adaptive-inference-serving validate` a few runs from it.

### Guards against silent failures

A run that says `complete` can still be useless, and a rented host bills while it waits. These are the failure
classes met so far and the check that now catches each one without anyone reading logs.

- **A run that served nothing.** `run_live` marks a run `invalid` when requests were offered and none succeeded
  (every request rejected is the typical cause, for example a payload over `max_request_bytes`).
- **A campaign that does not match its plan.** `adaptive-inference-serving profile` ends with `check_campaign` and exits non-zero, printing
  one `PROBLEM:` line per planned run that is missing or not complete, per run that did not serve every offered
  request, and per planned cell absent from the store. `adaptive-inference-serving profile --check-only` repeats the check on a finished
  campaign and builds nothing.
- **A stage that failed while the next one starts.** The host guard (`~/archives/gpulab/tools/host_guard.py`, tmux
  session `guard`) runs the check when a stage ends, appends to `/root/out/alerts.log`, and stops the pipeline session.
- **Idle GPUs.** The guard alerts when both cards stay under 5% busy for 90 s while the pipeline is unfinished.
- **Throttling, disk, memory, load.** The guard alerts on thermal or power throttle reasons under load, a disk over
  85% full, under 10% of RAM available, and a load average over 90% of the cores.
- **Host or account trouble.** The laptop relay (`rental_alert_relay.sh`) alerts when the host is unreachable for two
  checks in a row, the instance is not `running`, or the credit falls under 1.00 dollar.
- **A sync that overwrites host settings.** `host_sync.sh` copies the project without `configs/dual.toml`, which holds
  the host's GPU UUIDs.

Limits: alerts repeat at most every 10 minutes; the guard stops the pipeline up to a minute after a stage ends, so the
next stage can run that long; none of this proves a measurement is right, only that the run did the work it was asked to do.

## 4. What the laptop cannot tell you

Clocks, temperature and throttle reasons are unavailable under WSL2; on native Linux the 1 Hz telemetry sampler
(`observe/telemetry.py`, via `nvidia-smi`) records them next to the latency, and a run the drift gate flags is re-run. Whether streams, contexts or MPS wins is a property of the device, so
`adaptive-inference-serving select-mode` is run again on the host and nothing from the laptop ranking is assumed. The "simple small cap wins"
result of P4 and P5 is a laptop result and is retested, not carried over.
