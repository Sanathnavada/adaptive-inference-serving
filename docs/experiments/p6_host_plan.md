# P6 rented host: what the bigger GPUs can show that the GTX 1650 could not (2x RTX 3090, native Linux VM)

Question: which measurements and mechanisms are only possible here, in what order do they run inside the credit, and what is
watched around them so a result can be trusted? The host is two RTX 3090 (82 SMs each, 24 GB, PCIe 4.0 x8 behind one bridge,
driver 575, torch 2.14.1+cu126 because the driver is too old for the cu130 build the laptop uses). Power limits differ by card
(350 W and 390 W in `nvidia-smi`), so the two cards are not assumed identical until their profiles agree.

Only possible here, in priority order (stop when credit runs low; credit about 4.8 dollars, host about 0.41 dollars per hour):

1. **Spare compute.** Pair profiles in streams and contexts mode against the laptop's no-overlap result (82 SMs against 14). If a
   pair slows down little, streams or MPS can co-run; if batches still fill the card, add larger batch sizes to find where it fills.
2. **Two-GPU routing (E4) and restricted placement (E5).** Needs two real devices. One timed run at a time.
3. **Clock, power and throttle record.** 1 Hz telemetry per run plus the host sampler (below); a run the drift gate flags is re-run.
4. **Stream priority and the contexts-versus-streams ranking** from `adaptive-inference-serving select-mode` on this device, nothing carried over.
5. **GPU-to-GPU copy check (ADR 004):** topology plus a stage-boundary activation copy time, raw timings stored.
6. **Nsight Systems and Compute** (installed): one representative capture per mode, separate from timing runs. Counter access is
   unproven (`RmProfilingAdminOnly=1`, run as root).
7. **MPS as a separate mode** (installed, untried) and FP16 tensor-core behaviour of the encoder (the GTX 1650 has none).
8. **Optional, last:** CUDA graphs, Triton baseline.

Watched around every experiment (`/root/out/monitor` on the host, laptop-side `~/archives/gpulab/rental_watch.log`):
GPU utilisation, SM and memory clocks, power, temperature, throttle reasons and PCIe link every second; CPU, run queue, memory
and disk every second; credit, instance state and reachability every five minutes. Calibration first: the 3090 runs the models
several times faster, so rates and deadlines are re-calibrated on the floor before any policy comparison.

Calibrated to the cards (not the laptop's sizes): the laptop registry caps batches at 8 or 16 and the batching bounds at 4 critical and 8
background, which these cards finish in a few milliseconds while holding about 4% of their memory. `configs/models_large.toml` raises the
supported batches (64, 128 and 64), `configs/host_{serial,streams,contexts}.toml` and `configs/dual_large*.toml` use critical batches up to 16 and
background up to 32, `configs/profiles/host_scale.toml` profiles the larger sizes, and `configs/scenarios/p6_floor_r*.toml` calibrate the
request rates. The laptop-recipe profile still runs first as the like-for-like baseline. Large batches must pass the batched-versus-reference
check (`ADAPTIVE_INFERENCE_SERVING_TEST_REGISTRY=configs/models_large.toml`, `tests/gpu/test_backend.py`) before any timing is trusted.

Known limits: the profile campaigns ran on both cards at the same time, so a solo re-run of a sample checks for cross-card
interference; torch build differs from the laptop; counter access and MPS are untested.
