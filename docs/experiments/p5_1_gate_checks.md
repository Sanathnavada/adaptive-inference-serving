# P5.1 gate checks: the service-drift gate and the controlled gate on the GPU (GTX 1650, WSL2)

Two questions. (1) Can a run be marked invalid when the device itself changes speed mid-run, without rejecting healthy
runs? (2) Does a background cap that comes from a control state place work like the static gate it is meant to equal?

**Service-drift gate.** The first definition in ADR 005 (worst 5 s window of critical service time against the first
windows, limit 1.5 times) was checked offline against the 87 complete P4 and P5.0 runs and the one run set aside for a
mid-run slowdown, and it failed twice: it missed the slowdown run (ratio 1.25, because the slowdown began inside the
baseline windows), and healthy runs already vary by up to 1.7 times between windows (largest window median over the
smallest) because the critical service time includes whatever background work the policy ran beside it. The shipped
definition (`service_drift` in `bench/accounting.py`) uses only critical batches that ran with no other batch on the same
device, grouped into 5 s windows by dispatch time, and compares the largest window median with the smallest. Over the
84 healthy runs with enough clean batches the ratio had median 1.03 and maximum 1.12; the set-aside slowdown run scored
1.47. The limit is 1.25, which sits above every healthy run and below the incident. Three healthy runs had too few clean
batches and are judged unknown, which never invalidates a run. Limits: one incident defines the low side of the
separation, the gate sees only slowdowns that last several windows, and on a device with several busy GPUs clean batches
are rarer so more runs are unknown.

**Re-runs.** A run invalid only for generator lag or for this drift is re-run up to `max_retries` times (default 2, at
most 5) and each failed attempt is kept as `<run>.attempt-<time>-timing` and listed in `index.json`. Any other invalid
cause, such as a scheduler crash, is never retried. This does not hide a persistent disturbance: after the last attempt
the run stays invalid and is counted as such.

**Telemetry on this machine.** WSL2 passes the GPU through the Windows display driver model, where clocks, temperature and
throttle reasons are reported as not available or incompletely, and a zero throttle bitmask does not rule throttling out
([NVIDIA forum, WDDM](https://forums.developer.nvidia.com/t/availability-issue-for-gpu-metrics-sampling-hardware-unit-on-wsl/255378.md),
[a 513 MHz cap with no reported reason](https://forums.developer.nvidia.com/t/investigating-513mhz-cap-for-gpu/361296)).
NVIDIA's own guidance is to log clocks, temperature and throttle flags beside latency, and a case study shows a latency
spike is not by itself proof of throttling ([TensorRT environment guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/hw-sw-environment.html),
[inference-perf fluctuation investigation](https://docs.nvidia.com/aicr/contributor-guide/inference-perf-fluctuation-investigation.md)).
So the drift gate says the device changed speed, not why; on native Linux (P6) the run should also record clocks and
throttle reasons so the cause can be read.

**Controlled gate against the static gate, one real run each, same seed and arrival trace** (`p4_units2`, streams mode,
seed 14100, `~/archives/gpulab/p5_1_smoke_2026-12-26`): static gate with the background batch configured to 2 missed 3.2% of
277 critical deadlines at 91.4 background samples per second; the controlled gate with a state cap of 2 missed 4.0% at 91.6.
All 1154 background batches of the second run had 2 samples and carried the journal reason `control_v0:balanced`. A one-seed
pair shows the cap mechanism works on real workers, not that the two are statistically equal (a difference of two requests
is inside the seed spread of about 3 points seen in P4). Unit tests show identical placements for scripted gate cases.

Not verified: behavior under a changing state (that is P5.2), two-GPU eligibility on real devices (P6), and serve-mode
retention with the controller attached.
