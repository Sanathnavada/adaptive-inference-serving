# CUDA lab (P2.5), measured on the local GTX 1650

GTX 1650 laptop (14 SMs, 4 GB), WSL2, driver 621.47, torch 2.14.1+cu130, FP32, TF32 off. Raw JSON with the full
environment and every repeat is in `experiments/cuda/results/`. Medians of 15 repeats, one run each: these are
orientation numbers for design decisions, not final measurements. Clocks and power drift between scripts
(1380 to 1740 MHz at start), so only compare numbers within one script.

## Do two streams overlap work? (`streams.py`)

| Workloads | serial | two streams | serial / concurrent |
|---|---|---|---|
| two large matmul chains | 170.4 ms | 172.1 ms | 0.99 |
| two tiny matmul chains | 29.4 ms | 29.1 ms | 1.01 |
| ResNet-50 plus MobileNetV3 (batch 8) | 54.5 ms | 54.7 ms | 1.00 |

Ideal overlap would reach 2.0, 2.0 and 1.2. We saw none. Large kernels saturating 14 SMs are expected to give none;
the tiny-kernel case is the informative one, and it also gave none. So on this GPU under WSL2, extra streams gave no
throughput gain in these tests. This does not show kernels never overlap (no profiler on WSL), only that no benefit
was observed. It matches the earlier two-process result: summed solo throughput fractions near one. Consequence: on
this laptop the value of the scheduler comes from deciding *when* work is admitted, not from extracting concurrency.

Why this is expected on this GPU, and when it would differ (research, not measured here): concurrent kernels need
leftover SMs, and kernels that fill the machine leave none ([NVIDIA forum](https://forums.developer.nvidia.com/t/kernels-executing-concurrently-in-different-streams-do-not-behave-as-expected/276389),
[stream overlap conditions](https://forums.developer.nvidia.com/t/conditions-for-cuda-streams-to-overlap/29711)). This
GPU has 14 SMs, so a batch-8 ResNet or batch-16 MobileNet kernel can occupy all of them. A GPU with several times more
SMs, or smaller kernels, leaves room, so `streams` can overlap there. The result is specific to this device and
these batch sizes; `streams` stays a supported, selectable mode (design 4.2.1, ADR 003).

## Transfers (`transfers.py`)

| Copy | median | bandwidth |
|---|---|---|
| 64 MiB pageable | 15.0 ms | 4.2 GB/s |
| 64 MiB pinned | 10.9 ms | 5.7 GB/s |
| 4 MiB pageable | 1.06 ms | 3.7 GB/s |
| 4 MiB pinned | 0.74 ms | 5.3 GB/s |

Pinned memory is about 1.4x faster. A pinned 64 MiB copy overlapped with compute on another stream finished in 67.0 ms
against 75.9 ms serial (1.13x; the ideal bound for these sizes is 1.17x). So copy-engine overlap works even though
kernel-kernel overlap showed nothing.

## Compute versus bandwidth (`compute_memory.py`)

Elementwise add reached about 164 GB/s of data moved at 128 MiB and only 42 GB/s at 1 MiB (too small to fill the
memory system). FP32 matmul reached 1.53 TFLOPS at n=1024 and n=2048, but only 0.17 at n=256 (too little work per
launch). Small work underuses the GPU in both cases, which is why batching helps. Rates are achieved application
throughput under a 50 W power cap, not hardware peaks.

## Launch overhead (`launch_overhead.py`)

1000 tiny adds took 10.0 ms eagerly, with 9.9 ms of it spent in the CPU issuing launches (about 10 us per launch). A
CUDA graph replay of the same work took 1.75 ms with 0.017 ms of host time and a bit-identical result. For tiny
kernels the CPU launch path, not the GPU, sets latency, so a single dispatcher thread can become the bottleneck at
high request rates. Graph capture stays an explicit separate experiment (design section 6.3), not a default.

## Does stream priority protect critical work? (`priority.py`)

MobileNetV3 batch 16 (Poisson 15/s, 50 ms target) against a closed-loop ResNet-50 batch 8 background, device-resident
inputs, one shared arrival trace per repetition, condition order shuffled. The priority range reported by torch is
`[0, -3]`; the critical stream used -1.

| background batches kept queued | condition | critical miss | critical p50 | background samples/s |
|---|---|---|---|---|
| 2 (1 repetition) | equal priority | 100% | 115 ms | 133 |
| 2 (1 repetition) | critical stream high priority | 100% | 119 ms | 129 |
| 1 (3 repetitions) | critical alone | 3% to 7% | 20 ms | n/a |
| 1 (3 repetitions) | equal priority | 64% to 68% | 55 to 58 ms | 126 to 137 |
| 1 (3 repetitions) | critical stream high priority | 67% to 69% | 57 ms | 127 to 134 |

Priority made no measurable difference here. Stream priority is a block-scheduling preference, not preemption
([NVIDIA forum](https://forums.developer.nvidia.com/t/how-high-priority-stream-preemption/78183)); the critical work still waits
behind the background batch already issued when that batch's blocks fill every SM. It is expected to matter more when
blocks are short relative to the SM count, so it becomes a configurable option to measure on every device, not a
conclusion (ADR 003). An independent RTX 3090 study found time-slicing gave about half the average turnaround of
priority streams for high-priority kernels ([Gilman and Walls](https://arxiv.org/abs/2110.00459)), so the local ordering
is not only a laptop effect, but it is one study. In the depth-1 set, repetition 3 of the
critical-alone and priority conditions stalled for seconds (p50 above 10 s) and is excluded from the ranges; the cause
was not investigated (suspected WSL or GPU stall), so it is a reason to keep the run quality gates. Raw data is in
`experiments/cuda/results/priority_depth1.json` and `priority_depth2_1rep.json`.
