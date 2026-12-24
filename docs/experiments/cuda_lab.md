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
