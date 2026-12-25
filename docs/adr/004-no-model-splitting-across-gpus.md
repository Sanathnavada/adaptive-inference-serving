# ADR 004: no model splitting across GPUs; replication, placement and routing instead

Status: accepted by the owner (2026-12-25). Evidence: design section 2 (non-goals), the sources below, and a planned P6
microbenchmark.

## Context

The rented two-GPU host raises the question of splitting one model across GPUs (tensor or pipeline parallelism). The
project's problem is deadline-compliant throughput for several small models sharing GPUs. The three models total about
155 MiB of weights, so every model fits on one GPU with room to spare. Splitting solves a different problem: a model
that does not fit on one device.

Published evidence points the same way for models that fit. Tensor parallelism adds a fixed collective step per layer,
and for small models or small batches that step can outweigh the compute it saves, mostly because of its fixed latency
over PCIe. Pipeline parallelism cannot lower the latency of one request, since its stages run in sequence, and a
benchmark of models that fit on one device found two-stage pipelining never ahead of independent replicas. AlpaServe
reports that model parallelism can still help bursty multi-model traffic, but its gain comes from memory limits that
prevent giving every GPU a copy of every model; here every GPU can hold every model, so replication shares bursts
without the splitting overhead. These sources are mostly large language model work and single-hardware benchmarks; no
source measured a small image model on PCIe, so the conclusion is an inference to be checked.

## Decision

1. Splitting one model across GPUs stays a v1 non-goal. The two-GPU phase (P6) is placement, replication and routing of
   independent copies.
2. P6.4 adds one short measurement to turn the argument into evidence: the time to copy a ResNet-50 stage-boundary
   activation between the two GPUs, next to the time of a full forward on one GPU, with the interconnect recorded (the
   topology from `nvidia-smi topo -m`). If splitting would pay on the rented hardware, revisit with an ADR.
3. Placement types allow a model instance to name a list of devices, so a later extension needs no contract change.
   Nothing in v1 implements it.

## Consequences

No NCCL dependency and no multi-device model instance in the worker. The selection and placement work (P4, P6.3) stays
the main two-GPU contribution. Splitting becomes relevant if the model set grows past one GPU's memory, if large
language models enter scope, or if the host has a fast interconnect (NVLink) and larger models.

## Sources

- AlpaServe, OSDI 2023: https://arxiv.org/abs/2302.11665
- DOPD, tensor-parallel overhead for small models and batches: https://arxiv.org/pdf/2511.20982
- KernelSight-LM, PCIe versus NVLink collective latency: https://arxiv.org/pdf/2606.28565
- Pipeline versus replication benchmark: https://arxiv.org/pdf/2611.20289
- USHER, OSDI 2024: https://usenix.org/conference/osdi24/presentation/shubha
