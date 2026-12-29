"""Shared helpers for GPU tests. Tests skip, with a reason, when CUDA is unavailable."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:
    import torch

    HAVE_CUDA = torch.cuda.is_available()
except Exception:  # noqa: BLE001
    HAVE_CUDA = False

requires_cuda = unittest.skipUnless(HAVE_CUDA, "CUDA not available: GPU tests skipped, not passed")

TOL = {"fp32": dict(rtol=1e-4, atol=1e-5), "fp16": dict(rtol=1e-2, atol=1e-2)}


def make_batch(registry, model_id, samples_per_request, seeds, batch_no, slot, dispatch_ns=0, traffic_class="critical"):
    """One batch of len(seeds) fixture requests with `samples_per_request` samples each."""
    from adaptive_inference_serving.types import Batch, InputSpec, Request, TrafficClass

    spec = registry.get_spec(model_id)
    reqs, slices, off = [], [], 0
    for i, seed in enumerate(seeds):
        shape = (samples_per_request, *spec.supported_shapes[0])
        reqs.append(Request("t", f"b{batch_no}-r{i}", spec.key, TrafficClass(traffic_class),
                            InputSpec("fixture", shape, spec.input_dtype, "img", seed), samples_per_request, 0, 0, None))
        slices.append((off, off + samples_per_request))
        off += samples_per_request
    return Batch(f"b{batch_no}", f"d{batch_no}", spec.key, tuple(spec.supported_shapes[0]), tuple(reqs),
                 tuple(slices), off, slot, None, dispatch_ns)


def decode(result):
    import torch

    dt = getattr(torch, result.dtype)
    return torch.frombuffer(bytearray(result.output), dtype=dt).reshape(result.shape)
