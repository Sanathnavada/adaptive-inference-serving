"""Deterministic input tensors for fixture requests. Imports torch; load only inside workers and GPU tests."""

from collections import OrderedDict

import torch

from adaptive_inference_serving.types import InputSpec

_DTYPES = {"float32": torch.float32, "float16": torch.float16}


class FixtureProvider:
    """Generates the CPU tensor for a fixture input from (fixture_id, seed, shape, dtype).

    Seeds fold into a bounded pool, so a long trace reuses a fixed set of tensors instead of paying random
    generation in the hot path and growing memory. The cache is also capped by bytes."""

    def __init__(self, pool_size: int = 8, max_cache_bytes: int = 256 << 20) -> None:
        self._pool, self._cap = pool_size, max_cache_bytes
        self._cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._bytes = 0

    def materialize(self, spec: InputSpec) -> torch.Tensor:
        if spec.kind != "fixture" or spec.seed is None or spec.fixture_id is None:
            raise ValueError("FixtureProvider only builds fixture inputs")
        key = (spec.fixture_id, spec.seed % self._pool, spec.shape, spec.dtype)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        g = torch.Generator().manual_seed(hash_seed(spec.fixture_id, spec.seed % self._pool))
        t = torch.randn(spec.shape, generator=g, dtype=torch.float32).to(_DTYPES[spec.dtype])
        self._cache[key] = t
        self._bytes += t.numel() * t.element_size()
        while self._bytes > self._cap and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._bytes -= old.numel() * old.element_size()
        return t


def hash_seed(fixture_id: str, seed: int) -> int:
    """Stable 63-bit seed from a name and an integer (Python's hash() is salted per process)."""
    import hashlib

    return int.from_bytes(hashlib.sha256(f"{fixture_id}:{seed}".encode()).digest()[:8], "little") >> 1
