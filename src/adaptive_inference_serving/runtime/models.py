"""Model registry metadata (CPU only). Real factories live in the worker backend, never here."""

import dataclasses
import math
from pathlib import Path

from adaptive_inference_serving.config import load_toml
from adaptive_inference_serving.errors import ConfigError
from adaptive_inference_serving.types import InputSpec, ModelKey

DTYPE_BYTES = {"float32": 4, "float16": 2, "int64": 8, "int32": 4, "uint8": 1}


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    id: str
    factory_id: str
    precision: str
    weights_kind: str  # random_seeded | pretrained_verified
    seed: int
    revision: str
    input_dtype: str
    supported_shapes: list[list[int]]  # per-sample shape, batch dimension excluded
    allowed_batches: list[int]
    max_samples_per_request: int
    output_kind: str
    backend: str = "torch_eager"

    @property
    def key(self) -> ModelKey:
        return ModelKey(self.id, self.revision, self.precision, self.backend)


@dataclasses.dataclass(frozen=True)
class ModelRegistryFile:
    model: list[ModelSpec]


class ModelRegistry:
    def __init__(self, specs: list[ModelSpec]) -> None:
        ids = [s.id for s in specs]
        if len(set(ids)) != len(ids):
            raise ConfigError(f"models: duplicate model ids in {ids}")
        for s in specs:
            if s.input_dtype not in DTYPE_BYTES:
                raise ConfigError(f"models.{s.id}: unknown input_dtype {s.input_dtype!r}")
            if 1 not in s.allowed_batches:
                raise ConfigError(f"models.{s.id}: allowed_batches must include 1")
            if max(s.allowed_batches) < s.max_samples_per_request:
                raise ConfigError(f"models.{s.id}: max_samples_per_request exceeds largest allowed batch")
        self._specs = {s.id: s for s in specs}

    @classmethod
    def load(cls, path: str | Path) -> "ModelRegistry":
        return cls(load_toml(ModelRegistryFile, path).model)

    def get_spec(self, model_id: str) -> ModelSpec:
        try:
            return self._specs[model_id]
        except KeyError:
            raise KeyError(f"unknown model {model_id!r}") from None

    def ids(self) -> list[str]:
        return sorted(self._specs)

    def key_for(self, model_id: str) -> ModelKey:
        return self.get_spec(model_id).key

    def supported_batch(self, spec: ModelSpec, n: int) -> bool:
        return n in spec.allowed_batches

    def validate_input(self, spec: ModelSpec, inp: InputSpec, samples: int, max_bytes: int) -> None:
        """Shape, dtype and byte-length checks only. Raises ValueError with a reason; allocates nothing."""
        if samples < 1 or samples > spec.max_samples_per_request:
            raise ValueError(f"samples {samples} outside 1..{spec.max_samples_per_request}")
        if not self.supported_batch(spec, samples):
            raise ValueError(f"samples {samples} is not a supported batch size {spec.allowed_batches}")
        if inp.dtype != spec.input_dtype:
            raise ValueError(f"dtype {inp.dtype} != {spec.input_dtype}")
        if not inp.shape or inp.shape[0] != samples or list(inp.shape[1:]) not in spec.supported_shapes:
            raise ValueError(f"shape {list(inp.shape)} does not match samples={samples} and {spec.supported_shapes}")
        nbytes = math.prod(inp.shape) * DTYPE_BYTES[inp.dtype]
        if nbytes > max_bytes:
            raise ValueError(f"input of {nbytes} bytes exceeds limit {max_bytes}")
        if inp.kind == "tensor":
            if inp.data is None or len(inp.data) != nbytes:
                raise ValueError("tensor data length does not match shape and dtype")
        elif inp.data is not None or inp.fixture_id is None or inp.seed is None:
            raise ValueError("fixture input needs fixture_id and seed and no inline data")
