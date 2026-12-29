"""Execution backend interface. The controller never touches a backend directly: it lives in a worker
process, one per physical GPU, and is driven through the worker protocol."""

from dataclasses import dataclass
from typing import Protocol

from adaptive_inference_serving.runtime.models import ModelSpec
from adaptive_inference_serving.runtime.stages import StagingSpec
from adaptive_inference_serving.types import Batch, Completion, ModelKey


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    allocated_bytes: int
    reserved_bytes: int  # allocator cache, not necessarily live tensors
    device_free_bytes: int
    device_total_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int


@dataclass(frozen=True, slots=True)
class ResidencyInfo:
    model_key: ModelKey
    weight_hash: str
    param_bytes: int
    allocated_delta_bytes: int  # allocator growth caused by loading, measured on a quiescent device


class ExecutionBackend(Protocol):
    def prepare(self, device_index: int, slot_ids: tuple[int, ...], generation: int = 1,
                stream_priorities: dict[str, int] | None = None, staging: StagingSpec | None = None) -> None: ...
    def load(self, spec: ModelSpec) -> ResidencyInfo: ...
    def warm(self, model_key: ModelKey, sample_counts: list[int]) -> None: ...
    def submit(self, batch: Batch, slot_id: int) -> object: ...
    def poll(self, handle: object) -> Completion | None: ...
    def unload(self, model_key: ModelKey) -> None: ...
    def memory_snapshot(self) -> MemorySnapshot: ...
    def close(self) -> None: ...
