"""Domain contracts. Pure Python, no torch or HTTP imports.

Times are integer nanoseconds on the run's monotonic clock; missing values are None, never 0.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


class TrafficClass(StrEnum):
    CRITICAL = "critical"
    BACKGROUND = "background"


class RequestState(StrEnum):
    OFFERED = "offered"
    REJECTED = "rejected"
    QUEUED = "queued"
    DISPATCHED = "dispatched"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    EXPIRED = "expired"
    CANCELED = "canceled"


S = RequestState
TERMINAL_STATES = frozenset({S.REJECTED, S.SUCCEEDED, S.FAILED, S.EXPIRED, S.CANCELED})
# Legal lifecycle edges. Shared by the live ledger and the offline replay so both enforce one machine.
TRANSITIONS: dict[RequestState, frozenset[RequestState]] = {
    S.OFFERED: frozenset({S.QUEUED, S.REJECTED}),
    S.QUEUED: frozenset({S.DISPATCHED, S.EXPIRED, S.CANCELED}),
    S.DISPATCHED: frozenset({S.SUCCEEDED, S.FAILED}),
}


@dataclass(frozen=True, slots=True)
class ModelKey:
    model_id: str
    revision: str
    precision: str
    backend: str


@dataclass(frozen=True, slots=True)
class InputSpec:
    kind: Literal["fixture", "tensor"]
    shape: tuple[int, ...]  # includes the logical sample dimension
    dtype: str
    fixture_id: str | None = None
    seed: int | None = None
    data: bytes | None = None  # validated CPU bytes, bounded


@dataclass(frozen=True, slots=True)
class Request:
    run_id: str
    request_id: str
    model: ModelKey
    traffic_class: TrafficClass
    input: InputSpec
    samples: int
    intended_ns: int | None
    ingress_ns: int
    deadline_ns: int | None


@dataclass(frozen=True, slots=True)
class SlotKey:
    device_uuid: str
    generation: int
    slot_id: int


@dataclass(frozen=True, slots=True)
class Batch:
    batch_id: str
    decision_id: str
    model: ModelKey
    bucket: tuple[int, ...]
    requests: tuple[Request, ...]
    slices: tuple[tuple[int, int], ...]
    total_samples: int
    slot: SlotKey
    min_deadline_ns: int | None
    dispatch_ns: int


@dataclass(frozen=True, slots=True)
class Result:
    request_id: str
    status: Literal["succeeded", "failed"]
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    output: bytes | None = None
    digest: str | None = None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class Completion:
    batch_id: str
    slot: SlotKey
    results: tuple[Result, ...]
    worker_received_ns: int
    launch_start_ns: int
    launch_end_ns: int
    gpu_done_observed_ns: int | None
    result_ready_ns: int
    cuda_forward_ms: float | None = None
    cuda_h2d_ms: float | None = None
    cuda_d2h_ms: float | None = None
    stages: int = 1  # stages the forward pass ran as; 1 is an ordinary batch
    hold_ms: float = 0.0  # time the batch waited between stages because the controller held it
    forced_releases: int = 0  # times the hold limit expired and the batch resumed while the hold was still on
