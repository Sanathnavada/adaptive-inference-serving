"""Profile identities and values (design 6.2). Direction matters: a record describes one victim model under one
named partner. "Co-run" means the two batches were submitted to the device at overlapping times; it never claims the
kernels overlapped on the hardware."""

import dataclasses
from dataclasses import dataclass

SCHEMA_VERSION = 1
MIN_REPEATS = 3
MIN_OBSERVATIONS = 100  # design 6.2: fewer is low confidence and may not justify a risky co-run


@dataclass(frozen=True, slots=True)
class DeviceFingerprint:
    """What a profile is valid for. Profiles are never borrowed across GPU models, drivers or torch builds."""
    name: str
    uuid: str
    compute_capability: str
    driver_version: str
    torch_version: str

    def mismatch(self, other: "DeviceFingerprint") -> str | None:
        for f in dataclasses.fields(self):
            if getattr(self, f.name) != getattr(other, f.name):
                return f"{f.name}: profile has {getattr(self, f.name)!r}, this device has {getattr(other, f.name)!r}"
        return None


@dataclass(frozen=True, slots=True)
class ProfileKey:
    mode: str  # serial | streams | contexts | ...
    victim: str
    victim_samples: int
    partner: str | None  # None: the victim ran alone
    partner_samples: int | None
    input_placement: str  # host | resident
    stream_priority: str  # "default" or e.g. "critical=-1,background=0"

    def id(self) -> str:
        who = "solo" if self.partner is None else f"{self.partner}x{self.partner_samples}"
        return (f"{self.mode}|{self.victim}x{self.victim_samples}|{who}|{self.input_placement}|{self.stream_priority}")


@dataclass(frozen=True, slots=True)
class BatchObservation:
    """One executed batch seen in a run's journal. `service_ns` is the worker-side host time from receive to result
    ready (assemble + launch + wait for the GPU + extract); `round_trip_ns` is dispatch to result at the controller."""
    run_id: str
    batch_id: str
    model_id: str
    samples: int
    dispatch_ns: int
    done_ns: int
    service_ns: int
    round_trip_ns: int
    overlap_fraction: float  # share of this batch's interval during which another batch was in flight on the device
    peer_model: str | None  # the other batch that overlapped this one the longest
    peer_samples: int | None


@dataclass(frozen=True, slots=True)
class ProfileRecord:
    key: ProfileKey
    n: int  # observations across all repeats
    repeat_count: int  # runs that contributed
    service_p50_ns: int  # median over repeats of the per-run p50
    service_p95_ns: int
    service_p95_min_ns: int  # spread of the per-run p95 across repeats
    service_p95_max_ns: int
    overhead_p50_ns: int  # round trip minus service: the controller-side cost H
    samples_per_s: float  # of this victim while the condition held
    median_overlap_fraction: float
    overlap_status: str  # "co_run" (submissions overlapped) | "serialized" | "solo"
    confidence: str  # "high" | "low"
    run_ids: tuple[str, ...]

    def id(self) -> str:
        return self.key.id()


@dataclass(frozen=True, slots=True)
class Estimate:
    record_id: str
    p50_ns: int
    p95_ns: int
    overhead_ns: int
    n: int
    repeat_count: int
    confidence: str
    overlap_status: str


@dataclass(frozen=True, slots=True)
class Missing:
    """No usable measurement. The caller must treat the cost as unknown, never as zero or as an interpolation."""
    reason: str
