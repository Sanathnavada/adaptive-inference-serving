"""Memory planning from measured footprints (CPU-importable). Nothing here estimates from model names:
footprints come from `TorchBackend.measure_footprint` on the actual device, and global peaks are never summed."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelFootprint:
    model_id: str
    resident_bytes: int  # allocator growth from loading weights
    peak_incremental_bytes: int  # largest extra allocation over resident while executing, per active batch
    staging_bytes_per_slot: int  # pinned/device staging held per slot (device-side part only)


@dataclass(frozen=True, slots=True)
class AdmissionCheck:
    ok: bool
    required_bytes: int
    available_bytes: int
    reason: str


def reserve_bytes(total_bytes: int, fraction: float, min_bytes: int) -> int:
    return max(min_bytes, int(total_bytes * fraction))


def check_residency(footprints: list[ModelFootprint], slots: int, total_bytes: int, context_bytes: int,
                    reserve_fraction: float, reserve_min_bytes: int) -> AdmissionCheck:
    """Can these models be resident with `slots` concurrently executing batches?

    required = context + sum(resident) + sum(staging per slot) * slots
               + the `slots` largest per-batch peaks (at most `slots` batches run at once) + reserve."""
    resident = sum(f.resident_bytes for f in footprints)
    staging = sum(f.staging_bytes_per_slot for f in footprints) * slots
    peaks = sorted((f.peak_incremental_bytes for f in footprints), reverse=True)
    # With fewer models than slots the same model could be the largest peak only if overlap on one instance
    # were allowed, which v1 forbids, so each model contributes at most one peak.
    peak = sum(peaks[:slots])
    reserve = reserve_bytes(total_bytes, reserve_fraction, reserve_min_bytes)
    required = context_bytes + resident + staging + peak + reserve
    if required <= total_bytes:
        return AdmissionCheck(True, required, total_bytes, "fits")
    return AdmissionCheck(False, required, total_bytes,
                          f"needs {required >> 20} MiB (context {context_bytes >> 20}, weights {resident >> 20}, "
                          f"staging {staging >> 20}, peaks {peak >> 20}, reserve {reserve >> 20}) "
                          f"but device has {total_bytes >> 20} MiB")
