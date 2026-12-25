"""Exception types shared across the package. CPU-importable (no torch)."""


class GpuLabError(Exception):
    """Base class."""


class ConfigError(GpuLabError):
    """Invalid configuration, with the location of the offending key."""


class LedgerError(GpuLabError):
    """Illegal request lifecycle transition or duplicate ID."""


class JournalError(GpuLabError):
    """Event journal overflow or I/O failure. The run is invalid when this is raised."""


class ValidationError(GpuLabError):
    """A run directory failed consistency validation."""


class ControlError(GpuLabError):
    """Invalid controller limits or state, or the controller's measurement bounds exceeded."""


class ProfileError(GpuLabError):
    """A profile is unusable for this device, mode or model set: wrong fingerprint, bad schema, failed run."""


class WorkerStartError(GpuLabError):
    """A worker process did not reach READY: its own error (for example device_mismatch) or its final state."""


class PlacementError(GpuLabError):
    """No usable model placement: infeasible memory or replica constraints, or a search space beyond the planner."""
