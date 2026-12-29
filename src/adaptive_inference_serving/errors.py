"""Exception types shared across the package. CPU-importable (no torch)."""


class ServingError(Exception):
    """Base class."""


class ConfigError(ServingError):
    """Invalid configuration, with the location of the offending key."""


class LedgerError(ServingError):
    """Illegal request lifecycle transition or duplicate ID."""


class JournalError(ServingError):
    """Event journal overflow or I/O failure. The run is invalid when this is raised."""


class ValidationError(ServingError):
    """A run directory failed consistency validation."""


class ControlError(ServingError):
    """Invalid controller limits or state, or the controller's measurement bounds exceeded."""


class ProfileError(ServingError):
    """A profile is unusable for this device, mode or model set: wrong fingerprint, bad schema, failed run."""


class WorkerStartError(ServingError):
    """A worker process did not reach READY: its own error (for example device_mismatch) or its final state."""


class PlacementError(ServingError):
    """No usable model placement: infeasible memory or replica constraints, or a search space beyond the planner."""
