"""Exception types shared across the engine.

Errors are raised loudly: the engine never returns a partial or silently
substituted result.
"""


class RiskEngineError(Exception):
    """Base class for all engine errors."""


class ConfigError(RiskEngineError, ValueError):
    """A configuration value or user input is invalid."""


class DataError(RiskEngineError):
    """Market data is unavailable, malformed or fails a quality check."""


class InsufficientDataError(DataError):
    """Too few observations for the requested calculation."""
