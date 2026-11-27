"""Configuration loading and input validation.

Every user-facing input (weights, portfolio value, confidence levels, windows,
dates) passes through a validator in this module. Validators either return a
clean, typed value or raise :class:`ConfigError` with a message that says
exactly what is wrong. They never silently "fix" an input (for example by
re-normalising weights), because a silently altered portfolio is worse than
an error.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import pandas as pd

from risk_engine.exceptions import ConfigError

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "default_config.toml"

#: Tolerance on |sum(weights) - 1|. Loose enough for weights typed as
#: percentages with a few decimals, tight enough to catch real mistakes.
WEIGHT_SUM_TOLERANCE: float = 1e-6

VALID_REBALANCING = ("daily_rebalanced", "buy_and_hold")


# ---------------------------------------------------------------------------
# Scalar validators
# ---------------------------------------------------------------------------

def _require_real(value: Any, name: str) -> float:
    """Return ``value`` as a finite float, rejecting booleans and non-numbers."""
    # bool is a subclass of int in Python; True must not be accepted as 1.0.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    return value


def validate_portfolio_value(value: Any) -> float:
    """Validate the portfolio market value in USD (must be strictly positive)."""
    value = _require_real(value, "portfolio value")
    if value <= 0:
        raise ConfigError(f"portfolio value must be > 0, got {value}")
    return value


def validate_confidence_level(alpha: Any) -> float:
    """Validate a VaR / ES confidence level, which must lie strictly in (0, 1).

    A level of 0.99 means "the loss is not exceeded with probability 99%".
    Values such as 99 (a percentage typed by mistake) are rejected.
    """
    alpha = _require_real(alpha, "confidence level")
    if not 0.0 < alpha < 1.0:
        raise ConfigError(
            f"confidence level must satisfy 0 < alpha < 1, got {alpha} "
            "(use 0.99, not 99)"
        )
    return alpha


def validate_window(window: Any, *, minimum: int = 2, name: str = "window") -> int:
    """Validate an observation window measured in trading days.

    ``minimum`` defaults to 2 because a sample standard deviation needs at
    least two observations.
    """
    if isinstance(window, bool) or not isinstance(window, Integral):
        raise ConfigError(f"{name} must be an integer number of days, got {window!r}")
    if window < minimum:
        raise ConfigError(f"{name} must be >= {minimum} days, got {window}")
    return int(window)


def validate_date_range(
    start: Any, end: Any = "latest"
) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Parse a (start, end) pair. ``end='latest'`` (or None) means open-ended."""
    try:
        start_ts = pd.Timestamp(start)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid start date {start!r}") from exc
    if end is None or end == "latest":
        return start_ts, None
    try:
        end_ts = pd.Timestamp(end)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid end date {end!r}") from exc
    if end_ts <= start_ts:
        raise ConfigError(f"end date {end_ts.date()} must be after start {start_ts.date()}")
    return start_ts, end_ts


# ---------------------------------------------------------------------------
# Portfolio weights
# ---------------------------------------------------------------------------

def validate_weights(
    weights: Mapping[str, Any] | pd.Series,
    *,
    allow_short: bool = False,
    tolerance: float = WEIGHT_SUM_TOLERANCE,
) -> pd.Series:
    """Validate portfolio weights and return them as a float ``pd.Series``.

    Rules
    -----
    * at least one asset, tickers are non-empty strings, no duplicates;
    * every weight is a finite real number;
    * long-only by default (every weight >= 0);
    * weights sum to 1 within ``tolerance`` (fully invested, no leverage).

    Weights are fractions of portfolio value: 0.40 means 40%.
    """
    if isinstance(weights, pd.Series):
        if weights.index.has_duplicates:
            raise ConfigError("duplicate tickers in weights")
        items = list(weights.items())
    elif isinstance(weights, Mapping):
        items = list(weights.items())
    else:
        raise ConfigError(f"weights must be a mapping or Series, got {type(weights).__name__}")

    if not items:
        raise ConfigError("weights must contain at least one asset")

    clean: dict[str, float] = {}
    for ticker, w in items:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ConfigError(f"ticker must be a non-empty string, got {ticker!r}")
        clean[ticker] = _require_real(w, f"weight for {ticker}")

    if not allow_short:
        negative = {t: w for t, w in clean.items() if w < 0}
        if negative:
            raise ConfigError(f"negative weights are not allowed (long-only): {negative}")

    total = math.fsum(clean.values())
    if abs(total - 1.0) > tolerance:
        raise ConfigError(
            f"weights must sum to 1 (100%), got {total:.6f}; "
            "weights are not re-normalised automatically"
        )
    return pd.Series(clean, name="weight", dtype=float)


# ---------------------------------------------------------------------------
# Config file
# ---------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the TOML configuration and validate every field the engine uses.

    Returns the parsed dictionary with validated values substituted in,
    e.g. ``config["portfolio"]["weights"]`` becomes a ``pd.Series``.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    with path.open("rb") as f:
        cfg = tomllib.load(f)

    for section in ("portfolio", "data", "risk"):
        if section not in cfg:
            raise ConfigError(f"missing [{section}] section in {path.name}")

    port = cfg["portfolio"]
    port["weights"] = validate_weights(port.get("weights", {}))
    port["initial_value_usd"] = validate_portfolio_value(port.get("initial_value_usd"))
    if port.get("base_currency") != "USD":
        raise ConfigError("only a USD base currency is supported")
    if port.get("rebalancing") not in VALID_REBALANCING:
        raise ConfigError(f"rebalancing must be one of {VALID_REBALANCING}")
    for key in ("asset_names", "asset_classes"):
        mapping = port.get(key, {})
        missing = set(port["weights"].index) - set(mapping)
        if missing:
            raise ConfigError(f"[portfolio.{key}] is missing tickers: {sorted(missing)}")

    data = cfg["data"]
    data["start_date"], data["end_date"] = validate_date_range(
        data.get("start_date"), data.get("end_date", "latest")
    )

    risk = cfg["risk"]
    levels = risk.get("confidence_levels", [])
    if not levels:
        raise ConfigError("at least one confidence level is required")
    risk["confidence_levels"] = [validate_confidence_level(a) for a in levels]
    risk["estimation_window_days"] = validate_window(
        risk.get("estimation_window_days"), name="estimation window"
    )
    return cfg
