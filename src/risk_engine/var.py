"""Value at Risk models (Module B).

Sign convention
---------------
Inputs are portfolio SIMPLE returns R. Losses are L = -R. Every function
returns VaR as a loss: a POSITIVE number means a loss (as a fraction of
portfolio value at the start of the horizon). Multiply by the portfolio value
for a USD figure.

Definition
----------
    VaR_alpha(L) = inf { l : F_L(l) >= alpha }      (the alpha-quantile of L)

Historical simulation (decided in Phase 2)
------------------------------------------
Apply the definition to the empirical distribution of the last m losses,
F_m(l) = #{i : L_i <= l} / m. Since F_m is a step function jumping by 1/m at
each order statistic L_(1) <= ... <= L_(m),

    VaR_alpha = L_(k),   k = ceil(m * alpha).

This is an observed loss (no interpolation). It equals numpy's
``quantile(method="inverted_cdf")``, which the tests use as an independent
check.

Parametric Gaussian (decided in Phase 2: zero mean is primary)
---------------------------------------------------------------
If R ~ N(mu, sigma^2) then L ~ N(-mu, sigma^2) and
    VaR_alpha = -mu + sigma * z_alpha,   z_alpha = Phi^{-1}(alpha).
The primary specification sets mu = 0; the with-mean version is a
sensitivity check.

Parametric Student-t (Phase 5)
------------------------------
If R = mu + s * T with T ~ t_nu (standard Student-t), then
    VaR_alpha = -mu + s * t_nu^{-1}(alpha).
With a covariance-matched scale, s = sigma * sqrt((nu - 2) / nu), so that
Var(R) = sigma^2 for nu > 2. Monte Carlo VaR is in ``monte_carlo.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.config import validate_confidence_level
from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError

#: Guards ceil(m * alpha) against floating-point noise, e.g. 100 * 0.95 = 95.00000000000001.
_RANK_EPS = 1e-9


# ---------------------------------------------------------------------------
# Helpers shared with the Expected Shortfall module
# ---------------------------------------------------------------------------

def losses_from_returns(returns: pd.Series | np.ndarray) -> np.ndarray:
    """Return losses L = -R as a 1-D float array; reject empty or non-finite input."""
    x = np.asarray(returns, dtype=float).ravel()
    if x.size == 0:
        raise InsufficientDataError("no returns supplied")
    if not np.all(np.isfinite(x)):
        raise DataError("returns contain NaN or infinite values")
    return -x


def min_observations(alpha: float) -> int:
    """Smallest sample size m with at least one observation in the tail, m(1-alpha) >= 1.

    95% -> 20, 97.5% -> 40, 99% -> 100. Below this the historical estimator
    degenerates to the sample maximum loss and is rejected.
    """
    alpha = validate_confidence_level(alpha)
    return math.ceil(1.0 / (1.0 - alpha) - _RANK_EPS)


def tail_rank(m: int, alpha: float) -> int:
    """Rank k = ceil(m * alpha) of the order statistic that is the historical VaR."""
    return min(max(math.ceil(m * alpha - _RANK_EPS), 1), m)


def _check_sample(losses: np.ndarray, alpha: float) -> None:
    needed = min_observations(alpha)
    if losses.size < needed:
        raise InsufficientDataError(
            f"{alpha:.1%} historical estimate needs >= {needed} observations, got {losses.size}"
        )


# ---------------------------------------------------------------------------
# Historical simulation
# ---------------------------------------------------------------------------

def historical_var(returns: pd.Series | np.ndarray, alpha: float) -> float:
    """Historical-simulation VaR: the ceil(m*alpha)-th smallest loss."""
    alpha = validate_confidence_level(alpha)
    losses = np.sort(losses_from_returns(returns))
    _check_sample(losses, alpha)
    return float(losses[tail_rank(losses.size, alpha) - 1])


@dataclass(frozen=True)
class QuantileInterval:
    """Distribution-free confidence interval for the true alpha-quantile of L."""

    lower: float
    upper: float
    coverage: float
    rank_lower: int | None
    rank_upper: int | None


def historical_var_interval(
    returns: pd.Series | np.ndarray, alpha: float, level: float = 0.90
) -> QuantileInterval:
    """Order-statistic confidence interval for the true VaR (i.i.d., continuous F).

    The number of sample losses below the true quantile q_alpha is
    Binomial(m, alpha), so with B the binomial CDF,
        P(L_(r) <= q_alpha < L_(s)) = B(s-1) - B(r-1).
    Ranks are chosen so the coverage is at least ``level``. A bound that the
    sample is too small to provide is returned as -inf / +inf.
    """
    alpha = validate_confidence_level(alpha)
    level = validate_confidence_level(level)
    losses = np.sort(losses_from_returns(returns))
    m = losses.size
    cdf = stats.binom.cdf(np.arange(m + 1), m, alpha)  # cdf[j] = B(j)
    lo_target, hi_target = (1 - level) / 2, (1 + level) / 2

    below = np.nonzero(cdf <= lo_target)[0]          # candidates for r - 1
    r = int(below[-1]) + 1 if below.size else None   # r = 0 would mean no lower bound
    above = np.nonzero(cdf >= hi_target)[0]          # candidates for s - 1
    s = int(above[0]) + 1 if above.size else None
    if s is not None and s > m:
        s = None

    b_r = cdf[r - 1] if r is not None else 0.0
    b_s = cdf[s - 1] if s is not None else 1.0
    return QuantileInterval(
        lower=float(losses[r - 1]) if r is not None else -math.inf,
        upper=float(losses[s - 1]) if s is not None else math.inf,
        coverage=float(b_s - b_r),
        rank_lower=r,
        rank_upper=s,
    )


# ---------------------------------------------------------------------------
# Parametric (Gaussian)
# ---------------------------------------------------------------------------

def gaussian_var(mu: float, sigma: float, alpha: float) -> float:
    """VaR of L = -R when R ~ N(mu, sigma^2): -mu + sigma * Phi^{-1}(alpha)."""
    alpha = validate_confidence_level(alpha)
    if not (math.isfinite(mu) and math.isfinite(sigma)) or sigma < 0:
        raise ConfigError(f"need finite mu and sigma >= 0, got mu={mu}, sigma={sigma}")
    return float(-mu + sigma * stats.norm.ppf(alpha))


def estimate_moments(returns: pd.Series | np.ndarray, include_mean: bool) -> tuple[float, float]:
    """Sample mean (or 0 under the zero-mean specification) and std (ddof=1)."""
    r = -losses_from_returns(returns)
    if r.size < 2:
        raise InsufficientDataError("parametric estimate needs >= 2 observations")
    return (float(r.mean()) if include_mean else 0.0), float(r.std(ddof=1))


def parametric_var(
    returns: pd.Series | np.ndarray, alpha: float, *, include_mean: bool = False
) -> float:
    """Gaussian VaR with moments estimated from ``returns``.

    ``include_mean=False`` (primary): mu = 0. Note that sigma is still the
    sample standard deviation around the sample mean.
    """
    mu, sigma = estimate_moments(returns, include_mean)
    return gaussian_var(mu, sigma, alpha)


# ---------------------------------------------------------------------------
# Parametric (Student-t)
# ---------------------------------------------------------------------------

def _check_t(mu: float, scale: float, nu: float) -> None:
    if not (math.isfinite(mu) and math.isfinite(scale)) or scale < 0:
        raise ConfigError(f"need finite mu and scale >= 0, got mu={mu}, scale={scale}")
    if not (math.isfinite(nu) and nu > 2):
        raise ConfigError(f"degrees of freedom must exceed 2 (finite variance), got {nu}")


def t_scale_from_sigma(sigma: float, nu: float) -> float:
    """Scale s of a Student-t with nu > 2 degrees of freedom and standard deviation sigma."""
    _check_t(0.0, sigma, nu)
    return float(sigma * math.sqrt((nu - 2.0) / nu))


def student_t_var(mu: float, scale: float, nu: float, alpha: float) -> float:
    """VaR of L = -R when R = mu + scale * T, T ~ t_nu: -mu + scale * t_nu^{-1}(alpha)."""
    alpha = validate_confidence_level(alpha)
    _check_t(mu, scale, nu)
    return float(-mu + scale * stats.t.ppf(alpha, nu))
