"""Risk attribution by Euler allocation (Module F).

Decided in Phase 5 (owner approved)
-----------------------------------
For a risk measure rho(w) that is positively homogeneous of degree 1
(rho(c w) = c rho(w) for c > 0), Euler's theorem for homogeneous functions
gives an exact decomposition:

    rho(w) = sum_i w_i * d rho / d w_i .

* Marginal contribution   MCR_i = d rho / d w_i  (risk added per unit of weight)
* Component contribution  CCR_i = w_i * MCR_i     (sums exactly to rho)
* Percentage contribution  CCR_i / rho            (sums to 100%; can be < 0 for a hedge)

Closed forms (Sigma = covariance of daily returns, sigma_p = sqrt(w' Sigma w)):

* Volatility:                 MCR = Sigma w / sigma_p
* Elliptical VaR / ES:        rho = -w' mu + k sigma_p  ->  MCR = -mu + k Sigma w / sigma_p,
  with k = z_alpha (Gaussian VaR), phi(z_alpha)/(1-alpha) (Gaussian ES), or the
  Student-t equivalents scaled by sqrt((nu-2)/nu).
* Historical ES: with the scenario days ordered by PORTFOLIO loss and the same
  tail weights as :func:`risk_engine.expected_shortfall.historical_es`,
      CCR_i = sum_j omega_j * (-w_i R_{i,(j)}),
  i.e. asset i's average loss on the portfolio's worst days. Because the
  portfolio loss is the sum of the asset losses, the CCRs add up to the
  historical ES exactly.

MCR_i is a partial derivative holding the other weights fixed (not a
budget-neutral swap), and describes small changes only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.config import validate_confidence_level, validate_weights
from risk_engine.exceptions import ConfigError, DataError
from risk_engine.var import _check_sample, tail_rank

RECONCILIATION_TOLERANCE = 1e-10


@dataclass
class Attribution:
    """Euler decomposition of one risk measure."""

    measure: str
    total: float
    table: pd.DataFrame     # weight, mcr, ccr, pct_contribution

    @property
    def reconciliation_error(self) -> float:
        return float(self.table["ccr"].sum() - self.total)


def _frame(measure: str, w: pd.Series, mcr: np.ndarray, total: float) -> Attribution:
    ccr = w.to_numpy() * mcr
    if abs(ccr.sum() - total) > RECONCILIATION_TOLERANCE * max(1.0, abs(total)):
        raise DataError(f"{measure}: contributions {ccr.sum()} do not reconcile to the total {total}")
    table = pd.DataFrame({"weight": w, "mcr": mcr, "ccr": ccr,
                          "pct_contribution": ccr / total if total != 0 else np.nan}, index=w.index)
    return Attribution(measure=measure, total=float(total), table=table)


def _aligned(cov: pd.DataFrame, weights: Mapping[str, float] | pd.Series) -> tuple[pd.Series, np.ndarray]:
    w = validate_weights(weights)
    if set(cov.index) != set(w.index) or set(cov.columns) != set(w.index):
        raise ConfigError("covariance matrix and weights must cover the same assets")
    s = cov.loc[w.index, w.index].to_numpy(dtype=float)
    if not np.allclose(s, s.T):
        raise DataError("covariance matrix must be symmetric")
    return w, s


def volatility_attribution(cov: pd.DataFrame, weights: Mapping[str, float] | pd.Series) -> Attribution:
    """Euler decomposition of sigma_p = sqrt(w' Sigma w)."""
    w, s = _aligned(cov, weights)
    sw = s @ w.to_numpy()
    sigma = math.sqrt(float(w.to_numpy() @ sw))
    if sigma == 0:
        raise DataError("portfolio volatility is zero; contributions are undefined")
    return _frame("Volatility", w, sw / sigma, sigma)


def elliptical_multiplier(alpha: float, measure: str, nu: float | None = None) -> float:
    """k such that rho = k * sigma_p for a zero-mean Gaussian (nu None) or Student-t model."""
    alpha = validate_confidence_level(alpha)
    if measure not in ("VaR", "ES"):
        raise ConfigError("measure must be 'VaR' or 'ES'")
    if nu is None:
        z = stats.norm.ppf(alpha)
        return float(z if measure == "VaR" else stats.norm.pdf(z) / (1 - alpha))
    if not nu > 2:
        raise ConfigError("nu must exceed 2")
    q = stats.t.ppf(alpha, nu)
    k = q if measure == "VaR" else stats.t.pdf(q, nu) * (nu + q * q) / ((nu - 1) * (1 - alpha))
    return float(k * math.sqrt((nu - 2) / nu))


def elliptical_attribution(
    cov: pd.DataFrame, weights: Mapping[str, float] | pd.Series, alpha: float, measure: str = "VaR", *,
    nu: float | None = None, mean: pd.Series | None = None,
) -> Attribution:
    """Gaussian (nu=None) or Student-t VaR/ES decomposition: rho = -w'mu + k sigma_p."""
    w, s = _aligned(cov, weights)
    k = elliptical_multiplier(alpha, measure, nu)
    sw = s @ w.to_numpy()
    sigma = math.sqrt(float(w.to_numpy() @ sw))
    mu = np.zeros(len(w)) if mean is None else mean.reindex(w.index).to_numpy(dtype=float)
    mcr = -mu + k * sw / sigma
    total = float(-(w.to_numpy() @ mu) + k * sigma)
    model = "Gaussian" if nu is None else f"Student-t (nu={nu:.1f})"
    return _frame(f"{model} {measure} {alpha:.1%}", w, mcr, total)


def historical_es_attribution(
    asset_returns: pd.DataFrame, weights: Mapping[str, float] | pd.Series, alpha: float,
) -> Attribution:
    """Each asset's weighted average loss on the portfolio's tail days (reconciles to historical ES)."""
    alpha = validate_confidence_level(alpha)
    w = validate_weights(weights)
    if set(asset_returns.columns) != set(w.index):
        raise ConfigError("asset returns and weights must cover the same assets")
    x = asset_returns[list(w.index)].to_numpy(dtype=float)
    if not np.all(np.isfinite(x)):
        raise DataError("asset returns contain NaN or infinite values")
    asset_losses = -x * w.to_numpy()                  # -w_i R_i,t
    port_losses = asset_losses.sum(axis=1)
    _check_sample(port_losses, alpha)
    m = port_losses.size
    order = np.argsort(port_losses, kind="stable")
    k = tail_rank(m, alpha)
    omega = np.zeros(m)
    omega[k:] = 1.0
    omega[k - 1] = max(k - m * alpha, 0.0)
    omega /= m * (1.0 - alpha)
    ccr = omega @ asset_losses[order]
    total = float(omega @ port_losses[order])
    with np.errstate(divide="ignore", invalid="ignore"):
        mcr = np.where(w.to_numpy() != 0, ccr / w.to_numpy(), np.nan)
    att = _frame(f"Historical ES {alpha:.1%}", w, mcr, total)
    att.table["ccr"] = ccr                            # exact even where a weight is zero
    return att


def capital_vs_risk(attributions: list[Attribution]) -> pd.DataFrame:
    """Weight next to each measure's percentage contribution, one column per measure."""
    if not attributions:
        raise ConfigError("no attributions given")
    out = pd.DataFrame({"capital": attributions[0].table["weight"]})
    for a in attributions:
        out[a.measure] = a.table["pct_contribution"]
    return out
