"""Expected Shortfall models (Module C).

Definition (Acerbi and Tasche, 2002)
------------------------------------
    ES_alpha = (1 / (1 - alpha)) * integral_alpha^1 VaR_u du,

the average of all quantiles beyond alpha. For a continuous loss distribution
it equals E[L | L >= VaR_alpha]. Unlike VaR, ES is a coherent risk measure
(in particular, subadditive), and the 97.5% ES is the reference measure of
the Basel FRTB framework. This educational engine is NOT an FRTB model.

Historical estimator (decided in Phase 2: tail-integral definition)
--------------------------------------------------------------------
The empirical quantile function is the step function u -> L_(ceil(m u)),
which equals L_(j) on ((j-1)/m, j/m]. Integrating it from alpha to 1 with
k = ceil(m * alpha):

    ES_alpha = [ (k - m*alpha) * L_(k) + sum_{j=k+1}^{m} L_(j) ] / (m * (1 - alpha)).

The weights (k - m*alpha) + (m - k) = m(1 - alpha) sum correctly, so the
estimate is a weighted average of losses >= VaR, hence ES >= VaR always.
Example: m = 250, alpha = 0.975, m(1-alpha) = 6.25: the six largest losses
plus one quarter of the seventh, divided by 6.25.

Parametric Gaussian
-------------------
    ES_alpha = -mu + sigma * phi(z_alpha) / (1 - alpha),
obtained by integrating the normal quantile function (or, equivalently, from
E[Z | Z > z] = phi(z) / (1 - Phi(z)) for a standard normal Z).

Parametric Student-t (Phase 5)
------------------------------
For R = mu + s * T, T ~ t_nu, with q = t_nu^{-1}(alpha) and g_nu the t density,
    ES_alpha = -mu + s * g_nu(q) * (nu + q^2) / ((nu - 1) * (1 - alpha))
(McNeil, Frey and Embrechts, 2015). It tends to the Gaussian formula as nu -> inf.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.config import validate_confidence_level
from risk_engine.exceptions import ConfigError
from risk_engine.var import (
    _check_sample,
    _check_t,
    estimate_moments,
    losses_from_returns,
    tail_rank,
)


def historical_es(returns: pd.Series | np.ndarray, alpha: float) -> float:
    """Historical ES by the tail-integral definition (see module docstring)."""
    alpha = validate_confidence_level(alpha)
    losses = np.sort(losses_from_returns(returns))
    _check_sample(losses, alpha)
    m = losses.size
    k = tail_rank(m, alpha)
    weight_k = max(k - m * alpha, 0.0)  # in [0, 1); clipped against rounding noise
    tail_sum = weight_k * losses[k - 1] + losses[k:].sum()
    return float(tail_sum / (m * (1.0 - alpha)))


def gaussian_es(mu: float, sigma: float, alpha: float) -> float:
    """ES of L = -R when R ~ N(mu, sigma^2): -mu + sigma * phi(z_alpha) / (1 - alpha)."""
    alpha = validate_confidence_level(alpha)
    if not (math.isfinite(mu) and math.isfinite(sigma)) or sigma < 0:
        raise ConfigError(f"need finite mu and sigma >= 0, got mu={mu}, sigma={sigma}")
    z = stats.norm.ppf(alpha)
    return float(-mu + sigma * stats.norm.pdf(z) / (1.0 - alpha))


def parametric_es(
    returns: pd.Series | np.ndarray, alpha: float, *, include_mean: bool = False
) -> float:
    """Gaussian ES with moments estimated from ``returns`` (zero mean by default)."""
    mu, sigma = estimate_moments(returns, include_mean)
    return gaussian_es(mu, sigma, alpha)


def student_t_es(mu: float, scale: float, nu: float, alpha: float) -> float:
    """ES of L = -R when R = mu + scale * T, T ~ t_nu (see module docstring)."""
    alpha = validate_confidence_level(alpha)
    _check_t(mu, scale, nu)
    q = stats.t.ppf(alpha, nu)
    return float(-mu + scale * stats.t.pdf(q, nu) * (nu + q * q) / ((nu - 1.0) * (1.0 - alpha)))
