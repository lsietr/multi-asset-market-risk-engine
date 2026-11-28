"""Monte Carlo VaR / ES and the multivariate Student-t model (Module B extension).

Decided in Phase 5 (owner approved)
-----------------------------------
* Primary: multivariate normal asset returns, zero mean, covariance = the
  estimation window's sample covariance Sigma (ddof = 1), simulated through
  the Cholesky factor Sigma = L L^T:   R = L Z,  Z ~ N(0, I).
* Fat-tail sensitivity: multivariate Student-t with nu degrees of freedom and
  the SAME covariance:   R = L_S Z / sqrt(W / nu),  W ~ chi^2_nu,
  S = Sigma (nu - 2) / nu  (so Cov(R) = Sigma for nu > 2).
  nu is estimated by maximum likelihood with location 0 and covariance fixed
  at Sigma (a one-dimensional profile likelihood, see :func:`fit_t_dof`).
* 100,000 simulations, fixed seed; the Monte Carlo standard error is
  estimated by batch means (20 batches, each with >= 10 tail draws), and a distribution-free interval for VaR comes
  from order statistics of the simulated losses.

Portfolio losses are L = -w^T R with today's (constant) weights. For a
linear portfolio, w^T R is exactly univariate normal (or t) with
sigma_p^2 = w^T Sigma w, so Monte Carlo must converge to the closed forms:
that convergence is the validation. Simulation earns its keep for
non-linear positions (e.g. options), which this engine does not hold.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from risk_engine.backtesting import VaRForecasts
from risk_engine.config import validate_confidence_level, validate_weights, validate_window
from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError
from risk_engine.expected_shortfall import gaussian_es, historical_es, student_t_es
from risk_engine.var import (
    QuantileInterval,
    gaussian_var,
    historical_var,
    historical_var_interval,
    min_observations,
    student_t_var,
    t_scale_from_sigma,
)

DISTRIBUTIONS = ("normal", "t")
DOF_BOUNDS = (2.1, 500.0)
#: Batch-means standard errors need enough tail draws in every batch to be reliable.
MIN_TAIL_PER_BATCH = 10
MODEL_NAMES = {"normal": "Monte Carlo (Gaussian)", "t": "Monte Carlo (Student-t)"}
T_MODEL = "Student-t (zero mean)"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _asset_matrix(asset_returns: pd.DataFrame | np.ndarray, minimum: int = 2) -> np.ndarray:
    x = np.asarray(asset_returns, dtype=float)
    if x.ndim != 2:
        raise DataError("asset returns must be a 2-D table (days x assets)")
    if not np.all(np.isfinite(x)):
        raise DataError("asset returns contain NaN or infinite values")
    if x.shape[0] < minimum:
        raise InsufficientDataError(f"need >= {minimum} days of asset returns, got {x.shape[0]}")
    return x


#: Smallest admissible eigenvalue of a covariance matrix, relative to its largest.
_MIN_RELATIVE_EIGENVALUE = 1e-10


def cholesky(cov: np.ndarray) -> np.ndarray:
    """Lower-triangular L with L L^T = cov; fails loudly if cov is not positive definite.

    A numerically singular matrix (e.g. two identical assets) can survive the
    factorisation through rounding, so eigenvalues are checked explicitly.
    """
    cov = np.asarray(cov, dtype=float)
    eig = np.linalg.eigvalsh(cov)
    if eig[0] <= _MIN_RELATIVE_EIGENVALUE * max(eig[-1], 0.0):
        raise DataError("covariance matrix is not positive definite (duplicate or collinear assets?)")
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        raise DataError("covariance matrix is not positive definite (duplicate or collinear assets?)") from None


def _weight_vector(weights: Mapping[str, float] | pd.Series, columns: Sequence[str]) -> np.ndarray:
    w = validate_weights(weights)
    if set(w.index) != set(columns):
        raise ConfigError(f"weights {sorted(w.index)} do not match assets {sorted(columns)}")
    return w.reindex(list(columns)).to_numpy()


# ---------------------------------------------------------------------------
# Student-t degrees of freedom
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TFit:
    """Profile-likelihood estimate of nu with location 0 and covariance fixed at Sigma."""

    nu: float
    log_likelihood: float
    n_obs: int
    at_upper_bound: bool     # True: the data look Gaussian (nu -> infinity)


def t_log_likelihood(nu: float, mahalanobis: np.ndarray, d: int, log_det_cov: float) -> float:
    """Log-likelihood of a zero-mean multivariate t with covariance Sigma.

    With S = Sigma (nu-2)/nu and delta_t = x_t^T Sigma^{-1} x_t:
      l(nu) = m [lnG((nu+d)/2) - lnG(nu/2) - (d/2) ln((nu-2) pi)] - (m/2) ln|Sigma|
              - ((nu+d)/2) sum_t ln(1 + delta_t / (nu-2)).
    """
    m = mahalanobis.size
    const = special.gammaln((nu + d) / 2) - special.gammaln(nu / 2) - 0.5 * d * math.log((nu - 2) * math.pi)
    return float(m * const - 0.5 * m * log_det_cov
                 - 0.5 * (nu + d) * np.sum(np.log1p(mahalanobis / (nu - 2))))


def fit_t_dof(asset_returns: pd.DataFrame | np.ndarray, bounds: tuple[float, float] = DOF_BOUNDS) -> TFit:
    """Maximum-likelihood nu on [bounds], covariance fixed at the sample covariance."""
    x = _asset_matrix(asset_returns, minimum=10)
    cov = np.cov(x, rowvar=False, ddof=1).reshape(x.shape[1], x.shape[1])
    L = cholesky(cov)
    y = np.linalg.solve(L, x.T)                       # L^{-1} x_t
    maha = np.sum(y * y, axis=0)                      # x_t^T Sigma^{-1} x_t
    log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
    d = x.shape[1]
    res = optimize.minimize_scalar(lambda v: -t_log_likelihood(v, maha, d, log_det),
                                   bounds=bounds, method="bounded", options={"xatol": 1e-4})
    nu = float(res.x)
    return TFit(nu=nu, log_likelihood=-float(res.fun), n_obs=x.shape[0],
                at_upper_bound=nu > bounds[1] - 1e-2)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_returns(cov: np.ndarray, n_sims: int, rng: np.random.Generator, *,
                     distribution: str = "normal", nu: float | None = None) -> np.ndarray:
    """Draw ``n_sims`` zero-mean return vectors with covariance ``cov``."""
    if distribution not in DISTRIBUTIONS:
        raise ConfigError(f"distribution must be one of {DISTRIBUTIONS}")
    n_sims = validate_window(n_sims, minimum=100, name="number of simulations")
    L = cholesky(cov)
    z = rng.standard_normal((n_sims, L.shape[0]))
    if distribution == "normal":
        return z @ L.T
    if nu is None or not nu > 2:
        raise ConfigError("Student-t simulation needs nu > 2")
    w = rng.chisquare(nu, size=(n_sims, 1))
    return (z @ L.T) * math.sqrt((nu - 2.0) / nu) / np.sqrt(w / nu)


@dataclass(frozen=True)
class MCEstimate:
    model: str
    alpha: float
    var: float
    es: float
    var_se: float
    es_se: float
    var_interval: QuantileInterval
    closed_form_var: float
    closed_form_es: float
    n_sims: int
    nu: float | None


def _batch_se(port_returns: np.ndarray, alpha: float, n_batches: int) -> tuple[float, float]:
    """Batch-means standard errors of the VaR and ES estimators."""
    batches = np.array_split(port_returns, n_batches)
    v = np.array([historical_var(b, alpha) for b in batches])
    e = np.array([historical_es(b, alpha) for b in batches])
    return float(v.std(ddof=1) / math.sqrt(n_batches)), float(e.std(ddof=1) / math.sqrt(n_batches))


def monte_carlo_var_es(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    confidence_levels: Sequence[float],
    *,
    distribution: str = "normal",
    n_sims: int = 100_000,
    seed: int = 42,
    n_batches: int = 20,
    nu: float | None = None,
) -> list[MCEstimate]:
    """Monte Carlo VaR and ES of today's portfolio from one estimation window.

    The same order-statistic and tail-integral estimators as historical
    simulation are applied to the simulated losses, so the only difference
    from Phase 2 is where the scenarios come from.
    """
    x = _asset_matrix(asset_returns)
    w = _weight_vector(weights, list(asset_returns.columns))
    alphas = [validate_confidence_level(a) for a in confidence_levels]
    per_batch = n_sims // n_batches
    if any(per_batch * (1 - a) < MIN_TAIL_PER_BATCH for a in alphas):
        raise ConfigError(f"{n_sims:,} simulations in {n_batches} batches leave fewer than {MIN_TAIL_PER_BATCH} "
                          "tail observations per batch; increase n_sims (e.g. 20,000 at 99%)")
    cov = np.cov(x, rowvar=False, ddof=1)
    if distribution == "t" and nu is None:
        nu = fit_t_dof(x).nu
    sims = simulate_returns(cov, n_sims, np.random.default_rng(seed), distribution=distribution, nu=nu)
    port = sims @ w
    sigma_p = math.sqrt(float(w @ cov @ w))
    out = []
    for a in alphas:
        if distribution == "normal":
            cf_var, cf_es = gaussian_var(0.0, sigma_p, a), gaussian_es(0.0, sigma_p, a)
        else:
            s = t_scale_from_sigma(sigma_p, nu)
            cf_var, cf_es = student_t_var(0.0, s, nu, a), student_t_es(0.0, s, nu, a)
        var_se, es_se = _batch_se(port, a, n_batches)
        out.append(MCEstimate(
            model=MODEL_NAMES[distribution], alpha=a,
            var=historical_var(port, a), es=historical_es(port, a), var_se=var_se, es_se=es_se,
            var_interval=historical_var_interval(port, a, level=0.95),
            closed_form_var=cf_var, closed_form_es=cf_es, n_sims=n_sims,
            nu=nu if distribution == "t" else None,
        ))
    return out


def model_comparison_table(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    confidence_levels: Sequence[float],
    portfolio_value: float,
    *,
    n_sims: int = 100_000,
    seed: int = 42,
    n_batches: int = 20,
) -> pd.DataFrame:
    """Closed-form vs Monte Carlo VaR/ES for the Gaussian and Student-t models."""
    nu = fit_t_dof(asset_returns).nu
    rows = []
    for dist in DISTRIBUTIONS:
        for est in monte_carlo_var_es(asset_returns, weights, confidence_levels, distribution=dist,
                                      n_sims=n_sims, seed=seed, n_batches=n_batches, nu=nu):
            rows.append({
                "model": "Gaussian (zero mean)" if dist == "normal" else T_MODEL, "confidence": est.alpha,
                "closed_form_var": est.closed_form_var, "mc_var": est.var, "mc_var_se": est.var_se,
                "closed_form_es": est.closed_form_es, "mc_es": est.es, "mc_es_se": est.es_se,
                "var_z": (est.var - est.closed_form_var) / est.var_se if est.var_se > 0 else np.nan,
                "es_z": (est.es - est.closed_form_es) / est.es_se if est.es_se > 0 else np.nan,
                "var_usd": est.var * portfolio_value, "es_usd": est.es * portfolio_value,
            })
    table = pd.DataFrame(rows).set_index(["model", "confidence"])
    table.attrs.update(nu=nu, n_sims=n_sims, seed=seed, n_obs=len(asset_returns),
                       window_start=asset_returns.index[0], window_end=asset_returns.index[-1])
    return table


# ---------------------------------------------------------------------------
# Rolling forecasts for backtesting (asset-level models)
# ---------------------------------------------------------------------------

def _rolling_setup(asset_returns: pd.DataFrame, weights, window: int, confidence_levels):
    x = _asset_matrix(asset_returns)
    w = _weight_vector(weights, list(asset_returns.columns))
    window = validate_window(window, name="backtest window")
    alphas = [validate_confidence_level(a) for a in confidence_levels]
    if len(x) <= window:
        raise InsufficientDataError(f"need more than {window} days, have {len(x)}")
    if window < max(min_observations(a) for a in alphas):
        raise InsufficientDataError(f"window {window} too short for the requested confidence levels")
    return x, w, window, alphas


def _forecasts(out: dict, asset_returns: pd.DataFrame, x: np.ndarray, w: np.ndarray, window: int) -> VaRForecasts:
    dates = asset_returns.index[window:]
    var = pd.DataFrame(out, index=dates)
    var.columns = pd.MultiIndex.from_tuples(var.columns, names=["model", "alpha"])
    realised = pd.Series(-(x[window:] @ w), index=dates, name="realised_loss")
    return VaRForecasts(var=var, realised_loss=realised, window=window)


def rolling_student_t_forecasts(
    asset_returns: pd.DataFrame, weights, window: int, confidence_levels: Sequence[float],
) -> tuple[VaRForecasts, pd.Series]:
    """Closed-form Student-t VaR each day from the previous ``window`` days only.

    Returns the forecasts and the estimated nu for each forecast date.
    """
    x, w, window, alphas = _rolling_setup(asset_returns, weights, window, confidence_levels)
    n_fc = len(x) - window
    out = {(T_MODEL, a): np.empty(n_fc) for a in alphas}
    nus = np.empty(n_fc)
    for i in range(n_fc):
        sample = x[i:i + window]                       # days t-window .. t-1, t = window + i
        nu = fit_t_dof(sample).nu
        sigma_p = math.sqrt(float(w @ np.cov(sample, rowvar=False, ddof=1) @ w))
        s = t_scale_from_sigma(sigma_p, nu)
        nus[i] = nu
        for a in alphas:
            out[(T_MODEL, a)][i] = student_t_var(0.0, s, nu, a)
    fc = _forecasts(out, asset_returns, x, w, window)
    return fc, pd.Series(nus, index=fc.var.index, name="nu")


def rolling_monte_carlo_forecasts(
    asset_returns: pd.DataFrame, weights, window: int, confidence_levels: Sequence[float], *,
    n_sims: int = 10_000, seed: int = 42, distributions: Sequence[str] = DISTRIBUTIONS,
) -> VaRForecasts:
    """Monte Carlo VaR each day from the previous ``window`` days; one reproducible stream per day."""
    x, w, window, alphas = _rolling_setup(asset_returns, weights, window, confidence_levels)
    n_fc = len(x) - window
    streams = np.random.SeedSequence(seed).spawn(n_fc)
    out = {(MODEL_NAMES[d], a): np.empty(n_fc) for d in distributions for a in alphas}
    for i in range(n_fc):
        sample = x[i:i + window]
        cov = np.cov(sample, rowvar=False, ddof=1)
        rng = np.random.default_rng(streams[i])
        for d in distributions:
            nu = fit_t_dof(sample).nu if d == "t" else None
            port = simulate_returns(cov, n_sims, rng, distribution=d, nu=nu) @ w
            for a in alphas:
                out[(MODEL_NAMES[d], a)][i] = historical_var(port, a)
    return _forecasts(out, asset_returns, x, w, window)


def combine_forecasts(*forecasts: VaRForecasts) -> VaRForecasts:
    """Put several models' forecasts side by side (same dates and realised losses required)."""
    first = forecasts[0]
    for f in forecasts[1:]:
        if not f.var.index.equals(first.var.index) or not np.allclose(f.realised_loss, first.realised_loss):
            raise DataError("forecasts cover different dates or realised losses")
    var = pd.concat([f.var for f in forecasts], axis=1)
    return VaRForecasts(var=var, realised_loss=first.realised_loss, window=first.window)
