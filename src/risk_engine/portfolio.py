"""Portfolio analytics (Module A).

All functions take SIMPLE returns, because simple returns aggregate exactly
across assets:  R_p,t = sum_i w_i R_i,t.

Conventions
-----------
* Returns are daily, labelled by the end date of the return interval.
* Annualisation uses 252 trading days and the square-root-of-time rule for
  volatility, which assumes i.i.d. returns (an approximation).
* Sample (co)variances use ddof=1 (unbiased estimator) unless stated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.config import VALID_REBALANCING, validate_portfolio_value, validate_weights, validate_window
from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_obs(returns: pd.Series | pd.DataFrame, minimum: int, what: str) -> None:
    if len(returns) < minimum:
        raise InsufficientDataError(f"{what} needs >= {minimum} observations, got {len(returns)}")
    if returns.isna().to_numpy().any():
        raise DataError(f"{what}: returns contain missing values")


def align_weights(asset_returns: pd.DataFrame, weights: Mapping[str, float] | pd.Series) -> pd.Series:
    """Validate weights and order them like the columns of ``asset_returns``.

    Every asset with a weight must have returns and vice versa; a silent
    mismatch (e.g. a typo in a ticker) would otherwise drop an exposure.
    """
    w = validate_weights(weights)
    missing_returns = set(w.index) - set(asset_returns.columns)
    missing_weights = set(asset_returns.columns) - set(w.index)
    if missing_returns or missing_weights:
        raise ConfigError(
            f"weights/returns mismatch: no returns for {sorted(missing_returns)}, "
            f"no weight for {sorted(missing_weights)}"
        )
    return w.reindex(asset_returns.columns)


# ---------------------------------------------------------------------------
# Portfolio returns, value and P&L
# ---------------------------------------------------------------------------

def portfolio_returns(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    rebalancing: str = "daily_rebalanced",
) -> pd.Series:
    """Daily portfolio simple returns.

    ``daily_rebalanced``: weights are reset to target at every close, so
        R_p,t = w^T R_t   with constant w.
    ``buy_and_hold``: initial dollar amounts w_i * V_0 are held without
        trading, so each holding grows as prod_s (1 + R_i,s) and weights drift.
    """
    _require_obs(asset_returns, 1, "portfolio_returns")
    w = align_weights(asset_returns, weights)
    if rebalancing == "daily_rebalanced":
        rp = asset_returns @ w
    elif rebalancing == "buy_and_hold":
        holdings = (1.0 + asset_returns).cumprod() * w           # value per asset, V_0 = 1
        total = holdings.sum(axis=1)
        previous = total.shift(1).fillna(1.0)                     # V_0 = 1 before first return
        rp = total / previous - 1.0
    else:
        raise ConfigError(f"rebalancing must be one of {VALID_REBALANCING}, got {rebalancing!r}")
    return rp.rename("portfolio")


def drifting_weights(asset_returns: pd.DataFrame, weights: Mapping[str, float] | pd.Series) -> pd.DataFrame:
    """End-of-day weights under buy-and-hold: w_i,t = V_i,t / sum_j V_j,t."""
    w = align_weights(asset_returns, weights)
    holdings = (1.0 + asset_returns).cumprod() * w
    return holdings.div(holdings.sum(axis=1), axis=0)


def value_and_pnl(portfolio_rets: pd.Series, initial_value: float) -> pd.DataFrame:
    """Portfolio value path and daily P&L in USD.

    start_value_t = V_{t-1},  pnl_t = V_{t-1} * R_p,t,  end_value_t = V_{t-1} + pnl_t.
    """
    v0 = validate_portfolio_value(initial_value)
    _require_obs(portfolio_rets, 1, "value_and_pnl")
    end_value = v0 * (1.0 + portfolio_rets).cumprod()
    start_value = end_value.shift(1).fillna(v0)
    return pd.DataFrame(
        {"start_value": start_value, "pnl": start_value * portfolio_rets, "end_value": end_value}
    )


def cumulative_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Cumulative simple return since inception: prod_s (1 + R_s) - 1."""
    return (1.0 + returns).cumprod() - 1.0


# ---------------------------------------------------------------------------
# Moments: mean, volatility, covariance, correlation
# ---------------------------------------------------------------------------

def annualised_mean_return(returns: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Arithmetic mean daily return x 252 (the drift used in mean-variance formulas)."""
    _require_obs(returns, 1, "annualised_mean_return")
    return returns.mean() * TRADING_DAYS_PER_YEAR


def annualised_geometric_return(returns: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Compound annual growth rate: (prod (1 + R))^(252 / n) - 1."""
    _require_obs(returns, 1, "annualised_geometric_return")
    growth = (1.0 + returns).prod()
    return growth ** (TRADING_DAYS_PER_YEAR / len(returns)) - 1.0


def annualised_volatility(returns: pd.Series | pd.DataFrame, ddof: int = 1) -> float | pd.Series:
    """Sample standard deviation of daily returns x sqrt(252)."""
    _require_obs(returns, ddof + 1, "annualised_volatility")
    return returns.std(ddof=ddof) * np.sqrt(TRADING_DAYS_PER_YEAR)


def covariance_matrix(asset_returns: pd.DataFrame, *, annualise: bool = False, ddof: int = 1) -> pd.DataFrame:
    """Sample covariance matrix S = (1/(T-ddof)) sum_t (R_t - Rbar)(R_t - Rbar)^T."""
    _require_obs(asset_returns, ddof + 1, "covariance_matrix")
    cov = asset_returns.cov(ddof=ddof)
    return cov * TRADING_DAYS_PER_YEAR if annualise else cov


def correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation rho_ij = s_ij / (s_i s_j)."""
    _require_obs(asset_returns, 2, "correlation_matrix")
    return asset_returns.corr()


def portfolio_expected_return(mean_returns: pd.Series, weights: Mapping[str, float] | pd.Series) -> float:
    """E[R_p] = w^T mu (linearity of expectation)."""
    w = validate_weights(weights).reindex(mean_returns.index)
    if w.isna().any():
        raise ConfigError("weights and mean returns refer to different assets")
    return float(w @ mean_returns)


def portfolio_variance(cov: pd.DataFrame, weights: Mapping[str, float] | pd.Series) -> float:
    """Var(R_p) = w^T Sigma w (bilinearity of covariance)."""
    w = validate_weights(weights).reindex(cov.index)
    if w.isna().any() or list(cov.index) != list(cov.columns):
        raise ConfigError("covariance matrix and weights refer to different assets")
    return float(w @ cov @ w)


def portfolio_volatility(cov: pd.DataFrame, weights: Mapping[str, float] | pd.Series) -> float:
    """sigma_p = sqrt(w^T Sigma w)."""
    var = portfolio_variance(cov, weights)
    if var < -1e-15:
        raise DataError(f"negative portfolio variance {var}: covariance matrix is not PSD")
    return float(np.sqrt(max(var, 0.0)))


def rolling_volatility(
    returns: pd.Series | pd.DataFrame, window: int, *, annualise: bool = True
) -> pd.Series | pd.DataFrame:
    """Backward-looking rolling standard deviation.

    The value on date t uses returns from t-window+1 to t INCLUSIVE, so it is
    an estimate *after* observing day t. (For forecasting day t, it must be
    lagged by one day; that is done explicitly in the backtesting module.)
    The first ``window - 1`` values are NaN by construction.
    """
    window = validate_window(window, name="rolling window")
    _require_obs(returns, window, "rolling_volatility")
    vol = returns.rolling(window=window, min_periods=window).std(ddof=1)
    return vol * np.sqrt(TRADING_DAYS_PER_YEAR) if annualise else vol


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MaxDrawdown:
    """Largest peak-to-trough fall of the wealth index.

    ``peak_date`` is None when the peak is the inception value (before the
    first return). ``recovery_date`` is None if the previous peak has not
    been regained by the end of the sample.
    """

    depth: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp
    recovery_date: pd.Timestamp | None


def drawdown_series(returns: pd.Series) -> pd.Series:
    """DD_t = 1 - W_t / max_{s<=t} W_s with wealth W_t = prod (1 + R), W_0 = 1."""
    _require_obs(returns, 1, "drawdown_series")
    wealth = (1.0 + returns).cumprod()
    running_peak = wealth.cummax().clip(lower=1.0)  # inception wealth W_0 = 1 counts as a peak
    return (1.0 - wealth / running_peak).rename("drawdown")


def max_drawdown(returns: pd.Series) -> MaxDrawdown:
    """Maximum drawdown with its peak, trough and recovery dates."""
    dd = drawdown_series(returns)
    wealth = (1.0 + returns).cumprod()
    trough = dd.idxmax()
    depth = float(dd.loc[trough])
    if depth == 0.0:
        return MaxDrawdown(0.0, None, trough, None)
    peak_value = max(float(wealth.loc[:trough].max()), 1.0)
    before = wealth.loc[:trough]
    at_peak = before[before >= peak_value]
    peak_date = None if at_peak.empty else at_peak.index[-1]
    after = wealth.loc[trough:]
    recovered = after[after >= peak_value]
    recovery_date = None if recovered.empty else recovered.index[0]
    return MaxDrawdown(depth, peak_date, trough, recovery_date)


# ---------------------------------------------------------------------------
# Summaries and exposures
# ---------------------------------------------------------------------------

def return_summary(returns: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics, including evidence on (non-)normality.

    * skewness: E[(R-mu)^3]/sigma^3, 0 for a normal distribution;
    * excess kurtosis: E[(R-mu)^4]/sigma^4 - 3, 0 for a normal distribution,
      > 0 means fatter tails than normal;
    * Jarque-Bera test of H0: skewness = 0 and excess kurtosis = 0.
    """
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    _require_obs(frame, 3, "return_summary")
    rows = {}
    for col in frame.columns:
        x = frame[col].to_numpy()
        jb = stats.jarque_bera(x)
        rows[col] = {
            "observations": len(x),
            "mean_daily": x.mean(),
            "vol_daily": x.std(ddof=1),
            "ann_mean_arithmetic": x.mean() * TRADING_DAYS_PER_YEAR,
            "ann_volatility": x.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR),
            "skewness": stats.skew(x, bias=False),
            "excess_kurtosis": stats.kurtosis(x, fisher=True, bias=False),
            "worst_day": x.min(),
            "best_day": x.max(),
            "jarque_bera_stat": jb.statistic,
            "jarque_bera_pvalue": jb.pvalue,
        }
    return pd.DataFrame(rows).T


def exposure_table(
    weights: Mapping[str, float] | pd.Series,
    portfolio_value: float,
    asset_names: Mapping[str, str] | None = None,
    asset_classes: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Capital allocation per asset in % and USD (a *capital*, not *risk*, view)."""
    w = validate_weights(weights)
    v = validate_portfolio_value(portfolio_value)
    table = pd.DataFrame({"weight": w, "exposure_usd": w * v})
    if asset_names is not None:
        table.insert(0, "asset", [asset_names.get(t, t) for t in w.index])
    if asset_classes is not None:
        table.insert(1 if asset_names is not None else 0, "asset_class",
                     [asset_classes.get(t, "Unclassified") for t in w.index])
    return table


def asset_class_exposure(exposures: pd.DataFrame) -> pd.DataFrame:
    """Aggregate an :func:`exposure_table` by asset class."""
    if "asset_class" not in exposures.columns:
        raise ConfigError("exposure table has no asset_class column")
    return exposures.groupby("asset_class")[["weight", "exposure_usd"]].sum().sort_values(
        "weight", ascending=False
    )
