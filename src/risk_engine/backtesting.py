"""VaR backtesting and model validation (Module D).

Out-of-sample, one-day-ahead forecasts
--------------------------------------
For each date t with at least ``window`` earlier returns,

    VaR_{t|t-1} = model( R_{t-window}, ..., R_{t-1} )        (R_t is NOT used)

and the forecast is compared with the realised loss L_t = -R_t. An exception
(a "VaR breach") is I_t = 1{L_t > VaR_{t|t-1}}.

If the model is correct, I_t are i.i.d. Bernoulli(p) with p = 1 - alpha, so
the exception count over T days is Binomial(T, p).

Tests
-----
* Kupiec (1995) proportion-of-failures (unconditional coverage), H0: P(I=1) = p.
* Christoffersen (1998) independence, H0: exceptions do not cluster
  (first-order Markov alternative).
* Conditional coverage LR_cc = LR_pof + LR_ind ~ chi^2(2).
* Basel (1996) traffic-light zones as a reference for 99% VaR over 250 days.

All likelihoods use the convention 0 * log(0) = 0 (``scipy.special.xlogy``),
which handles zero exceptions, all exceptions and empty transition counts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from risk_engine.config import validate_confidence_level, validate_window
from risk_engine.exceptions import DataError, InsufficientDataError
from risk_engine.var import historical_var, min_observations, parametric_var

VaRModel = Callable[[np.ndarray, float], float]

DEFAULT_MODELS: dict[str, VaRModel] = {
    "Historical": historical_var,
    "Gaussian (zero mean)": lambda r, a: parametric_var(r, a, include_mean=False),
}


# ---------------------------------------------------------------------------
# Forecasts and exceptions
# ---------------------------------------------------------------------------

@dataclass
class VaRForecasts:
    """One-day-ahead VaR forecasts aligned with realised losses.

    ``var`` is indexed by the date t being forecast; columns are
    (model, alpha). ``realised_loss`` holds L_t on the same dates.
    """

    var: pd.DataFrame
    realised_loss: pd.Series
    window: int

    def exceptions(self) -> pd.DataFrame:
        """I_t = 1 if L_t > VaR_{t|t-1} (strict inequality), as integers."""
        return self.var.lt(self.realised_loss, axis=0).astype(int)


def rolling_var_forecasts(
    portfolio_rets: pd.Series,
    window: int,
    confidence_levels: Sequence[float],
    models: Mapping[str, VaRModel] | None = None,
) -> VaRForecasts:
    """Rolling-window, out-of-sample, one-day-ahead VaR forecasts.

    The forecast for position i uses positions i-window, ..., i-1 only. Every
    model is the same function used for spot risk in Phase 2, so backtested
    and reported VaR are guaranteed to be the same estimator.
    """
    window = validate_window(window, name="backtest window")
    alphas = [validate_confidence_level(a) for a in confidence_levels]
    models = dict(DEFAULT_MODELS if models is None else models)
    r = portfolio_rets.to_numpy(dtype=float)
    if not np.all(np.isfinite(r)):
        raise DataError("portfolio returns contain NaN or infinite values")
    if len(r) <= window:
        raise InsufficientDataError(f"need more than {window} returns, have {len(r)}")
    for a in alphas:
        if window < min_observations(a):
            raise InsufficientDataError(f"window {window} too short for alpha={a}")

    n_fc = len(r) - window
    out: dict[tuple[str, float], np.ndarray] = {}
    for name, model in models.items():
        for a in alphas:
            values = np.empty(n_fc)
            for i in range(n_fc):
                t = window + i
                values[i] = model(r[t - window:t], a)    # strictly before t
            out[(name, a)] = values

    dates = portfolio_rets.index[window:]
    var = pd.DataFrame(out, index=dates)
    var.columns = pd.MultiIndex.from_tuples(var.columns, names=["model", "alpha"])
    realised = pd.Series(-r[window:], index=dates, name="realised_loss")
    return VaRForecasts(var=var, realised_loss=realised, window=window)


def rolling_exception_count(exceptions: pd.DataFrame | pd.Series, window: int = 250) -> pd.DataFrame | pd.Series:
    """Number of exceptions in the trailing ``window`` days (NaN until full)."""
    return exceptions.rolling(window, min_periods=window).sum()


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TestResult:
    """Likelihood-ratio statistic, its chi-squared p-value and degrees of freedom."""

    __test__ = False  # not a pytest test class
    statistic: float
    p_value: float
    df: int


def kupiec_pof(n_obs: int, n_exceptions: int, p: float) -> TestResult:
    """Kupiec proportion-of-failures likelihood-ratio test.

    LR = -2 [ log L(p) - log L(p_hat) ],  p_hat = x / T,
    log L(q) = (T - x) log(1 - q) + x log(q).
    Under H0, LR -> chi^2(1). With x = 0: LR = -2 T log(1 - p).
    """
    if n_obs < 1 or not 0 <= n_exceptions <= n_obs:
        raise DataError(f"invalid counts: T={n_obs}, x={n_exceptions}")
    if not 0 < p < 1:
        raise DataError(f"exception probability must be in (0, 1), got {p}")
    T, x = n_obs, n_exceptions
    p_hat = x / T
    log_l0 = xlogy(T - x, 1 - p) + xlogy(x, p)
    log_l1 = xlogy(T - x, 1 - p_hat) + xlogy(x, p_hat)
    lr = max(-2.0 * (log_l0 - log_l1), 0.0)
    return TestResult(lr, float(stats.chi2.sf(lr, 1)), 1)


@dataclass(frozen=True)
class IndependenceResult(TestResult):
    n00: int = 0
    n01: int = 0
    n10: int = 0
    n11: int = 0


def christoffersen_independence(exceptions: Sequence[int] | np.ndarray | pd.Series) -> IndependenceResult:
    """Christoffersen (1998) test of independence against first-order Markov dependence.

    n_ij counts transitions from I_{t-1} = i to I_t = j. Under the alternative,
    pi01 = P(I_t=1 | I_{t-1}=0) and pi11 = P(I_t=1 | I_{t-1}=1) may differ;
    under H0 both equal pi. LR_ind = -2 [log L(pi) - log L(pi01, pi11)] -> chi^2(1).

    With few exceptions (e.g. n11 = 0 or n10 + n11 small) the chi^2
    approximation is poor; interpret p-values cautiously.
    """
    i = np.asarray(exceptions, dtype=int).ravel()
    if i.size < 2:
        raise InsufficientDataError("independence test needs >= 2 observations")
    if not np.isin(i, (0, 1)).all():
        raise DataError("exception indicators must be 0 or 1")
    prev, curr = i[:-1], i[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum())
    n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum())
    n11 = int(((prev == 1) & (curr == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_alt = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    log_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    lr = max(-2.0 * (log_null - log_alt), 0.0)
    return IndependenceResult(lr, float(stats.chi2.sf(lr, 1)), 1, n00, n01, n10, n11)


def conditional_coverage(exceptions: Sequence[int] | np.ndarray | pd.Series, p: float) -> TestResult:
    """Joint test of correct coverage and independence: LR_pof + LR_ind ~ chi^2(2)."""
    i = np.asarray(exceptions, dtype=int).ravel()
    lr = kupiec_pof(i.size, int(i.sum()), p).statistic + christoffersen_independence(i).statistic
    return TestResult(lr, float(stats.chi2.sf(lr, 2)), 2)


def basel_traffic_light(n_exceptions: int, n_obs: int = 250, p: float = 0.01) -> str:
    """Basel (1996) zone from the cumulative binomial probability of <= x exceptions.

    green: P(X <= x) < 95%; yellow: < 99.99%; red: otherwise.
    For T = 250, p = 1% this gives green 0-4, yellow 5-9, red >= 10.
    A REFERENCE only: this engine is not a regulatory model.
    """
    cdf = stats.binom.cdf(n_exceptions, n_obs, p)
    if cdf < 0.95:
        return "green"
    if cdf < 0.9999:
        return "yellow"
    return "red"


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def backtest_summary(forecasts: VaRForecasts, significance: float = 0.05) -> pd.DataFrame:
    """One row per (model, alpha) with coverage and independence test results."""
    exc = forecasts.exceptions()
    rows = []
    for (model, alpha), col in exc.items():
        i = col.to_numpy()
        T, x, p = i.size, int(i.sum()), 1 - alpha
        pof = kupiec_pof(T, x, p)
        ind = christoffersen_independence(i)
        cc = conditional_coverage(i, p)
        last = i[-250:]
        rows.append({
            "model": model, "alpha": alpha, "days": T,
            "expected": T * p, "observed": x, "rate": x / T,
            "kupiec_lr": pof.statistic, "kupiec_p": pof.p_value,
            "christoffersen_lr": ind.statistic, "christoffersen_p": ind.p_value,
            "cc_lr": cc.statistic, "cc_p": cc.p_value,
            "reject_coverage": pof.p_value < significance,
            "reject_independence": ind.p_value < significance,
            "last250_exceptions": int(last.sum()) if last.size == 250 else np.nan,
            "basel_zone_last250": (basel_traffic_light(int(last.sum()))
                                   if np.isclose(alpha, 0.99) and last.size == 250 else ""),
        })
    return pd.DataFrame(rows).set_index(["model", "alpha"])
