"""Everything the dashboard displays, computed without any Streamlit code.

Keeping the computation here (and the widgets in ``views.py``) means every
number on screen comes from the same engine functions as the notebooks, and
can be tested without a browser.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from risk_engine import portfolio as pf
from risk_engine.backtesting import VaRForecasts, backtest_summary, rolling_exception_count, rolling_var_forecasts
from risk_engine.config import (
    VALID_REBALANCING,
    validate_confidence_level,
    validate_portfolio_value,
    validate_weights,
    validate_window,
)
from risk_engine.data import MarketData
from risk_engine.exceptions import InsufficientDataError, RiskEngineError
from risk_engine.risk_summary import var_es_table
from risk_engine.stress import (
    HypotheticalScenario,
    StressResult,
    run_historical,
    run_hypothetical,
)
from risk_engine.var import QuantileInterval, historical_var_interval, min_observations

ROLLING_VOL_WINDOW = 63   # about three months of trading days


@dataclass(frozen=True)
class DashboardInputs:
    """Validated user inputs. Hashable, so it can key Streamlit's cache."""

    weights: tuple[tuple[str, float], ...]
    portfolio_value: float
    confidence_levels: tuple[float, ...]
    estimation_window: int
    backtest_window: int
    rebalancing: str

    @property
    def weight_series(self) -> pd.Series:
        return pd.Series(dict(self.weights), name="weight")


def validate_inputs(
    weights_pct: Mapping[str, float],
    portfolio_value: Any,
    confidence_levels: Sequence[Any],
    estimation_window: Any,
    backtest_window: Any,
    rebalancing: str,
) -> tuple[DashboardInputs | None, list[str]]:
    """Validate every sidebar input; return the inputs or a list of readable errors.

    Weights arrive in percent and must sum to 100%: they are never
    re-normalised behind the user's back.
    """
    errors: list[str] = []
    weights = None
    try:
        weights = validate_weights({k: float(v) / 100.0 for k, v in weights_pct.items()})
    except (RiskEngineError, ValueError, TypeError) as exc:
        total = sum(float(v) for v in weights_pct.values())
        errors.append(f"Weights: {exc} (current total {total:.2f}%).")
    value = None
    try:
        value = validate_portfolio_value(portfolio_value)
    except RiskEngineError as exc:
        errors.append(f"Portfolio value: {exc}.")
    levels: list[float] = []
    if not confidence_levels:
        errors.append("Choose at least one confidence level.")
    for a in confidence_levels:
        try:
            levels.append(validate_confidence_level(a))
        except RiskEngineError as exc:
            errors.append(f"Confidence level: {exc}.")
    windows = {}
    for key, raw, label in (("est", estimation_window, "Estimation window"),
                            ("bt", backtest_window, "Backtest window")):
        try:
            windows[key] = validate_window(raw, minimum=2, name=label.lower())
        except RiskEngineError as exc:
            errors.append(f"{label}: {exc}.")
            continue
        if levels and windows[key] < min_observations(max(levels)):
            errors.append(f"{label} of {windows[key]} days is too short for {max(levels):.1%}: "
                          f"need at least {min_observations(max(levels))} days.")
    if rebalancing not in VALID_REBALANCING:
        errors.append(f"Rebalancing must be one of {VALID_REBALANCING}.")
    if errors:
        return None, errors
    return DashboardInputs(
        weights=tuple((k, float(v)) for k, v in weights.items()),
        portfolio_value=value,
        confidence_levels=tuple(sorted(set(levels))),
        estimation_window=windows["est"],
        backtest_window=windows["bt"],
        rebalancing=rebalancing,
    ), []


def source_label(market: MarketData) -> str:
    """The source line printed under every chart."""
    first, last = market.prices.index[0].date(), market.prices.index[-1].date()
    if market.is_synthetic:
        return f"SYNTHETIC DATA, not market observations: {market.source}; {first} to {last}"
    return f"Source: Yahoo Finance adjusted closes via yfinance, {first} to {last}; computed by this engine"


@dataclass
class Analysis:
    """All results for one set of inputs and one dataset."""

    inputs: DashboardInputs
    market: MarketData
    source: str
    portfolio_returns: pd.Series
    growth: pd.Series                         # value of portfolio_value invested at the first date
    risk_table: pd.DataFrame                  # estimation window
    full_sample_risk_table: pd.DataFrame
    var_intervals: dict[float, QuantileInterval]
    summary: pd.DataFrame
    drawdown: pd.Series
    max_drawdown: pf.MaxDrawdown
    exposures: pd.DataFrame
    asset_class_exposure: pd.DataFrame
    correlation_full: pd.DataFrame
    correlation_window: pd.DataFrame
    rolling_vol: pd.Series
    asset_vol_window: pd.Series
    forecasts: VaRForecasts
    backtest: pd.DataFrame
    exception_counts: pd.DataFrame | None     # 99% only (Basel reference)
    stress: list[StressResult]
    stress_notes: list[str] = field(default_factory=list)

    @property
    def window_returns(self) -> pd.Series:
        return self.portfolio_returns.iloc[-self.inputs.estimation_window:]


def run_analysis(
    market: MarketData,
    inputs: DashboardInputs,
    *,
    asset_names: Mapping[str, str],
    asset_classes: Mapping[str, str],
    stress_config: Mapping[str, Any],
    significance: float = 0.05,
) -> Analysis:
    """Compute every dashboard figure from one dataset and one set of inputs."""
    w = inputs.weight_series
    rets = market.simple_returns
    rp = pf.portfolio_returns(rets, w, inputs.rebalancing)
    needed = max(inputs.estimation_window, inputs.backtest_window + 1)
    if len(rp) < needed:
        raise InsufficientDataError(f"{len(rp)} daily returns available; the chosen windows need {needed}")
    W = inputs.estimation_window
    levels = list(inputs.confidence_levels)

    forecasts = rolling_var_forecasts(rp, inputs.backtest_window, levels)
    exc = forecasts.exceptions()
    has_99 = any(abs(a - 0.99) < 1e-12 for a in levels)
    counts = (rolling_exception_count(exc.xs(0.99, level="alpha", axis=1), 250) if has_99 else None)

    exposures = pf.exposure_table(w, inputs.portfolio_value, asset_names, asset_classes)
    results: list[StressResult] = []
    notes: list[str] = []
    rates = stress_config["rate_sensitivities"]
    for sc in stress_config["hypothetical"]:
        results.append(run_hypothetical(sc, w, inputs.portfolio_value, rates))
    if market.is_synthetic:
        notes.append("Historical scenarios are disabled on synthetic data: replaying simulated prices "
                     "under real event names would be misleading.")
    else:
        for sc in stress_config["historical"]:
            try:
                results.append(run_historical(sc, market.prices, w, inputs.portfolio_value))
            except InsufficientDataError as exc_:
                notes.append(f"{sc.name}: skipped ({exc_}).")

    return Analysis(
        inputs=inputs, market=market, source=source_label(market),
        portfolio_returns=rp,
        growth=pf.value_and_pnl(rp, inputs.portfolio_value)["end_value"],
        risk_table=var_es_table(rp, levels, inputs.portfolio_value, window=W),
        full_sample_risk_table=var_es_table(rp, levels, inputs.portfolio_value),
        var_intervals={a: historical_var_interval(rp.iloc[-W:], a) for a in levels},
        summary=pf.return_summary(rp),
        drawdown=pf.drawdown_series(rp),
        max_drawdown=pf.max_drawdown(rp),
        exposures=exposures,
        asset_class_exposure=pf.asset_class_exposure(exposures),
        correlation_full=pf.correlation_matrix(rets),
        correlation_window=pf.correlation_matrix(rets.iloc[-W:]),
        rolling_vol=pf.rolling_volatility(rp, ROLLING_VOL_WINDOW).dropna(),
        asset_vol_window=pf.annualised_volatility(rets.iloc[-W:]),
        forecasts=forecasts,
        backtest=backtest_summary(forecasts, significance),
        exception_counts=counts,
        stress=results,
        stress_notes=notes,
    )


def custom_scenario(shocks_pct: Mapping[str, float], yield_shock_bp: float) -> HypotheticalScenario:
    """A user-built scenario from percentage shocks (rate-sensitive assets via the yield shift)."""
    return HypotheticalScenario(
        name="Custom scenario",
        description="Built in the dashboard from user-chosen shocks.",
        asset_shocks={k: float(v) / 100.0 for k, v in shocks_pct.items()},
        yield_shock_bp=float(yield_shock_bp),
    )
