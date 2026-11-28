"""Stress testing (Module E).

A stress test asks "what would this portfolio lose if ...?" for a specific,
named scenario. Unlike VaR it attaches no probability to the outcome.

Sign convention
---------------
Scenario returns are SIMPLE returns; P&L is in USD and NEGATIVE for a loss
(the natural sign of a P&L report). Portfolio-level *losses* elsewhere in the
engine are positive; here ``loss_pct = -portfolio_return`` is provided too.

Hypothetical scenarios (decided in Phase 4)
-------------------------------------------
An instantaneous shock r_i to every asset, applied to today's positions:

    P&L_i = V * w_i * r_i,      R_p = sum_i w_i r_i,     P&L = V * R_p.

Because the shock is instantaneous the result does not depend on the
rebalancing rule. Each shock is an explicit, documented assumption.

Rate shocks are NOT converted into bond losses directly. For a rate-sensitive
asset with effective duration D and convexity C, a parallel yield change
dy (in decimals, 100 bp = 0.01) maps to a price return by the second-order
Taylor expansion of the price-yield function P(y):

    dP / P  ~=  -D * dy  +  1/2 * C * dy^2,
    D = -(1/P) dP/dy,      C = (1/P) d^2P/dy^2.

D and C are the issuer's published portfolio characteristics (source and
as-of date recorded in the configuration). The approximation ignores
non-parallel curve moves, spread changes and the passage of time.

Historical scenarios (decided in Phase 4)
-----------------------------------------
Observed adjusted-close prices over a fixed window [start, end] are replayed
on today's weights with STATIC positions (share quantities fixed at the start
of the window, no rebalancing):

    R_i = P_i(end) / P_i(base) - 1,   base = last trading day on or before start,
    V_t = V * sum_i w_i P_i(t) / P_i(base),
    R_p = sum_i w_i R_i                       (exact for static positions).

The worst point and the maximum drawdown inside the window are taken from
the daily value path V_t.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from risk_engine.config import validate_portfolio_value, validate_weights
from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError

BASIS_POINT = 1e-4


# ---------------------------------------------------------------------------
# Rate sensitivity: duration-convexity mapping and a bond pricer to check it
# ---------------------------------------------------------------------------

def bond_return_from_yield_change(dy: float, duration: float, convexity: float) -> float:
    """Second-order price return for a parallel yield change ``dy`` (decimal).

    -D dy + 1/2 C dy^2. Example: D = 7, C = 60, dy = +0.01 gives
    -0.07 + 0.003 = -6.7%.
    """
    for name, x in (("dy", dy), ("duration", duration), ("convexity", convexity)):
        if not math.isfinite(x):
            raise ConfigError(f"{name} must be finite, got {x}")
    if duration < 0:
        raise ConfigError(f"duration must be >= 0 for a long bond position, got {duration}")
    return float(-duration * dy + 0.5 * convexity * dy * dy)


def _bond_cash_flows(coupon_rate: float, maturity_years: float, frequency: int) -> tuple[np.ndarray, np.ndarray]:
    """Cash-flow times (years) and amounts per unit face value.

    Coupons fall at maturity and every 1/frequency years before it, so a
    non-integer number of periods means a short first period (the price is
    a dirty price).
    """
    if not (maturity_years > 0 and math.isfinite(maturity_years)):
        raise ConfigError(f"maturity must be positive, got {maturity_years}")
    if frequency not in (1, 2, 4, 12):
        raise ConfigError(f"coupon frequency must be 1, 2, 4 or 12, got {frequency}")
    if not (coupon_rate >= 0 and math.isfinite(coupon_rate)):
        raise ConfigError(f"coupon rate must be >= 0, got {coupon_rate}")
    n = math.ceil(maturity_years * frequency - 1e-9)
    times = maturity_years - np.arange(n)[::-1] / frequency
    flows = np.full(n, coupon_rate / frequency)
    flows[-1] += 1.0
    return times, flows


def fixed_coupon_bond_price(coupon_rate: float, ytm: float, maturity_years: float, frequency: int = 2) -> float:
    """Price per unit face value: sum_k CF_k (1 + y/f)^(-f t_k)."""
    times, flows = _bond_cash_flows(coupon_rate, maturity_years, frequency)
    if ytm <= -frequency:
        raise ConfigError(f"yield must exceed -{frequency}, got {ytm}")
    return float(np.sum(flows * (1.0 + ytm / frequency) ** (-frequency * times)))


def bond_duration_convexity(
    coupon_rate: float, ytm: float, maturity_years: float, frequency: int = 2
) -> tuple[float, float]:
    """Modified duration and convexity of a fixed-coupon bond, from exact derivatives.

    With d_k = (1 + y/f)^(-f t_k):
        dP/dy    = -sum CF_k t_k d_k / (1 + y/f)
        d2P/dy2  =  sum CF_k t_k (t_k + 1/f) d_k / (1 + y/f)^2
    """
    times, flows = _bond_cash_flows(coupon_rate, maturity_years, frequency)
    g = 1.0 + ytm / frequency
    disc = g ** (-frequency * times)
    price = np.sum(flows * disc)
    d1 = -np.sum(flows * times * disc) / g
    d2 = np.sum(flows * times * (times + 1.0 / frequency) * disc) / g**2
    return float(-d1 / price), float(d2 / price)


@dataclass(frozen=True)
class RateSensitivity:
    """Published rate sensitivity of one asset (e.g. a bond ETF)."""

    ticker: str
    effective_duration: float      # years
    convexity: float               # years^2, i.e. (1/P) d2P/dy2 with dy in decimals
    source: str
    as_of: str
    url: str = ""
    published_convexity: float | None = None   # the figure exactly as displayed by the source
    note: str = ""

    def price_return(self, yield_change_bp: float) -> float:
        """Return of the asset for a parallel yield change given in basis points."""
        return bond_return_from_yield_change(yield_change_bp * BASIS_POINT, self.effective_duration, self.convexity)


def empirical_rate_duration(bond_returns: pd.Series, yields_pct: pd.Series) -> dict[str, float]:
    """OLS slope of daily bond returns on daily yield changes: R_t = a - D_emp * dy_t + e_t.

    ``yields_pct`` are yield LEVELS in percent (4.25 means 4.25%); changes are
    converted to decimals. This is a historical cross-check of a published
    duration, not a replacement for it: a single yield proxies the whole curve.
    """
    dy = (yields_pct.astype(float).diff() / 100.0).rename("dy")
    frame = pd.concat([bond_returns.rename("r"), dy], axis=1, join="inner").dropna()
    if len(frame) < 30:
        raise InsufficientDataError(f"need >= 30 overlapping observations, got {len(frame)}")
    x, y = frame["dy"].to_numpy(), frame["r"].to_numpy()
    xc = x - x.mean()
    slope = float(np.sum(xc * (y - y.mean())) / np.sum(xc * xc))
    resid = y - (y.mean() + slope * xc)
    n = len(frame)
    se = float(math.sqrt(np.sum(resid**2) / (n - 2) / np.sum(xc * xc)))
    r2 = float(1.0 - np.sum(resid**2) / np.sum((y - y.mean()) ** 2))
    return {"duration": -slope, "std_error": se, "r_squared": r2, "n_obs": n,
            "start": frame.index[0], "end": frame.index[-1]}


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HypotheticalScenario:
    """Instantaneous shock: explicit asset returns plus an optional parallel yield shift.

    ``asset_shocks`` are simple returns (-0.20 = -20%). ``yield_shock_bp`` is
    applied, through the duration-convexity mapping, to every asset with a
    :class:`RateSensitivity`. Assets not mentioned are unshocked (0%).
    """

    name: str
    description: str
    asset_shocks: Mapping[str, float] = field(default_factory=dict)
    yield_shock_bp: float = 0.0


@dataclass(frozen=True)
class HistoricalScenario:
    """A fixed historical window replayed on today's weights."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    description: str
    sources: tuple[str, ...] = ()


@dataclass
class StressResult:
    """Portfolio- and asset-level impact of one scenario."""

    name: str
    kind: str                       # "hypothetical" | "historical"
    portfolio_value: float
    portfolio_return: float
    assets: pd.DataFrame            # weight, position_usd, shock, contribution, pnl_usd, share_of_pnl, shock_basis
    description: str = ""
    base_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None
    trading_days: int | None = None
    path: pd.Series | None = None   # portfolio value V_t (historical only)
    worst_return: float | None = None
    max_drawdown: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def pnl_usd(self) -> float:
        return self.portfolio_value * self.portfolio_return

    @property
    def loss_pct(self) -> float:
        """Loss as a positive fraction (negative means the scenario is a gain)."""
        return -self.portfolio_return


# ---------------------------------------------------------------------------
# Core arithmetic
# ---------------------------------------------------------------------------

def _validate_shock(ticker: str, r: Any) -> float:
    if isinstance(r, bool) or not isinstance(r, (int, float, np.integer, np.floating)) or not math.isfinite(r):
        raise ConfigError(f"shock for {ticker} must be a finite number, got {r!r}")
    if r <= -1.0:
        raise ConfigError(f"shock for {ticker} is {r:.0%}: a long ETF position cannot lose 100% or more")
    return float(r)


def apply_shocks(
    weights: Mapping[str, float] | pd.Series,
    portfolio_value: float,
    asset_returns: Mapping[str, float] | pd.Series,
) -> tuple[float, pd.DataFrame]:
    """Portfolio return and asset-level P&L for given asset returns (static positions).

    Every weighted asset must have a return; extra tickers are rejected.
    ``contribution`` = w_i r_i (fraction of portfolio value), which sums to the
    portfolio return. ``share_of_pnl`` = P&L_i / total P&L sums to 1 but is only
    easy to read when the total is a clear loss (NaN if the total is 0).
    """
    w = validate_weights(weights)
    v = validate_portfolio_value(portfolio_value)
    r = pd.Series(asset_returns, dtype=float)
    extra, missing = set(r.index) - set(w.index), set(w.index) - set(r.index)
    if extra or missing:
        raise ConfigError(f"shock/weight mismatch: unknown {sorted(extra)}, missing {sorted(missing)}")
    r = pd.Series({t: _validate_shock(t, r[t]) for t in w.index})
    pnl = v * w * r
    total = float(pnl.sum())
    table = pd.DataFrame({
        "weight": w,
        "position_usd": v * w,
        "shock": r,
        "contribution": w * r,
        "pnl_usd": pnl,
        "share_of_pnl": pnl / total if total != 0 else np.nan,
    })
    return float((w * r).sum()), table


def scenario_asset_returns(
    scenario: HypotheticalScenario,
    tickers: Sequence[str],
    rate_sensitivities: Mapping[str, RateSensitivity] | None = None,
) -> pd.DataFrame:
    """Resolve a hypothetical scenario into one return per ticker, with its basis.

    A rate-sensitive asset gets its return from the yield shock; giving it an
    explicit return shock as well is ambiguous and rejected.
    """
    rates = dict(rate_sensitivities or {})
    unknown = set(scenario.asset_shocks) - set(tickers)
    if unknown:
        raise ConfigError(f"scenario '{scenario.name}' shocks unknown tickers {sorted(unknown)}")
    if not math.isfinite(scenario.yield_shock_bp):
        raise ConfigError(f"scenario '{scenario.name}': yield shock must be finite")
    rows = []
    for t in tickers:
        if t in rates:
            if t in scenario.asset_shocks:
                raise ConfigError(
                    f"scenario '{scenario.name}': {t} is rate-sensitive, so its move must come from "
                    "yield_shock_bp through duration and convexity, not an explicit return"
                )
            s = rates[t]
            r = s.price_return(scenario.yield_shock_bp)
            basis = (f"{scenario.yield_shock_bp:+.0f} bp parallel yield shift; D={s.effective_duration:.2f}, "
                     f"C={s.convexity:.1f} ({s.source}, as of {s.as_of})")
        elif t in scenario.asset_shocks:
            r = _validate_shock(t, scenario.asset_shocks[t])
            basis = "assumed return shock"
        else:
            r, basis = 0.0, "not shocked"
        rows.append({"ticker": t, "shock": r, "shock_basis": basis})
    return pd.DataFrame(rows).set_index("ticker")


def run_hypothetical(
    scenario: HypotheticalScenario,
    weights: Mapping[str, float] | pd.Series,
    portfolio_value: float,
    rate_sensitivities: Mapping[str, RateSensitivity] | None = None,
) -> StressResult:
    """Apply an instantaneous hypothetical scenario to today's positions."""
    w = validate_weights(weights)
    resolved = scenario_asset_returns(scenario, list(w.index), rate_sensitivities)
    port_ret, table = apply_shocks(w, portfolio_value, resolved["shock"])
    table["shock_basis"] = resolved["shock_basis"]
    return StressResult(
        name=scenario.name, kind="hypothetical",
        portfolio_value=validate_portfolio_value(portfolio_value),
        portfolio_return=port_ret, assets=table, description=scenario.description,
        notes=["Instantaneous shock to current positions; shocks are assumptions, not forecasts."],
    )


def historical_window(prices: pd.DataFrame, start: Any, end: Any) -> pd.DataFrame:
    """Prices from the base date (last trading day on or before ``start``) to the last day on or before ``end``."""
    if prices.empty or prices.isna().to_numpy().any():
        raise DataError("prices must be non-empty and clean (no missing values)")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end <= start:
        raise ConfigError(f"scenario end {end.date()} must be after start {start.date()}")
    idx = prices.index
    if start < idx[0]:
        raise InsufficientDataError(
            f"scenario starts {start.date()} but price data begin {idx[0].date()}"
        )
    if end > idx[-1]:
        raise InsufficientDataError(f"scenario ends {end.date()} but price data end {idx[-1].date()}")
    base = idx[idx <= start][-1]
    last = idx[idx <= end][-1]
    if last <= base:
        raise InsufficientDataError(f"no trading days between {start.date()} and {end.date()}")
    return prices.loc[base:last]


def run_historical(
    scenario: HistoricalScenario,
    prices: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
    portfolio_value: float,
) -> StressResult:
    """Replay observed prices over the scenario window on today's weights (static positions)."""
    w = validate_weights(weights)
    v = validate_portfolio_value(portfolio_value)
    missing = set(w.index) - set(prices.columns)
    if missing:
        raise ConfigError(f"no prices for {sorted(missing)}")
    window = historical_window(prices[list(w.index)], scenario.start, scenario.end)
    relative = window / window.iloc[0]                     # P_i(t) / P_i(base)
    cumulative = relative.iloc[-1] - 1.0
    port_ret, table = apply_shocks(w, v, cumulative)
    table["shock_basis"] = "observed cumulative return"
    path = (v * relative.mul(w, axis=1).sum(axis=1)).rename("portfolio_value")
    peak = path.cummax()
    return StressResult(
        name=scenario.name, kind="historical", portfolio_value=v,
        portfolio_return=port_ret, assets=table, description=scenario.description,
        base_date=window.index[0], end_date=window.index[-1],
        trading_days=len(window) - 1, path=path,
        worst_return=float(path.min() / v - 1.0),
        max_drawdown=float((1.0 - path / peak).max()),
        notes=[
            "Static positions from the close on the base date; no rebalancing inside the window.",
            "Adjusted closes, so dividends are included; USD-listed ETFs, so FX moves are embedded.",
        ],
    )


def summary_table(results: Sequence[StressResult]) -> pd.DataFrame:
    """One row per scenario: portfolio return, USD P&L and the largest asset-level loss."""
    rows = []
    for res in results:
        worst = res.assets["pnl_usd"].idxmin()
        rows.append({
            "scenario": res.name, "kind": res.kind,
            "window": (f"{res.base_date.date()} to {res.end_date.date()}" if res.base_date is not None
                       else "instantaneous"),
            "trading_days": res.trading_days,
            "portfolio_return": res.portfolio_return, "pnl_usd": res.pnl_usd,
            "worst_point_return": res.worst_return, "max_drawdown_in_window": res.max_drawdown,
            "largest_loss_asset": worst if res.assets.loc[worst, "pnl_usd"] < 0 else "",
            "largest_loss_usd": min(float(res.assets["pnl_usd"].min()), 0.0),
        })
    return pd.DataFrame(rows).set_index("scenario")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _to_timestamp(value: Any, what: str) -> pd.Timestamp:
    if isinstance(value, (dt.date, str)):
        return pd.Timestamp(value)
    raise ConfigError(f"{what} must be a date, got {value!r}")


def load_stress_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Parse and validate the ``[stress]`` section of the configuration.

    Returns ``{"rate_sensitivities": {ticker: RateSensitivity},
    "hypothetical": [HypotheticalScenario], "historical": [HistoricalScenario]}``.
    """
    stress = cfg.get("stress")
    if not stress:
        raise ConfigError("missing [stress] section in the configuration")
    tickers = set(cfg["portfolio"]["weights"].index)

    rates: dict[str, RateSensitivity] = {}
    for ticker, spec in stress.get("rate_sensitivity", {}).items():
        try:
            rs = RateSensitivity(
                ticker=ticker,
                effective_duration=float(spec["effective_duration"]),
                convexity=float(spec["convexity"]),
                source=str(spec["source"]), as_of=str(spec["as_of"]), url=str(spec.get("url", "")),
                published_convexity=(float(spec["published_convexity"])
                                     if "published_convexity" in spec else None),
                note=str(spec.get("note", "")),
            )
        except KeyError as exc:
            raise ConfigError(f"[stress.rate_sensitivity.{ticker}] is missing {exc}") from None
        if not (rs.effective_duration >= 0 and math.isfinite(rs.convexity)):
            raise ConfigError(f"invalid duration/convexity for {ticker}")
        rates[ticker] = rs

    hypothetical = []
    for spec in stress.get("hypothetical", []):
        sc = HypotheticalScenario(
            name=str(spec["name"]), description=str(spec.get("description", "")),
            asset_shocks={k: float(v) for k, v in spec.get("shocks", {}).items()},
            yield_shock_bp=float(spec.get("yield_shock_bp", 0.0)),
        )
        scenario_asset_returns(sc, sorted(tickers | set(rates)), rates)   # validates eagerly
        hypothetical.append(sc)

    historical = []
    for spec in stress.get("historical", []):
        sc = HistoricalScenario(
            name=str(spec["name"]),
            start=_to_timestamp(spec["start"], "start"), end=_to_timestamp(spec["end"], "end"),
            description=str(spec.get("description", "")), sources=tuple(spec.get("sources", ())),
        )
        if sc.end <= sc.start:
            raise ConfigError(f"historical scenario '{sc.name}' ends before it starts")
        historical.append(sc)

    names = [s.name for s in hypothetical + historical]
    if len(names) != len(set(names)):
        raise ConfigError("scenario names must be unique")
    return {"rate_sensitivities": rates, "hypothetical": hypothetical, "historical": historical}
