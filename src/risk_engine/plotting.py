"""Plotly figure builders shared by notebooks and the dashboard.

Rules every figure follows
--------------------------
* A title, axis titles with units, and a source line (the title's subtitle).
  The source must be given explicitly; synthetic data say so there.
* One y-axis per chart (no dual axes).
* Colour follows the entity: an asset or model keeps its colour on every
  chart, whatever subset is shown. The categorical palette was checked with
  a colour-vision-deficiency validator (worst adjacent CVD Delta E 9.1 light,
  8.4 dark). Three light-mode hues are below 3:1 contrast with the surface,
  so charts always carry a legend or direct labels, and the dashboard shows a
  table beside each chart.
* P&L uses a diverging pair: losses red, gains blue.
* Thin marks (2 px lines), hairline solid grid, values in text colours.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from risk_engine.backtesting import VaRForecasts, basel_traffic_light
from risk_engine.exceptions import ConfigError
from risk_engine.stress import StressResult

THEMES: dict[str, dict] = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7", "mid": "#f0efec",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
        "gain": "#2a78d6", "loss": "#e34948",
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835", "mid": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
        "gain": "#3987e5", "loss": "#e66767",
    },
}
STATUS = {"green": "#0ca30c", "yellow": "#fab219", "red": "#d03b3b"}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

#: Fixed slot per entity, so a filter never repaints the survivors.
ASSET_ORDER = ("SPY", "IEF", "VGK", "GLD", "EEM")
MODEL_ORDER = ("Historical", "Gaussian (zero mean)", "Student-t (zero mean)", "Gaussian (with mean)",
               "Monte Carlo (Gaussian)", "Monte Carlo (Student-t)")


def _theme(mode: str) -> dict:
    if mode not in THEMES:
        raise ConfigError(f"mode must be 'light' or 'dark', got {mode!r}")
    return THEMES[mode]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def entity_color(name: str, order: Sequence[str] = ASSET_ORDER, mode: str = "light") -> str:
    """Colour for an asset or model by its fixed slot; unknown names fall back to muted grey."""
    t = _theme(mode)
    return t["series"][list(order).index(name)] if name in order else t["muted"]


def format_level(alpha: float) -> str:
    """Confidence level as a short percentage: 0.99 -> '99%', 0.975 -> '97.5%'."""
    return f"{100 * alpha:.10g}%"


def format_usd(x: float, signed: bool = False) -> str:
    """Compact USD: $950, $12.3k, -$1.25m."""
    if not np.isfinite(x):
        return "n/a"
    sign = "-" if x < 0 else ("+" if signed and x > 0 else "")
    a = abs(x)
    if a >= 1e6:
        body = f"{a / 1e6:.2f}m"
    elif a >= 1e3:
        body = f"{a / 1e3:.1f}k"
    else:
        body = f"{a:,.0f}"
    return f"{sign}${body}"


def style(
    fig: go.Figure, *, title: str, source: str, x_title: str, y_title: str,
    mode: str = "light", hovermode: str = "x unified", height: int = 420, showlegend: bool | None = None,
) -> go.Figure:
    """Apply the shared chrome. Title, source and both axis titles are mandatory."""
    for label, text in (("title", title), ("source", source), ("x_title", x_title), ("y_title", y_title)):
        if not str(text).strip():
            raise ConfigError(f"every figure needs a non-empty {label}")
    t = _theme(mode)
    axis = dict(showgrid=True, gridcolor=t["grid"], gridwidth=1, zeroline=False, linecolor=t["axis"], automargin=True,
                tickfont=dict(color=t["ink2"]), title_font=dict(color=t["ink2"]))
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16, color=t["ink"]),
                   subtitle=dict(text=source, font=dict(size=11, color=t["muted"]))),
        font=dict(family=FONT, color=t["ink"], size=12),
        paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
        hovermode=hovermode, height=height, margin=dict(l=70, r=30, t=80, b=110),
        # Legend pinned to the bottom of the figure (container coordinates), below the
        # x-axis title: it never collides with the title, the axis or the data.
        legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.01, xanchor="left", x=0,
                    font=dict(color=t["ink2"])),
        hoverlabel=dict(font_family=FONT),
    )
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    if showlegend is False:
        fig.update_layout(margin=dict(b=60))
    fig.update_xaxes(title_text=x_title, **axis)
    fig.update_yaxes(title_text=y_title, **axis)
    return fig


# ---------------------------------------------------------------------------
# Portfolio analytics
# ---------------------------------------------------------------------------

def portfolio_value_chart(value: pd.Series, *, source: str, mode: str = "light",
                          title: str = "Portfolio value") -> go.Figure:
    t = _theme(mode)
    fig = go.Figure(go.Scatter(x=value.index, y=value, name="Portfolio value", mode="lines",
                               line=dict(color=t["series"][0], width=2),
                               hovertemplate="%{x|%d %b %Y}<br>$%{y:,.0f}<extra></extra>"))
    fig.add_annotation(x=value.index[-1], y=value.iloc[-1], text=format_usd(float(value.iloc[-1])),
                       showarrow=False, xanchor="left", xshift=6, font=dict(color=t["ink2"]))
    return style(fig, title=title, source=source, x_title="Date",
                 y_title="Value (USD)", mode=mode, showlegend=False)


def drawdown_chart(drawdown: pd.Series, *, source: str, mode: str = "light") -> go.Figure:
    """``drawdown`` as returned by :func:`risk_engine.portfolio.drawdown_series` (positive fractions)."""
    t = _theme(mode)
    y = -100 * drawdown
    fig = go.Figure(go.Scatter(x=y.index, y=y, mode="lines", fill="tozeroy", name="Drawdown",
                               line=dict(color=t["series"][0], width=2), fillcolor=_rgba(t["series"][0], 0.10),
                               hovertemplate="%{x|%d %b %Y}<br>%{y:.1f}%<extra></extra>"))
    trough = drawdown.idxmax()
    fig.add_annotation(x=trough, y=-100 * drawdown.max(), text=f"Max drawdown {drawdown.max():.1%}",
                       showarrow=True, arrowcolor=t["muted"], ax=40, ay=20, font=dict(color=t["ink2"]))
    return style(fig, title="Drawdown from previous peak", source=source, x_title="Date",
                 y_title="Drawdown (%)", mode=mode, showlegend=False)


def indexed_prices_chart(prices: pd.DataFrame, *, source: str, mode: str = "light",
                         names: Mapping[str, str] | None = None) -> go.Figure:
    """Each asset's adjusted close rebased to 100 on the first date."""
    rebased = 100 * prices / prices.iloc[0]
    fig = go.Figure()
    for tkr in rebased.columns:
        label = f"{tkr} · {names[tkr]}" if names and tkr in names else tkr
        fig.add_scatter(x=rebased.index, y=rebased[tkr], name=label, mode="lines",
                        line=dict(color=entity_color(tkr, mode=mode), width=2),
                        hovertemplate=f"{tkr}: %{{y:.1f}}<extra></extra>")
    return style(fig, title=f"Growth of 100 invested on {rebased.index[0]:%d %b %Y}", source=source,
                 x_title="Date", y_title="Index (start = 100)", mode=mode)


def allocation_chart(exposures: pd.DataFrame, *, source: str, mode: str = "light") -> go.Figure:
    """Capital allocation: one bar per asset (single colour: the category is on the axis)."""
    t = _theme(mode)
    e = exposures.sort_values("weight")
    names = e["asset"] if "asset" in e.columns else pd.Series(e.index, index=e.index)
    fig = go.Figure(go.Bar(
        x=100 * e["weight"], y=list(e.index), orientation="h", marker=dict(color=t["series"][0], cornerradius=4),
        customdata=list(names),
        text=[f"{w:.1%} · {format_usd(u)}" for w, u in zip(e["weight"], e["exposure_usd"])],
        textposition="outside", textfont=dict(color=t["ink2"]), cliponaxis=False,
        hovertemplate="%{y} · %{customdata}<br>%{x:.1f}% of capital<extra></extra>",
    ))
    fig.update_layout(bargap=0.45)
    fig.update_xaxes(range=[0, 100 * e["weight"].max() * 1.45])
    return style(fig, title="Capital allocation", source=source, x_title="Weight (% of portfolio value)",
                 y_title="Asset", mode=mode, hovermode="closest", height=320, showlegend=False)


def return_distribution_chart(returns: pd.Series, var: float, es: float, alpha: float, *,
                              source: str, mode: str = "light", bins: int = 60) -> go.Figure:
    """Histogram of daily losses with the VaR and ES levels marked (loss-positive)."""
    t = _theme(mode)
    losses = -100 * returns
    fig = go.Figure(go.Histogram(x=losses, nbinsx=bins, marker=dict(color=t["series"][0], line=dict(color=t["surface"], width=1)),
                                 opacity=0.85, name="Days",
                                 hovertemplate="Loss %{x}%<br>%{y} days<extra></extra>"))
    for value, label, dash in ((var, f"VaR {format_level(alpha)}: {var:.2%}", "solid"), (es, f"ES {format_level(alpha)}: {es:.2%}", "dot")):
        fig.add_vline(x=100 * value, line=dict(color=t["ink"], width=1.5, dash=dash))
        fig.add_annotation(x=100 * value, y=1, yref="paper", text=label, showarrow=False, xanchor="left",
                           xshift=4, yanchor="top", yshift=-4 if dash == "solid" else -22,
                           font=dict(color=t["ink2"]), bgcolor=t["surface"])
    return style(fig, title=f"Distribution of daily losses ({len(returns)} days)", source=source,
                 x_title="Daily loss (% of portfolio value; gains are negative)", y_title="Number of days",
                 mode=mode, hovermode="closest", showlegend=False)


def rolling_volatility_chart(vol: pd.Series | pd.DataFrame, *, window: int, source: str,
                             mode: str = "light") -> go.Figure:
    """Annualised rolling volatility (fractions in, percent out)."""
    t = _theme(mode)
    frame = vol.to_frame("Portfolio") if isinstance(vol, pd.Series) else vol
    fig = go.Figure()
    for col in frame.columns:
        color = t["series"][0] if col == "Portfolio" else entity_color(col, mode=mode)
        fig.add_scatter(x=frame.index, y=100 * frame[col], name=col, mode="lines",
                        line=dict(color=color, width=2), hovertemplate=f"{col}: %{{y:.1f}}%<extra></extra>")
    return style(fig, title=f"Rolling {window}-day volatility, annualised", source=source, x_title="Date",
                 y_title="Volatility (% per year)", mode=mode, showlegend=len(frame.columns) > 1)


def correlation_heatmap(corr: pd.DataFrame, *, source: str, mode: str = "light") -> go.Figure:
    """Diverging blue (negative) - grey (0) - red (positive) correlation matrix on [-1, 1]."""
    t = _theme(mode)
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=list(corr.columns), y=list(corr.index), zmin=-1, zmax=1,
        colorscale=[[0.0, t["gain"]], [0.5, t["mid"]], [1.0, t["loss"]]],
        text=np.round(corr.to_numpy(), 2), texttemplate="%{text:.2f}", textfont=dict(color=t["ink"]),
        colorbar=dict(title="Correlation", tickfont=dict(color=t["ink2"])), xgap=2, ygap=2,
        hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig = style(fig, title="Correlation of daily returns", source=source, x_title="Asset", y_title="Asset",
                mode=mode, hovermode="closest", height=440, showlegend=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def var_backtest_chart(forecasts: VaRForecasts, alpha: float, *, source: str, mode: str = "light",
                       models: Sequence[str] | None = None) -> go.Figure:
    """Realised daily losses against one-day-ahead VaR forecasts, exceptions marked."""
    t = _theme(mode)
    alphas = forecasts.var.columns.get_level_values("alpha")
    if not np.isclose(alphas, alpha).any():
        raise ConfigError(f"no forecasts at alpha={alpha}")
    a = alphas[np.isclose(alphas, alpha)][0]
    models = list(models or dict.fromkeys(forecasts.var.columns.get_level_values("model")))
    exc = forecasts.exceptions()
    loss = 100 * forecasts.realised_loss
    fig = go.Figure(go.Scatter(x=loss.index, y=loss, mode="markers", name="Realised loss",
                               marker=dict(size=4, color=t["muted"], opacity=0.6),
                               hovertemplate="Loss %{y:.2f}%<extra></extra>"))
    symbols = ["x", "circle-open", "diamond-open", "square-open", "triangle-up-open", "star-open"]
    for i, m in enumerate(models):
        c = entity_color(m, MODEL_ORDER, mode)
        v = 100 * forecasts.var[(m, a)]
        hit = exc[(m, a)] == 1
        fig.add_scatter(x=v.index, y=v, mode="lines", name=f"{m} VaR", line=dict(color=c, width=2),
                        hovertemplate=f"{m} VaR %{{y:.2f}}%<extra></extra>")
        # A distinct marker shape per model keeps overlapping exceptions readable (and not colour-only).
        fig.add_scatter(x=loss.index[hit], y=loss[hit], mode="markers", name=f"{m} exceptions ({int(hit.sum())})",
                        marker=dict(symbol=symbols[i % len(symbols)], size=9 + 2 * i, color=c, line=dict(width=1.5, color=c)),
                        hovertemplate=f"{m} exception: loss %{{y:.2f}}%<extra></extra>")
    lo, hi = np.nanpercentile(loss, 0.5), max(float(loss.max()), 1.0)
    fig.update_yaxes(range=[min(lo, -1) * 1.1, hi * 1.05])
    return style(fig, title=f"One-day {format_level(a)} VaR forecasts vs realised losses ({forecasts.window}-day window)",
                 source=source, x_title="Date", y_title="Loss (% of portfolio value; gains negative)",
                 mode=mode, hovermode="closest", height=460)


def exception_count_chart(counts: pd.DataFrame, *, source: str, mode: str = "light",
                          window: int = 250) -> go.Figure:
    """Trailing count of 99% VaR exceptions with the Basel (1996) zones as a reference scale."""
    t = _theme(mode)
    counts = counts.dropna(how="all")
    top = max(float(np.nanmax(counts.to_numpy())), 12) + 1
    bounds = {z: [x for x in range(int(top) + 1) if basel_traffic_light(x, window) == z] for z in STATUS}
    fig = go.Figure()
    for zone, xs in bounds.items():
        if not xs:
            continue
        lo, hi = min(xs) - 0.5, max(xs) + 0.5
        fig.add_hrect(y0=max(lo, 0), y1=hi, fillcolor=STATUS[zone], opacity=0.10, line_width=0)
        label = f"{zone.title()} zone ({min(xs)}–{max(xs)})" if zone != "red" else f"Red zone ({min(xs)}+)"
        fig.add_annotation(x=0, xref="paper", y=min(hi, top), yanchor="top", xanchor="left", text=label, showarrow=False,
                           font=dict(color=t["ink2"], size=11), xshift=4)
    for m in counts.columns:
        fig.add_scatter(x=counts.index, y=counts[m], name=m, mode="lines",
                        line=dict(color=entity_color(m, MODEL_ORDER, mode), width=2, shape="hv"),
                        hovertemplate=f"{m}: %{{y:.0f}}<extra></extra>")
    fig.update_yaxes(range=[0, top])
    return style(fig, title=f"Exceptions of 99% VaR in the trailing {window} days", source=source,
                 x_title="Date", y_title=f"Exceptions in last {window} days", mode=mode)


# ---------------------------------------------------------------------------
# Stress testing
# ---------------------------------------------------------------------------

def _signed_colors(values: Sequence[float], mode: str) -> list[str]:
    t = _theme(mode)
    return [t["loss"] if v < 0 else t["gain"] for v in values]


def stress_summary_chart(results: Sequence[StressResult], *, source: str, mode: str = "light") -> go.Figure:
    """Portfolio P&L per scenario: losses red, gains blue, labelled in USD and %."""
    t = _theme(mode)
    names = [r.name for r in results][::-1]
    pnl = [r.pnl_usd for r in results][::-1]
    pct = [r.portfolio_return for r in results][::-1]
    fig = go.Figure(go.Bar(
        x=pnl, y=names, orientation="h", marker=dict(color=_signed_colors(pnl, mode), cornerradius=4),
        text=[f"{format_usd(p, True)} ({r:+.1%})" for p, r in zip(pnl, pct)], textposition="outside",
        textfont=dict(color=t["ink2"]), cliponaxis=False,
        hovertemplate="%{y}<br>P&L $%{x:,.0f}<extra></extra>",
    ))
    span = max(abs(min(pnl + [0])), abs(max(pnl + [0])))
    fig.update_xaxes(range=[min(pnl + [0]) - 0.45 * span, max(pnl + [0]) + 0.45 * span], zeroline=True,
                     zerolinecolor=t["axis"], zerolinewidth=1)
    fig.update_layout(bargap=0.4)
    return style(fig, title="Portfolio P&L by scenario", source=source, x_title="P&L (USD; losses negative)",
                 y_title="Scenario", mode=mode, hovermode="closest", height=110 + 46 * len(results),
                 showlegend=False)


def stress_contribution_chart(result: StressResult, *, source: str, mode: str = "light",
                              names: Mapping[str, str] | None = None) -> go.Figure:
    """Asset-level P&L of one scenario, with each asset's shock in the label."""
    t = _theme(mode)
    a = result.assets.iloc[::-1]
    labels = [f"{tk} · {names[tk]}" if names and tk in names else tk for tk in a.index]
    fig = go.Figure(go.Bar(
        x=a["pnl_usd"], y=labels, orientation="h",
        marker=dict(color=_signed_colors(a["pnl_usd"], mode), cornerradius=4),
        text=[format_usd(p, True) for p in a["pnl_usd"]], customdata=a["shock"],
        textposition="outside", textfont=dict(color=t["ink2"]), cliponaxis=False,
        hovertemplate="%{y}<br>Return %{customdata:+.2%}<br>P&L $%{x:,.0f}<extra></extra>",
    ))
    span = max(float(a["pnl_usd"].abs().max()), 1.0)
    lo, hi = min(float(a["pnl_usd"].min()), 0.0), max(float(a["pnl_usd"].max()), 0.0)
    fig.update_xaxes(range=[lo - 0.3 * span, hi + 0.3 * span], zeroline=True, zerolinecolor=t["axis"])
    fig.update_layout(bargap=0.4)
    return style(fig, title=f"{result.name}: P&L by asset (total {format_usd(result.pnl_usd, True)}, "
                            f"{result.portfolio_return:+.1%})",
                 source=source, x_title="P&L (USD; losses negative)", y_title="Asset", mode=mode,
                 hovermode="closest", height=340, showlegend=False)


def historical_paths_chart(results: Sequence[StressResult], *, source: str, mode: str = "light") -> go.Figure:
    """Portfolio value through each historical window, aligned on trading days since the base date."""
    t = _theme(mode)
    fig = go.Figure()
    for i, r in enumerate(x for x in results if x.path is not None):
        y = 100 * (r.path / r.portfolio_value - 1)
        dates = [d.strftime("%d %b %Y") for d in r.path.index]
        fig.add_scatter(x=np.arange(len(y)), y=y, name=f"{r.name} ({r.base_date:%d %b %Y} start)", mode="lines",
                        line=dict(color=t["series"][i % len(t["series"])], width=2), customdata=dates,
                        hovertemplate="%{customdata}: %{y:+.1f}%<extra></extra>")
    fig.add_hline(y=0, line=dict(color=t["axis"], width=1))
    return style(fig, title="Historical scenarios replayed on today's portfolio (static positions)",
                 source=source, x_title="Trading days since the scenario start",
                 y_title="Change in portfolio value (%)", mode=mode, hovermode="closest")


# ---------------------------------------------------------------------------
# Phase 5: attribution, Monte Carlo, CPI release days
# ---------------------------------------------------------------------------

def risk_contribution_chart(shares: pd.DataFrame, *, source: str, mode: str = "light",
                            title: str = "Share of capital vs share of risk") -> go.Figure:
    """Grouped bars per asset: capital weight (grey reference) and each measure's % contribution.

    ``shares`` is :func:`risk_engine.attribution.capital_vs_risk` output (fractions).
    """
    t = _theme(mode)
    fig = go.Figure()
    assets = list(shares.index)[::-1]
    for i, col in enumerate(shares.columns):
        color = t["muted"] if col == "capital" else t["series"][(i - 1) % len(t["series"])]
        fig.add_bar(x=100 * shares.loc[assets, col], y=assets, orientation="h",
                    name="Capital (weight)" if col == "capital" else f"{col} contribution",
                    marker=dict(color=color, cornerradius=3),
                    hovertemplate=f"%{{y}} · {col}: %{{x:.1f}}%<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(zeroline=True, zerolinecolor=t["axis"])
    return style(fig, title=title, source=source, x_title="Share of total (%)", y_title="Asset",
                 mode=mode, hovermode="closest", height=120 + 70 * len(assets))


def mc_convergence_chart(estimates: pd.DataFrame, closed_form: float, *, label: str, source: str,
                         mode: str = "light") -> go.Figure:
    """Monte Carlo estimate against the number of simulations, with a +/- 2 standard-error band.

    ``estimates`` is indexed by n_sims with columns ``estimate`` and ``se`` (fractions).
    """
    t = _theme(mode)
    n = estimates.index.to_numpy()
    est, se = 100 * estimates["estimate"], 100 * estimates["se"]
    fig = go.Figure()
    fig.add_scatter(x=np.r_[n, n[::-1]], y=np.r_[est + 2 * se, (est - 2 * se)[::-1]], fill="toself",
                    fillcolor=_rgba(t["series"][0], 0.12), line=dict(width=0), name="± 2 standard errors",
                    hoverinfo="skip")
    fig.add_scatter(x=n, y=est, mode="lines+markers", name="Monte Carlo estimate",
                    line=dict(color=t["series"][0], width=2), marker=dict(size=8, line=dict(color=t["surface"], width=2)),
                    hovertemplate="%{x:,} simulations: %{y:.4f}%<extra></extra>")
    fig.add_hline(y=100 * closed_form, line=dict(color=t["ink"], width=1.5, dash="dot"))
    fig.add_annotation(x=1, xref="paper", y=100 * closed_form, text=f"Closed form {closed_form:.4%}",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=t["ink2"]))
    fig.update_xaxes(type="log")
    return style(fig, title=f"Monte Carlo convergence: {label}", source=source,
                 x_title="Number of simulations (log scale)", y_title="Estimate (% of portfolio value)",
                 mode=mode, hovermode="closest")


def event_profile_chart(profile: pd.DataFrame, *, series: str, source: str, mode: str = "light") -> go.Figure:
    """Mean absolute return by trading day relative to CPI releases; day 0 emphasised."""
    t = _theme(mode)
    colors = [t["series"][0] if k == 0 else _rgba(t["series"][0], 0.35) for k in profile.index]
    fig = go.Figure(go.Bar(
        x=profile.index, y=100 * profile["mean_abs_return"], marker=dict(color=colors, cornerradius=3),
        customdata=profile["n_events"], name="Mean absolute return",
        hovertemplate="Day %{x:+d}: %{y:.3f}% (%{customdata} releases)<extra></extra>",
    ))
    base = 100 * float(profile["baseline"].iloc[0])
    fig.add_hline(y=base, line=dict(color=t["ink"], width=1.5, dash="dot"))
    fig.add_annotation(x=1, xref="paper", y=base, text=f"All-day average {base:.3f}%", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(color=t["ink2"]), bgcolor=t["surface"])
    fig.update_xaxes(tickmode="linear", dtick=1)
    fig.update_layout(bargap=0.35)
    return style(fig, title=f"{series}: mean absolute daily return around CPI releases", source=source,
                 x_title="Trading days relative to the release (0 = release day)",
                 y_title="Mean absolute return (%)", mode=mode, hovermode="closest", showlegend=False)
