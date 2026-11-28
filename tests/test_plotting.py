"""Figure builders: every chart is labelled, sourced and colour-stable."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from risk_engine import plotting as pl
from risk_engine import portfolio as pf
from risk_engine.backtesting import rolling_exception_count, rolling_var_forecasts
from risk_engine.exceptions import ConfigError
from risk_engine.stress import HistoricalScenario, HypotheticalScenario, run_historical, run_hypothetical
from risk_engine.synthetic import synthetic_market_data

SRC = "Source: SYNTHETIC test data"


@pytest.fixture(scope="module")
def md():
    return synthetic_market_data(n_days=700, seed=1)


@pytest.fixture(scope="module")
def weights():
    return pd.Series({"SPY": 0.4, "IEF": 0.25, "VGK": 0.15, "GLD": 0.1, "EEM": 0.1})


@pytest.fixture(scope="module")
def rp(md, weights):
    return pf.portfolio_returns(md.simple_returns, weights)


def assert_labelled(fig: go.Figure, source: str = SRC):
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text
    assert fig.layout.title.subtitle.text == source
    assert fig.layout.xaxis.title.text and fig.layout.yaxis.title.text
    assert len(fig.data) >= 1


def test_all_builders_produce_labelled_figures(md, weights, rp):
    value = pf.value_and_pnl(rp, 1e6)["end_value"]
    figs = [
        pl.portfolio_value_chart(value, source=SRC),
        pl.drawdown_chart(pf.drawdown_series(rp), source=SRC),
        pl.indexed_prices_chart(md.prices, source=SRC),
        pl.allocation_chart(pf.exposure_table(weights, 1e6, {"SPY": "US equities"}), source=SRC),
        pl.return_distribution_chart(rp, 0.02, 0.025, 0.99, source=SRC),
        pl.rolling_volatility_chart(pf.rolling_volatility(rp, 60).dropna(), window=60, source=SRC),
        pl.correlation_heatmap(pf.correlation_matrix(md.simple_returns), source=SRC),
    ]
    for fig in figs:
        assert_labelled(fig)


def test_backtest_figures(rp):
    fc = rolling_var_forecasts(rp, 250, [0.95, 0.99])
    fig = pl.var_backtest_chart(fc, 0.99, source=SRC)
    assert_labelled(fig)
    # realised losses + (line + exceptions) per model
    assert len(fig.data) == 1 + 2 * 2
    n_hist = int(fc.exceptions()[("Historical", 0.99)].sum())
    assert any(t.name == f"Historical exceptions ({n_hist})" for t in fig.data)
    with pytest.raises(ConfigError):
        pl.var_backtest_chart(fc, 0.975, source=SRC)
    counts = rolling_exception_count(fc.exceptions().xs(0.99, level="alpha", axis=1), 250)
    assert_labelled(pl.exception_count_chart(counts, source=SRC))


def test_stress_figures(md, weights):
    hyp = run_hypothetical(HypotheticalScenario("Down", "", {"SPY": -0.2, "GLD": 0.1}), weights, 1e6)
    start, end = md.prices.index[10], md.prices.index[40]
    hist = run_historical(HistoricalScenario("Window", start, end, ""), md.prices, weights, 1e6)
    fig = pl.stress_summary_chart([hyp, hist], source=SRC)
    assert_labelled(fig)
    assert list(fig.data[0].y) == ["Window", "Down"]          # first scenario at the top
    contrib = pl.stress_contribution_chart(hyp, source=SRC)
    assert_labelled(contrib)
    t = pl.THEMES["light"]
    colors = dict(zip(contrib.data[0].y, contrib.data[0].marker.color))
    assert colors["SPY"] == t["loss"] and colors["GLD"] == t["gain"]
    paths = pl.historical_paths_chart([hyp, hist], source=SRC)    # hypothetical has no path: skipped
    assert_labelled(paths)
    assert len(paths.data) == 1 and paths.data[0].y[0] == pytest.approx(0.0)


def test_colour_follows_entity_not_position(md):
    full = pl.indexed_prices_chart(md.prices, source=SRC)
    subset = pl.indexed_prices_chart(md.prices[["GLD", "EEM"]], source=SRC)
    full_colors = {t.name: t.line.color for t in full.data}
    for trace in subset.data:
        assert trace.line.color == full_colors[trace.name]
    assert pl.entity_color("GLD") == pl.THEMES["light"]["series"][3]
    assert pl.entity_color("Gaussian (zero mean)", pl.MODEL_ORDER, "dark") == pl.THEMES["dark"]["series"][1]
    assert pl.entity_color("UNKNOWN") == pl.THEMES["light"]["muted"]


@pytest.mark.parametrize("missing", ["title", "source", "x_title", "y_title"])
def test_style_refuses_unlabelled_figures(missing):
    kwargs = dict(title="t", source="s", x_title="x", y_title="y")
    kwargs[missing] = "  "
    with pytest.raises(ConfigError):
        pl.style(go.Figure(), **kwargs)


def test_dark_mode_and_bad_mode(rp):
    fig = pl.drawdown_chart(pf.drawdown_series(rp), source=SRC, mode="dark")
    assert fig.layout.paper_bgcolor == pl.THEMES["dark"]["surface"]
    with pytest.raises(ConfigError):
        pl.drawdown_chart(pf.drawdown_series(rp), source=SRC, mode="sepia")


@pytest.mark.parametrize("x, signed, expected", [
    (950, False, "$950"), (12_345, False, "$12.3k"), (-1_250_000, False, "-$1.25m"),
    (2_917, True, "+$2.9k"), (0, True, "$0"), (float("nan"), False, "n/a"),
])
def test_format_usd(x, signed, expected):
    assert pl.format_usd(x, signed) == expected


def test_phase5_figures(md, weights):
    from risk_engine.attribution import capital_vs_risk, historical_es_attribution, volatility_attribution
    from risk_engine.macro import event_window_profile

    rets = md.simple_returns.iloc[-250:]
    shares = capital_vs_risk([volatility_attribution(pf.covariance_matrix(rets), weights),
                              historical_es_attribution(rets, weights, 0.975)])
    fig = pl.risk_contribution_chart(shares, source=SRC)
    assert_labelled(fig)
    assert [t.name for t in fig.data][0] == "Capital (weight)"
    assert fig.data[0].marker.color == pl.THEMES["light"]["muted"]      # capital is the grey reference
    assert sum(fig.data[0].x) == pytest.approx(100.0)

    est = pd.DataFrame({"estimate": [0.0201, 0.0199, 0.0200], "se": [4e-4, 1e-4, 2.5e-5]},
                       index=[1_000, 16_000, 256_000])
    conv = pl.mc_convergence_chart(est, 0.02, label="VaR 99%", source=SRC)
    assert_labelled(conv)
    assert conv.layout.xaxis.type == "log"

    events = md.simple_returns.index[20::21]
    prof = event_window_profile(md.simple_returns["SPY"], events, window=3)
    ev = pl.event_profile_chart(prof, series="SPY", source=SRC)
    assert_labelled(ev)
    assert list(ev.data[0].x) == [-3, -2, -1, 0, 1, 2, 3]
    assert ev.data[0].marker.color[3] == pl.THEMES["light"]["series"][0]   # day 0 emphasised
