"""Dashboard: input validation, the computation layer, and headless page runs.

The pages are run with Streamlit's AppTest on SYNTHETIC data so the suite
never depends on downloaded files; one extra test runs on the real cache
when it exists locally.
"""

import os

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.analysis import run_analysis, validate_inputs
from risk_engine.config import PROJECT_ROOT, load_config
from risk_engine.data import cache_path
from risk_engine.stress import load_stress_config
from risk_engine.synthetic import synthetic_market_data

GOOD_WEIGHTS = {"SPY": 40, "IEF": 25, "VGK": 15, "GLD": 10, "EEM": 10}
APP = str(PROJECT_ROOT / "app.py")
TIMEOUT = 120


def good(**overrides):
    args = dict(weights_pct=GOOD_WEIGHTS, portfolio_value=1e6, confidence_levels=[0.95, 0.99],
                estimation_window=250, backtest_window=250, rebalancing="daily_rebalanced")
    args.update(overrides)
    return validate_inputs(**args)


class TestValidateInputs:
    def test_valid(self):
        inputs, errors = good()
        assert errors == []
        assert inputs.weight_series.sum() == pytest.approx(1.0)
        assert inputs.confidence_levels == (0.95, 0.99)

    def test_weights_not_renormalised(self):
        inputs, errors = good(weights_pct={**GOOD_WEIGHTS, "SPY": 45})
        assert inputs is None
        assert any("105.00%" in e for e in errors)

    @pytest.mark.parametrize("overrides, fragment", [
        ({"portfolio_value": 0}, "Portfolio value"),
        ({"confidence_levels": []}, "at least one confidence level"),
        ({"confidence_levels": [99]}, "Confidence level"),
        ({"estimation_window": 50}, "too short for 99.0%"),
        ({"backtest_window": 1}, "Backtest window"),
        ({"rebalancing": "monthly"}, "Rebalancing"),
        ({"weights_pct": {**GOOD_WEIGHTS, "SPY": -5, "IEF": 70}}, "Weights"),
    ])
    def test_invalid(self, overrides, fragment):
        inputs, errors = good(**overrides)
        assert inputs is None
        assert any(fragment in e for e in errors), errors


@pytest.fixture(scope="module")
def synthetic_analysis():
    cfg = load_config()
    inputs, _ = good()
    return run_analysis(synthetic_market_data(n_days=900, seed=3), inputs,
                        asset_names=cfg["portfolio"]["asset_names"], asset_classes=cfg["portfolio"]["asset_classes"],
                        stress_config=load_stress_config(cfg))


class TestRunAnalysis:
    def test_phase5_results_present(self, synthetic_analysis):
        a = synthetic_analysis
        assert a.t_nu > 2 and a.mc_table is not None
        assert ("Student-t (zero mean)", 0.99) in a.backtest.index
        for att in a.attributions.values():
            assert abs(att.reconciliation_error) < 1e-12
        assert a.cpi_comparison is None and a.cpi_notes

    def test_buy_and_hold_skips_student_t_backtest(self):
        cfg = load_config()
        inputs, _ = good(rebalancing="buy_and_hold")
        a = run_analysis(synthetic_market_data(n_days=600, seed=3), inputs,
                         asset_names=cfg["portfolio"]["asset_names"], asset_classes=cfg["portfolio"]["asset_classes"],
                         stress_config=load_stress_config(cfg), mc_settings={"n_simulations": 20_000})
        assert "Student-t (zero mean)" not in a.backtest.index.get_level_values("model")
        assert a.backtest_notes

    def test_synthetic_is_labelled_and_skips_historical_scenarios(self, synthetic_analysis):
        a = synthetic_analysis
        assert a.source.startswith("SYNTHETIC")
        assert all(r.kind == "hypothetical" for r in a.stress)
        assert any("disabled on synthetic data" in n for n in a.stress_notes)

    def test_numbers_match_engine_functions(self, synthetic_analysis):
        from risk_engine.var import historical_var
        a = synthetic_analysis
        assert a.risk_table.loc[("Historical", 0.99), "var_pct"] == pytest.approx(
            historical_var(a.portfolio_returns.iloc[-250:], 0.99))
        assert len(a.forecasts.var) == len(a.portfolio_returns) - 250
        assert a.exception_counts is not None   # 99% selected

    def test_windows_longer_than_data_rejected(self):
        from risk_engine.exceptions import InsufficientDataError
        cfg = load_config()
        inputs, _ = good(estimation_window=2000)
        with pytest.raises(InsufficientDataError):
            run_analysis(synthetic_market_data(n_days=500, seed=3), inputs,
                         asset_names=cfg["portfolio"]["asset_names"],
                         asset_classes=cfg["portfolio"]["asset_classes"], stress_config=load_stress_config(cfg))


VIEW_EXTRAS = {
    "stress_testing": ", asset_names=cfg['portfolio']['asset_names'], "
                      "rate_sensitivities=load_stress_config(cfg)['rate_sensitivities']",
    "risk_attribution": ", asset_names=cfg['portfolio']['asset_names']",
}


def _view_script(view: str, real: bool = False) -> str:
    market = "load_market_data(cfg)" if real else "synthetic_market_data(n_days=900, seed=3)"
    return f"""
from dashboard import views
from dashboard.analysis import run_analysis, validate_inputs
from risk_engine.config import PROJECT_ROOT, load_config
from risk_engine.data import load_market_data
from risk_engine.stress import load_stress_config
from risk_engine.synthetic import synthetic_market_data
cfg = load_config()
inputs, _ = validate_inputs({GOOD_WEIGHTS!r}, 1e6, [0.95, 0.975, 0.99], 250, 250, "daily_rebalanced")
a = run_analysis({market}, inputs, asset_names=cfg["portfolio"]["asset_names"],
                 asset_classes=cfg["portfolio"]["asset_classes"], stress_config=load_stress_config(cfg),
                 mc_settings={{"n_simulations": 20_000}},
                 macro_settings={{**cfg["macro"], "cpi_release_dates_path": PROJECT_ROOT / cfg["macro"]["cpi_release_dates"]}})
views.{view}(a, "light"{VIEW_EXTRAS.get(view, "")})
"""


PAGES = ["overview", "risk_analytics", "backtesting", "stress_testing", "risk_attribution", "cpi_releases"]


@pytest.mark.parametrize("view", PAGES)
def test_every_page_renders_with_a_synthetic_banner(view):
    at = AppTest.from_string(_view_script(view), default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    assert any("SYNTHETIC DATA" in w.value for w in at.warning)


def test_cpi_page_is_disabled_on_synthetic_data():
    at = AppTest.from_string(_view_script("cpi_releases"), default_timeout=TIMEOUT).run()
    assert any("disabled on synthetic data" in i.value for i in at.info)
    assert len(at.dataframe) == 0


def test_attribution_page_reconciles():
    at = AppTest.from_string(_view_script("risk_attribution"), default_timeout=TIMEOUT).run()
    for measure in ["Volatility", "Historical ES", "Gaussian ES", "Student-t ES", "Gaussian VaR"]:
        at.selectbox(key="att_measure").set_value(measure).run()
        assert not at.exception, at.exception
        assert any("Reconciliation" in c.value for c in at.caption)


def test_custom_stress_scenario_reacts_to_inputs():
    at = AppTest.from_string(_view_script("stress_testing"), default_timeout=TIMEOUT).run()
    at.number_input(key="custom_SPY").set_value(-10.0)
    at.number_input(key="custom_bp").set_value(100.0)
    at.run()
    assert not at.exception
    pnl = next(m for m in at.metric if m.label == "Scenario P&L")
    # SPY 40% x -10% = -40,000 ; IEF 25% x (-6.79% + 0.28%) = -16,275  ->  -56,275
    assert pnl.value == "-$56.3k"


def test_app_entry_point_on_synthetic_data(monkeypatch):
    monkeypatch.setenv("RISK_ENGINE_DEFAULT_SOURCE", "synthetic")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    assert any("SYNTHETIC DATA" in w.value for w in at.warning)
    assert at.title[0].value == "Executive overview"
    # Invalid weights stop the app with a readable message rather than a traceback
    at.number_input(key="w_SPY").set_value(50.0).run()
    assert not at.exception
    assert any("Weights" in e.value for e in at.error)


def _real_cache_exists() -> bool:
    cfg = load_config()
    return cache_path(PROJECT_ROOT / cfg["data"]["cache_dir"], list(cfg["portfolio"]["weights"].index),
                      cfg["data"]["start_date"], cfg["data"]["end_date"]).is_file()


@pytest.mark.skipif(not _real_cache_exists(), reason="no local Yahoo Finance cache (data are never committed)")
def test_app_entry_point_on_cached_real_data(monkeypatch):
    monkeypatch.delenv("RISK_ENGINE_DEFAULT_SOURCE", raising=False)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    assert not any("SYNTHETIC" in w.value for w in at.warning)
    assert any("Yahoo Finance" in c.value for c in at.caption)


@pytest.mark.skipif(not _real_cache_exists(), reason="no local Yahoo Finance cache (data are never committed)")
@pytest.mark.parametrize("view", ["cpi_releases", "risk_attribution", "risk_analytics"])
def test_phase5_pages_on_cached_real_data(view):
    at = AppTest.from_string(_view_script(view, real=True), default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    assert not any("SYNTHETIC" in w.value for w in at.warning)
    if view == "cpi_releases":
        assert len(at.dataframe) == 1 and not at.info


def test_public_demo_mode_never_offers_real_data(monkeypatch):
    monkeypatch.setenv("RISK_ENGINE_SYNTHETIC_ONLY", "true")
    monkeypatch.delenv("RISK_ENGINE_DEFAULT_SOURCE", raising=False)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    assert not any(r.label == "Data" for r in at.radio)                 # no real-data choice
    assert not any(b.label == "Download latest prices" for b in at.button)
    assert any("synthetic data only" in i.value for i in at.sidebar.info)
    assert any("SYNTHETIC DATA" in w.value for w in at.warning)
    assert not any("Yahoo Finance adjusted closes" in c.value for c in at.caption)
