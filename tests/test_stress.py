"""Stress testing: hand-checked scenario arithmetic, the duration-convexity
mapping against exact bond repricing, historical replay and configuration."""

import math

import numpy as np
import pandas as pd
import pytest

from risk_engine import portfolio as pf
from risk_engine.config import load_config
from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError
from risk_engine.stress import (
    BASIS_POINT,
    HistoricalScenario,
    HypotheticalScenario,
    RateSensitivity,
    apply_shocks,
    bond_duration_convexity,
    bond_return_from_yield_change,
    empirical_rate_duration,
    fixed_coupon_bond_price,
    historical_window,
    load_stress_config,
    run_historical,
    run_hypothetical,
    scenario_asset_returns,
    summary_table,
)

W = {"A": 0.6, "B": 0.4}
V = 1_000_000.0


# ---------------------------------------------------------------------------
# Duration-convexity mapping
# ---------------------------------------------------------------------------

class TestYieldMapping:
    def test_hand_example(self):
        # -7 * 0.01 + 0.5 * 60 * 0.01^2 = -0.07 + 0.003
        assert bond_return_from_yield_change(0.01, 7.0, 60.0) == pytest.approx(-0.067)

    def test_zero_shock_is_zero(self):
        assert bond_return_from_yield_change(0.0, 7.0, 60.0) == 0.0

    def test_convexity_makes_gains_exceed_losses(self):
        up = bond_return_from_yield_change(0.01, 7.0, 60.0)
        down = bond_return_from_yield_change(-0.01, 7.0, 60.0)
        assert up + down == pytest.approx(60.0 * 0.01**2)   # C * dy^2

    def test_rejects_bad_inputs(self):
        with pytest.raises(ConfigError):
            bond_return_from_yield_change(float("nan"), 7.0, 60.0)
        with pytest.raises(ConfigError):
            bond_return_from_yield_change(0.01, -1.0, 60.0)

    def test_rate_sensitivity_uses_basis_points(self):
        rs = RateSensitivity("IEF", 6.79, 56.0, "test", "2026-11-25")
        assert rs.price_return(100) == pytest.approx(-0.0679 + 0.5 * 56 * 1e-4)
        assert BASIS_POINT == 1e-4


class TestBondPricer:
    def test_par_bond_prices_at_par(self):
        assert fixed_coupon_bond_price(0.05, 0.05, 10, 2) == pytest.approx(1.0)

    def test_zero_coupon_closed_form(self):
        T, y, f = 8.0, 0.04, 2
        D, C = bond_duration_convexity(0.0, y, T, f)
        assert D == pytest.approx(T / (1 + y / f))
        assert C == pytest.approx(T * (T + 1 / f) / (1 + y / f) ** 2)

    def test_derivatives_match_finite_differences(self):
        c, y, T, h = 0.0428, 0.048, 8.27, 1e-5
        P = lambda yy: fixed_coupon_bond_price(c, yy, T)
        D, C = bond_duration_convexity(c, y, T)
        assert D == pytest.approx(-(P(y + h) - P(y - h)) / (2 * h) / P(y), rel=1e-6)
        assert C == pytest.approx((P(y + h) - 2 * P(y) + P(y - h)) / h**2 / P(y), rel=1e-4)

    def test_second_order_beats_first_order(self):
        c, y, T = 0.0428, 0.048, 8.27
        D, C = bond_duration_convexity(c, y, T)
        for dy in (0.01, 0.02, -0.02):
            exact = fixed_coupon_bond_price(c, y + dy, T) / fixed_coupon_bond_price(c, y, T) - 1
            err2 = abs(bond_return_from_yield_change(dy, D, C) - exact)
            err1 = abs(-D * dy - exact)
            assert err2 < err1
            assert err2 < 0.25 * abs(dy) ** 2 * 10   # third-order remainder is small

    def test_published_ief_figures_are_consistent_with_a_representative_bond(self):
        # A bullet bond with IEF's average maturity, coupon and yield (iShares,
        # as of 2026-11-25) has the published duration and a convexity close
        # to 100 x the displayed 0.56, confirming the units used in the config.
        D, C = bond_duration_convexity(0.0428, 0.0480, 8.27)
        assert D == pytest.approx(6.79, abs=0.01)
        assert 50 < C < 60

    def test_rejects_bad_bond_inputs(self):
        with pytest.raises(ConfigError):
            fixed_coupon_bond_price(0.05, 0.05, 0)
        with pytest.raises(ConfigError):
            fixed_coupon_bond_price(0.05, 0.05, 5, frequency=3)


def test_empirical_duration_recovers_simulated_slope():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=1000)
    dy = rng.normal(0, 0.0006, size=1000)
    yields_pct = pd.Series(3.0 + np.cumsum(dy) * 100, index=idx)
    r = pd.Series(-7.0 * np.r_[np.nan, np.diff(yields_pct.to_numpy()) / 100] + rng.normal(0, 0.0005, 1000), index=idx)
    est = empirical_rate_duration(r.dropna(), yields_pct)
    assert est["duration"] == pytest.approx(7.0, abs=0.2)
    assert est["n_obs"] == 999


# ---------------------------------------------------------------------------
# Hypothetical scenarios
# ---------------------------------------------------------------------------

class TestApplyShocks:
    def test_hand_example_reconciles(self):
        # A: 600k * -10% = -60k ; B: 400k * +5% = +20k ; total -40k = -4%
        ret, table = apply_shocks(W, V, {"A": -0.10, "B": 0.05})
        assert ret == pytest.approx(-0.04)
        assert table["pnl_usd"].tolist() == pytest.approx([-60_000, 20_000])
        assert table["pnl_usd"].sum() == pytest.approx(ret * V)
        assert table["contribution"].sum() == pytest.approx(ret)
        assert table["share_of_pnl"].tolist() == pytest.approx([1.5, -0.5])

    def test_zero_total_pnl_has_undefined_shares(self):
        _, table = apply_shocks(W, V, {"A": 0.0, "B": 0.0})
        assert table["share_of_pnl"].isna().all()

    @pytest.mark.parametrize("shocks", [{"A": -0.1}, {"A": -0.1, "B": 0.0, "C": 0.1}])
    def test_rejects_ticker_mismatch(self, shocks):
        with pytest.raises(ConfigError, match="mismatch"):
            apply_shocks(W, V, shocks)

    @pytest.mark.parametrize("bad", [-1.0, -1.5, float("nan"), float("inf")])
    def test_rejects_impossible_shocks(self, bad):
        with pytest.raises(ConfigError):
            apply_shocks(W, V, {"A": bad, "B": 0.0})

    def test_rejects_bad_value_and_weights(self):
        with pytest.raises(ConfigError):
            apply_shocks(W, -1, {"A": 0.0, "B": 0.0})
        with pytest.raises(ConfigError):
            apply_shocks({"A": 0.7, "B": 0.4}, V, {"A": 0.0, "B": 0.0})


class TestHypothetical:
    RATES = {"B": RateSensitivity("B", 7.0, 60.0, "test source", "2026-01-01")}

    def test_yield_shock_reaches_rate_sensitive_asset_only(self):
        sc = HypotheticalScenario("s", "", {"A": -0.10}, yield_shock_bp=100)
        res = run_hypothetical(sc, W, V, self.RATES)
        assert res.assets.loc["B", "shock"] == pytest.approx(-0.067)
        assert res.portfolio_return == pytest.approx(0.6 * -0.10 + 0.4 * -0.067)
        assert res.pnl_usd == pytest.approx(V * res.portfolio_return)
        assert res.loss_pct == pytest.approx(-res.portfolio_return)
        assert "+100 bp" in res.assets.loc["B", "shock_basis"]
        assert res.assets.loc["A", "shock_basis"] == "assumed return shock"

    def test_unmentioned_assets_are_unshocked(self):
        sc = HypotheticalScenario("s", "", {"A": -0.10})
        res = run_hypothetical(sc, W, V)
        assert res.assets.loc["B", "shock"] == 0.0
        assert res.assets.loc["B", "shock_basis"] == "not shocked"

    def test_explicit_shock_on_rate_sensitive_asset_is_ambiguous(self):
        sc = HypotheticalScenario("s", "", {"B": -0.05}, yield_shock_bp=100)
        with pytest.raises(ConfigError, match="rate-sensitive"):
            scenario_asset_returns(sc, ["A", "B"], self.RATES)

    def test_unknown_ticker_rejected(self):
        sc = HypotheticalScenario("s", "", {"ZZZ": -0.10})
        with pytest.raises(ConfigError, match="unknown"):
            run_hypothetical(sc, W, V)

    def test_instantaneous_shock_is_linear(self):
        # Scaling every shock scales the P&L: no hidden non-linearity except convexity.
        a = run_hypothetical(HypotheticalScenario("a", "", {"A": -0.1, "B": -0.05}), W, V)
        b = run_hypothetical(HypotheticalScenario("b", "", {"A": -0.2, "B": -0.10}), W, V)
        assert b.pnl_usd == pytest.approx(2 * a.pnl_usd)


# ---------------------------------------------------------------------------
# Historical scenarios
# ---------------------------------------------------------------------------

@pytest.fixture
def prices() -> pd.DataFrame:
    """Five trading days (no 2024-01-06/07: weekend).

    A: 100, 90, 80, 85, 95 ;  B: 50, 50, 55, 55, 50
    """
    idx = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])
    return pd.DataFrame({"A": [100.0, 90, 80, 85, 95], "B": [50.0, 50, 55, 55, 50]}, index=idx)


class TestHistorical:
    def test_hand_example(self, prices):
        sc = HistoricalScenario("h", pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-08"), "")
        res = run_historical(sc, prices, W, V)
        # A: 85/100 - 1 = -15% ; B: 55/50 - 1 = +10% ; R_p = 0.6*-0.15 + 0.4*0.10 = -0.05
        assert res.assets["shock"].tolist() == pytest.approx([-0.15, 0.10])
        assert res.portfolio_return == pytest.approx(-0.05)
        # V_t / V = 0.6 * A_t/100 + 0.4 * B_t/50: 1.00, 0.94, 0.92, 0.95
        assert (res.path / V).tolist() == pytest.approx([1.00, 0.94, 0.92, 0.95])
        assert res.worst_return == pytest.approx(-0.08)
        assert res.max_drawdown == pytest.approx(0.08)
        assert res.trading_days == 3
        assert res.base_date == pd.Timestamp("2024-01-03")

    def test_non_trading_dates_snap_to_previous_close(self, prices):
        # start on a Saturday -> base is Friday 5 Jan; end on Sunday -> Friday too, so invalid
        window = historical_window(prices, "2024-01-06", "2024-01-09")
        assert window.index[0] == pd.Timestamp("2024-01-05")
        with pytest.raises(InsufficientDataError, match="no trading days"):
            historical_window(prices, "2024-01-06", "2024-01-07")

    def test_max_drawdown_measured_from_running_peak(self, prices):
        # From 5 Jan: V/V0 = 1.00, ~1.030, 0.985 -> drawdown from the peak ~1.030
        sc = HistoricalScenario("h", pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-09"), "")
        res = run_historical(sc, prices, W, V)
        rel = 0.6 * np.array([80, 85, 95]) / 80 + 0.4 * np.array([55, 55, 50]) / 55
        assert (res.path / V).tolist() == pytest.approx(rel.tolist())
        assert res.max_drawdown == pytest.approx(1 - rel[2] / rel.max())
        assert res.worst_return == pytest.approx(0.0)   # never below the start value

    def test_static_positions_match_buy_and_hold_engine(self, prices):
        sc = HistoricalScenario("h", pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-09"), "")
        res = run_historical(sc, prices, W, V)
        bh = pf.portfolio_returns(prices.pct_change().iloc[1:], W, rebalancing="buy_and_hold")
        assert res.portfolio_return == pytest.approx(float((1 + bh).prod() - 1))

    def test_window_outside_data_rejected(self, prices):
        with pytest.raises(InsufficientDataError):
            historical_window(prices, "2023-12-01", "2024-01-05")
        with pytest.raises(InsufficientDataError):
            historical_window(prices, "2024-01-04", "2024-02-01")
        with pytest.raises(ConfigError):
            historical_window(prices, "2024-01-08", "2024-01-04")

    def test_dirty_prices_rejected(self, prices):
        dirty = prices.copy()
        dirty.iloc[2, 0] = np.nan
        with pytest.raises(DataError):
            historical_window(dirty, "2024-01-03", "2024-01-08")

    def test_summary_table(self, prices):
        h = run_historical(HistoricalScenario("h", pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-08"), ""),
                           prices, W, V)
        s = run_hypothetical(HypotheticalScenario("s", "", {"A": 0.1, "B": 0.1}), W, V)
        table = summary_table([h, s])
        assert table.loc["h", "pnl_usd"] == pytest.approx(-50_000)
        assert table.loc["h", "largest_loss_asset"] == "A"
        assert table.loc["s", "largest_loss_asset"] == ""      # no asset loses
        assert table.loc["s", "window"] == "instantaneous"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class TestStressConfig:
    def test_default_config_parses(self):
        cfg = load_config()
        sc = load_stress_config(cfg)
        assert {s.name for s in sc["historical"]} == {
            "COVID-19 crash (2020)", "2022 tightening cycle", "March 2023 banking turmoil"}
        assert len(sc["hypothetical"]) == 5
        ief = sc["rate_sensitivities"]["IEF"]
        assert ief.as_of and ief.source and ief.url.startswith("https://www.ishares.com/")
        assert ief.convexity == pytest.approx(100 * ief.published_convexity)
        for s in sc["historical"]:
            assert s.sources, f"{s.name} has no source for its dates"

    def test_default_hypotheticals_never_shock_ief_directly(self):
        for s in load_stress_config(load_config())["hypothetical"]:
            assert "IEF" not in s.asset_shocks

    def test_combined_equals_sum_of_single_factor_shocks(self):
        cfg = load_config()
        sc = load_stress_config(cfg)
        w, v, rates = cfg["portfolio"]["weights"], cfg["portfolio"]["initial_value_usd"], sc["rate_sensitivities"]
        by_name = {s.name: run_hypothetical(s, w, v, rates).pnl_usd for s in sc["hypothetical"]}
        parts = by_name["Equity sell-off"] + by_name["Rates +100 bp"] + by_name["Gold sell-off"]
        assert by_name["Combined: equity, rates and gold"] == pytest.approx(parts)

    def test_missing_section_and_bad_specs(self):
        cfg = load_config()
        with pytest.raises(ConfigError):
            load_stress_config({**cfg, "stress": {}})
        bad = {**cfg, "stress": {"hypothetical": [{"name": "x", "shocks": {"ZZZ": -0.1}}]}}
        with pytest.raises(ConfigError):
            load_stress_config(bad)
        bad = {**cfg, "stress": {"historical": [{"name": "x", "start": "2022-01-02", "end": "2021-01-01"}]}}
        with pytest.raises(ConfigError):
            load_stress_config(bad)
        bad = {**cfg, "stress": {"rate_sensitivity": {"IEF": {"effective_duration": 6.8}}}}
        with pytest.raises(ConfigError, match="missing"):
            load_stress_config(bad)
        dup = {"name": "x", "shocks": {}}
        with pytest.raises(ConfigError, match="unique"):
            load_stress_config({**cfg, "stress": {"hypothetical": [dup, dup]}})

    def test_math_sanity_of_published_mapping(self):
        ief = load_stress_config(load_config())["rate_sensitivities"]["IEF"]
        assert ief.price_return(100) == pytest.approx(-ief.effective_duration / 100 + ief.convexity / 2e4)
        assert math.isclose(ief.price_return(0), 0.0)
