"""Portfolio analytics: hand-computed examples and exact algebraic identities."""

import math

import numpy as np
import pandas as pd
import pytest

from risk_engine.exceptions import ConfigError, InsufficientDataError
from risk_engine.portfolio import (
    annualised_geometric_return,
    annualised_volatility,
    asset_class_exposure,
    covariance_matrix,
    cumulative_returns,
    drifting_weights,
    exposure_table,
    max_drawdown,
    portfolio_expected_return,
    portfolio_returns,
    portfolio_variance,
    portfolio_volatility,
    return_summary,
    rolling_volatility,
    value_and_pnl,
)
from risk_engine.synthetic import synthetic_market_data


class TestPortfolioReturns:
    def test_daily_rebalanced_hand_example(self, two_asset_returns, two_asset_weights):
        rp = portfolio_returns(two_asset_returns, two_asset_weights)
        np.testing.assert_allclose(rp.to_numpy(), [0.04, -0.08])

    def test_buy_and_hold_hand_example(self, two_asset_returns, two_asset_weights):
        # Day 1 holdings: A 0.66, B 0.38 -> 1.04. Day 2: A 0.528, B 0.418 -> 0.946.
        rp = portfolio_returns(two_asset_returns, two_asset_weights, "buy_and_hold")
        np.testing.assert_allclose(rp.to_numpy(), [0.04, 0.946 / 1.04 - 1])

    def test_buy_and_hold_weights_drift(self, two_asset_returns, two_asset_weights):
        w = drifting_weights(two_asset_returns, two_asset_weights)
        assert math.isclose(w.iloc[0]["A"], 0.66 / 1.04)
        np.testing.assert_allclose(w.sum(axis=1), 1.0)

    def test_conventions_agree_when_assets_move_together(self):
        r = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [0.01, -0.02, 0.03]},
                         index=pd.bdate_range("2024-01-01", periods=3))
        w = {"A": 0.3, "B": 0.7}
        pd.testing.assert_series_equal(
            portfolio_returns(r, w), portfolio_returns(r, w, "buy_and_hold"))

    def test_column_order_does_not_matter(self, two_asset_returns, two_asset_weights):
        swapped = two_asset_returns[["B", "A"]]
        pd.testing.assert_series_equal(
            portfolio_returns(two_asset_returns, two_asset_weights),
            portfolio_returns(swapped, two_asset_weights))

    def test_ticker_mismatch_raises(self, two_asset_returns):
        with pytest.raises(ConfigError, match="mismatch"):
            portfolio_returns(two_asset_returns, {"A": 0.5, "C": 0.5})

    def test_unknown_rebalancing_raises(self, two_asset_returns, two_asset_weights):
        with pytest.raises(ConfigError):
            portfolio_returns(two_asset_returns, two_asset_weights, "monthly")


class TestValueAndPnL:
    def test_hand_example(self, two_asset_returns, two_asset_weights):
        rp = portfolio_returns(two_asset_returns, two_asset_weights)
        out = value_and_pnl(rp, 1_000_000)
        np.testing.assert_allclose(out["end_value"], [1_040_000, 956_800])
        np.testing.assert_allclose(out["pnl"], [40_000, -83_200])
        # P&L reconciles with the change in value.
        assert math.isclose(out["pnl"].sum(), 956_800 - 1_000_000)

    def test_cumulative_return(self, two_asset_returns, two_asset_weights):
        rp = portfolio_returns(two_asset_returns, two_asset_weights)
        assert math.isclose(cumulative_returns(rp).iloc[-1], 1.04 * 0.92 - 1)


class TestMoments:
    @pytest.fixture
    def synth(self):
        return synthetic_market_data(n_days=1000, seed=7)

    def test_annualised_volatility_formula(self):
        x = pd.Series([0.01, -0.01, 0.01, -0.01])
        by_hand = math.sqrt(sum((v - 0.0) ** 2 for v in x) / 3) * math.sqrt(252)
        assert math.isclose(annualised_volatility(x), by_hand)

    def test_variance_identity_is_exact(self, synth):
        """Sample variance of w'R_t equals w' S w exactly (bilinearity)."""
        w = pd.Series({"SPY": 0.4, "IEF": 0.25, "VGK": 0.15, "GLD": 0.1, "EEM": 0.1})
        rets = synth.simple_returns
        rp = portfolio_returns(rets, w)
        cov = covariance_matrix(rets)
        assert math.isclose(rp.var(ddof=1), portfolio_variance(cov, w), rel_tol=1e-10)
        assert math.isclose(rp.mean(), portfolio_expected_return(rets.mean(), w), rel_tol=1e-10)
        assert math.isclose(rp.std(ddof=1), portfolio_volatility(cov, w), rel_tol=1e-10)

    def test_covariance_is_symmetric_psd(self, synth):
        cov = covariance_matrix(synth.simple_returns).to_numpy()
        np.testing.assert_allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > -1e-15

    def test_diversification_portfolio_vol_below_weighted_vols(self, synth):
        """sigma_p <= sum w_i sigma_i (Cauchy-Schwarz: correlations <= 1)."""
        w = pd.Series({"SPY": 0.4, "IEF": 0.25, "VGK": 0.15, "GLD": 0.1, "EEM": 0.1})
        cov = covariance_matrix(synth.simple_returns)
        weighted = float(w @ np.sqrt(np.diag(cov)))
        assert portfolio_volatility(cov, w) <= weighted

    def test_geometric_below_arithmetic(self, synth):
        rp = synth.simple_returns["SPY"]
        assert annualised_geometric_return(rp) < rp.mean() * 252  # AM-GM inequality

    def test_insufficient_observations(self):
        with pytest.raises(InsufficientDataError):
            annualised_volatility(pd.Series([0.01]))


class TestRollingVolatility:
    def test_values_and_warm_up(self):
        x = pd.Series([0.01, 0.03, -0.02, 0.00, 0.02])
        vol = rolling_volatility(x, window=3, annualise=False)
        assert vol.iloc[:2].isna().all()
        assert math.isclose(vol.iloc[2], np.std([0.01, 0.03, -0.02], ddof=1))
        assert math.isclose(vol.iloc[4], np.std([-0.02, 0.00, 0.02], ddof=1))

    def test_window_longer_than_sample(self):
        with pytest.raises(InsufficientDataError):
            rolling_volatility(pd.Series([0.01, 0.02]), window=5)


class TestDrawdown:
    def test_hand_example_with_recovery(self):
        idx = pd.bdate_range("2024-01-01", periods=4)
        wealth = pd.Series([1.2, 0.9, 0.95, 1.3], index=idx)
        r = wealth / wealth.shift(1).fillna(1.0) - 1
        mdd = max_drawdown(r)
        assert math.isclose(mdd.depth, 0.25)
        assert mdd.peak_date == idx[0] and mdd.trough_date == idx[1]
        assert mdd.recovery_date == idx[3]

    def test_drawdown_from_inception_not_recovered(self):
        idx = pd.bdate_range("2024-01-01", periods=2)
        mdd = max_drawdown(pd.Series([-0.10, 0.05], index=idx))
        assert math.isclose(mdd.depth, 0.10)
        assert mdd.peak_date is None and mdd.recovery_date is None

    def test_no_drawdown(self):
        idx = pd.bdate_range("2024-01-01", periods=3)
        assert max_drawdown(pd.Series([0.01, 0.02, 0.0], index=idx)).depth == 0.0


class TestSummaryAndExposure:
    def test_normal_data_has_small_skew_and_kurtosis(self):
        rng = np.random.default_rng(0)
        s = return_summary(pd.Series(rng.normal(0, 0.01, 20_000), name="x"))
        assert abs(s.loc["x", "skewness"]) < 0.1
        assert abs(s.loc["x", "excess_kurtosis"]) < 0.2

    def test_fat_tailed_data_has_positive_excess_kurtosis(self):
        rng = np.random.default_rng(0)
        s = return_summary(pd.Series(rng.standard_t(4, 20_000) * 0.01, name="x"))
        assert s.loc["x", "excess_kurtosis"] > 1.0
        assert s.loc["x", "jarque_bera_pvalue"] < 0.01

    def test_exposure_table_reconciles(self):
        w = {"SPY": 0.4, "IEF": 0.25, "VGK": 0.15, "GLD": 0.1, "EEM": 0.1}
        classes = {"SPY": "Equity", "IEF": "Rates", "VGK": "Equity", "GLD": "Commodity", "EEM": "Equity"}
        t = exposure_table(w, 1_000_000, asset_classes=classes)
        assert math.isclose(t["exposure_usd"].sum(), 1_000_000)
        by_class = asset_class_exposure(t)
        assert math.isclose(by_class.loc["Equity", "weight"], 0.65)
