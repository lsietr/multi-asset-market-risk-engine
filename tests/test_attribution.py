"""Euler risk attribution: hand examples, reconciliation and finite differences."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk_engine.attribution import (
    capital_vs_risk,
    elliptical_attribution,
    elliptical_multiplier,
    historical_es_attribution,
    volatility_attribution,
)
from risk_engine.exceptions import ConfigError
from risk_engine.expected_shortfall import historical_es, student_t_es
from risk_engine.var import gaussian_var, student_t_var, t_scale_from_sigma

ASSETS = ["A", "B", "C"]
COV = pd.DataFrame(np.array([[4.0, 1.2, 0.0], [1.2, 1.0, -0.3], [0.0, -0.3, 2.25]]) * 1e-4,
                   index=ASSETS, columns=ASSETS)
W = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})


def sigma_p(w: np.ndarray) -> float:
    return math.sqrt(float(w @ COV.to_numpy() @ w))


class TestVolatility:
    def test_two_asset_hand_example(self):
        # sigma = (0.2, 0.1), rho = 0, w = (0.6, 0.4): sigma_p^2 = 0.0144 + 0.0016 = 0.016
        cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=["X", "Y"], columns=["X", "Y"])
        att = volatility_attribution(cov, {"X": 0.6, "Y": 0.4})
        assert att.total == pytest.approx(math.sqrt(0.016))
        assert att.table["ccr"].tolist() == pytest.approx([0.0144 / math.sqrt(0.016), 0.0016 / math.sqrt(0.016)])
        assert att.table["pct_contribution"].tolist() == pytest.approx([0.9, 0.1])

    def test_reconciles_and_matches_finite_differences(self):
        att = volatility_attribution(COV, W)
        assert att.reconciliation_error == pytest.approx(0.0, abs=1e-15)
        assert att.table["pct_contribution"].sum() == pytest.approx(1.0)
        w, h = W.to_numpy(), 1e-7
        for i in range(3):
            e = np.eye(3)[i] * h
            fd = (sigma_p(w + e) - sigma_p(w - e)) / (2 * h)
            assert att.table["mcr"].iloc[i] == pytest.approx(fd, rel=1e-6)

    def test_hedge_has_negative_contribution(self):
        cov = pd.DataFrame([[0.04, -0.018], [-0.018, 0.01]], index=["S", "B"], columns=["S", "B"])
        att = volatility_attribution(cov, {"S": 0.6, "B": 0.4})
        assert att.table.loc["B", "ccr"] < 0 < att.table.loc["S", "ccr"]


class TestElliptical:
    @pytest.mark.parametrize("measure", ["VaR", "ES"])
    @pytest.mark.parametrize("nu", [None, 5.0])
    def test_total_matches_closed_form(self, measure, nu):
        att = elliptical_attribution(COV, W, 0.99, measure, nu=nu)
        sp = sigma_p(W.to_numpy())
        if nu is None:
            expected = gaussian_var(0, sp, 0.99) if measure == "VaR" else \
                sp * stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01
        else:
            s = t_scale_from_sigma(sp, nu)
            expected = student_t_var(0, s, nu, 0.99) if measure == "VaR" else student_t_es(0, s, nu, 0.99)
        assert att.total == pytest.approx(expected)
        assert att.reconciliation_error == pytest.approx(0.0, abs=1e-15)

    def test_zero_mean_shares_equal_volatility_shares(self):
        # For zero-mean elliptical models every measure is k * sigma_p: identical percentage contributions.
        vol = volatility_attribution(COV, W).table["pct_contribution"]
        for att in (elliptical_attribution(COV, W, 0.99, "VaR"), elliptical_attribution(COV, W, 0.975, "ES", nu=4.0)):
            assert att.table["pct_contribution"].to_numpy() == pytest.approx(vol.to_numpy())

    def test_mean_term_and_finite_differences(self):
        mu = pd.Series({"A": 4e-4, "B": 1e-4, "C": -2e-4})
        att = elliptical_attribution(COV, W, 0.99, "VaR", mean=mu)
        z = stats.norm.ppf(0.99)
        rho = lambda w: -(w @ mu.to_numpy()) + z * sigma_p(w)
        w, h = W.to_numpy(), 1e-7
        assert att.total == pytest.approx(rho(w))
        for i in range(3):
            e = np.eye(3)[i] * h
            assert att.table["mcr"].iloc[i] == pytest.approx((rho(w + e) - rho(w - e)) / (2 * h), rel=1e-6)

    def test_multiplier_values(self):
        assert elliptical_multiplier(0.99, "VaR") == pytest.approx(2.326348, rel=1e-6)
        assert elliptical_multiplier(0.975, "ES") == pytest.approx(2.337803, rel=1e-6)
        with pytest.raises(ConfigError):
            elliptical_multiplier(0.99, "CVaR")
        with pytest.raises(ConfigError):
            elliptical_multiplier(0.99, "VaR", nu=2.0)


class TestHistoricalES:
    @pytest.fixture
    def returns(self):
        rng = np.random.default_rng(0)
        x = rng.multivariate_normal(np.zeros(3), COV.to_numpy(), size=500)
        return pd.DataFrame(x, columns=ASSETS, index=pd.bdate_range("2020-01-01", periods=500))

    def test_reconciles_to_historical_es(self, returns):
        for alpha in (0.95, 0.975, 0.99):
            att = historical_es_attribution(returns, W, alpha)
            assert att.total == pytest.approx(historical_es(returns @ W, alpha), rel=1e-12)
            assert att.table["ccr"].sum() == pytest.approx(att.total, rel=1e-12)

    def test_hand_example(self):
        # 40 days, 97.5% -> m(1-a) = 1 -> ES = the single worst portfolio day (k = 39, weight 0 on L_(39)).
        idx = pd.bdate_range("2024-01-01", periods=40)
        x = pd.DataFrame({"A": np.zeros(40), "B": np.zeros(40)}, index=idx)
        x.iloc[7] = [-0.10, 0.02]            # portfolio loss 0.6*0.10 - 0.4*0.02 = 0.052 (worst)
        x.iloc[8] = [-0.05, -0.01]           # portfolio loss 0.034
        att = historical_es_attribution(x, {"A": 0.6, "B": 0.4}, 0.975)
        assert att.total == pytest.approx(0.052)
        assert att.table["ccr"].tolist() == pytest.approx([0.06, -0.008])
        assert att.table["mcr"].tolist() == pytest.approx([0.10, -0.02])

    def test_close_to_gaussian_for_gaussian_data(self):
        rng = np.random.default_rng(1)
        x = pd.DataFrame(rng.multivariate_normal(np.zeros(3), COV.to_numpy(), size=200_000), columns=ASSETS)
        hist = historical_es_attribution(x, W, 0.975).table["pct_contribution"]
        gauss = elliptical_attribution(COV, W, 0.975, "ES").table["pct_contribution"]
        assert hist.to_numpy() == pytest.approx(gauss.to_numpy(), abs=0.02)

    def test_zero_weight_asset_contributes_nothing(self, returns):
        att = historical_es_attribution(returns, {"A": 0.7, "B": 0.3, "C": 0.0}, 0.975)
        assert att.table.loc["C", "ccr"] == 0.0
        assert np.isnan(att.table.loc["C", "mcr"])


def test_input_validation():
    with pytest.raises(ConfigError):
        volatility_attribution(COV, {"A": 0.5, "B": 0.5})
    with pytest.raises(ConfigError):
        volatility_attribution(COV, {"A": 0.5, "B": 0.3, "C": 0.3})
    with pytest.raises(ConfigError):
        capital_vs_risk([])


def test_capital_vs_risk_table():
    t = capital_vs_risk([volatility_attribution(COV, W), elliptical_attribution(COV, W, 0.99, "VaR")])
    assert list(t.columns) == ["capital", "Volatility", "Gaussian VaR 99.0%"]
    assert t["capital"].sum() == pytest.approx(1.0)
