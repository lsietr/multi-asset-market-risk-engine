"""Backtesting: look-ahead safety, exception logic and statistical tests.

Hand-computed likelihoods are written out explicitly with math.log so they
are independent of the implementation (which uses scipy.special.xlogy).
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk_engine.backtesting import (
    backtest_summary,
    basel_traffic_light,
    christoffersen_independence,
    conditional_coverage,
    kupiec_pof,
    rolling_exception_count,
    rolling_var_forecasts,
)
from risk_engine.exceptions import DataError, InsufficientDataError
from risk_engine.var import historical_var, parametric_var


@pytest.fixture
def returns() -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=400)
    return pd.Series(np.random.default_rng(21).standard_t(5, 400) * 0.01, index=idx)


class TestNoLookAhead:
    def test_first_forecast_date_and_count(self, returns):
        fc = rolling_var_forecasts(returns, 100, [0.95, 0.99])
        assert fc.var.index[0] == returns.index[100]
        assert len(fc.var) == len(returns) - 100
        pd.testing.assert_series_equal(fc.realised_loss, -returns.iloc[100:], check_names=False)

    @pytest.mark.parametrize("i", [100, 250, 399])
    def test_forecast_uses_only_previous_window(self, returns, i):
        fc = rolling_var_forecasts(returns, 100, [0.99])
        t = returns.index[i]
        prior = returns.iloc[i - 100:i]
        assert fc.var.loc[t, ("Historical", 0.99)] == historical_var(prior, 0.99)
        assert fc.var.loc[t, ("Gaussian (zero mean)", 0.99)] == pytest.approx(parametric_var(prior, 0.99))

    def test_changing_today_and_future_does_not_change_forecast(self, returns):
        """Perturb R_t and everything after: forecasts up to and including t are unchanged."""
        i = 250
        shocked = returns.copy()
        shocked.iloc[i:] = shocked.iloc[i:] * 5 - 0.2
        a = rolling_var_forecasts(returns, 100, [0.95, 0.99]).var
        b = rolling_var_forecasts(shocked, 100, [0.95, 0.99]).var
        t = returns.index[i]
        pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t])
        assert not a.loc[returns.index[i + 1]:].equals(b.loc[returns.index[i + 1]:])

    def test_insufficient_history(self, returns):
        with pytest.raises(InsufficientDataError):
            rolling_var_forecasts(returns.iloc[:100], 100, [0.95])
        with pytest.raises(InsufficientDataError):
            rolling_var_forecasts(returns, 50, [0.99])  # 50 < 100 needed at 99%


class TestExceptions:
    def test_strict_inequality(self):
        idx = pd.bdate_range("2021-01-01", periods=3)
        from risk_engine.backtesting import VaRForecasts
        var = pd.DataFrame({("M", 0.99): [0.02, 0.02, 0.02]}, index=idx)
        var.columns = pd.MultiIndex.from_tuples(var.columns, names=["model", "alpha"])
        fc = VaRForecasts(var, pd.Series([0.01, 0.02, 0.03], index=idx), window=1)
        assert fc.exceptions()[("M", 0.99)].tolist() == [0, 0, 1]  # equal is not a breach

    def test_rolling_count(self):
        s = pd.Series([1, 0, 1, 1, 0])
        assert rolling_exception_count(s, 3).tolist()[2:] == [2, 2, 2]


class TestKupiec:
    def test_zero_exceptions_closed_form(self):
        res = kupiec_pof(250, 0, 0.01)
        assert res.statistic == pytest.approx(-2 * 250 * math.log(0.99))
        assert res.statistic == pytest.approx(5.0252, abs=1e-4)
        assert res.p_value == pytest.approx(0.02499, abs=1e-4)

    def test_hand_computed_value(self):
        T, x, p = 250, 7, 0.01
        ph = x / T
        lr = -2 * ((T - x) * math.log(1 - p) + x * math.log(p)
                   - (T - x) * math.log(1 - ph) - x * math.log(ph))
        assert kupiec_pof(T, x, p).statistic == pytest.approx(lr)

    def test_exact_expected_count_gives_zero(self):
        res = kupiec_pof(100, 5, 0.05)
        assert res.statistic == pytest.approx(0, abs=1e-12) and res.p_value == pytest.approx(1.0)

    def test_all_exceptions(self):
        assert kupiec_pof(10, 10, 0.05).statistic == pytest.approx(-2 * 10 * math.log(0.05))

    def test_invalid_counts(self):
        with pytest.raises(DataError):
            kupiec_pof(10, 11, 0.05)


class TestChristoffersen:
    def test_equal_transition_probabilities_give_zero(self):
        res = christoffersen_independence([0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
        assert (res.n00, res.n01, res.n10, res.n11) == (4, 2, 2, 1)
        assert res.statistic == pytest.approx(0, abs=1e-12)

    def test_clustered_hand_computed(self):
        res = christoffersen_independence([0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
        assert (res.n00, res.n01, res.n10, res.n11) == (5, 1, 1, 2)
        log_alt = 5 * math.log(5 / 6) + math.log(1 / 6) + math.log(1 / 3) + 2 * math.log(2 / 3)
        log_null = 6 * math.log(2 / 3) + 3 * math.log(1 / 3)
        assert res.statistic == pytest.approx(-2 * (log_null - log_alt))

    def test_no_exceptions_and_single_isolated_exception(self):
        assert christoffersen_independence(np.zeros(250)).statistic == 0.0
        single = np.zeros(250, dtype=int); single[100] = 1
        res = christoffersen_independence(single)  # n11 = 0: defined, finite
        assert math.isfinite(res.statistic) and res.n11 == 0

    def test_clustering_is_detected(self):
        i = np.zeros(1000, dtype=int)
        for start in (100, 400, 700):
            i[start:start + 4] = 1
        assert christoffersen_independence(i).p_value < 0.01

    def test_conditional_coverage_is_sum(self):
        i = np.array([0] * 90 + [1, 1] + [0] * 8)
        cc = conditional_coverage(i, 0.05)
        expected = kupiec_pof(100, 2, 0.05).statistic + christoffersen_independence(i).statistic
        assert cc.statistic == pytest.approx(expected) and cc.df == 2

    def test_rejects_non_binary(self):
        with pytest.raises(DataError):
            christoffersen_independence([0, 2, 1])


class TestTrafficLight:
    def test_basel_1996_zone_boundaries(self):
        zones = [basel_traffic_light(x) for x in range(13)]
        assert zones[:5] == ["green"] * 5
        assert zones[5:10] == ["yellow"] * 5
        assert zones[10:] == ["red"] * 3


class TestOnSimulatedData:
    def test_correct_model_has_nominal_coverage(self):
        """i.i.d. normal returns: the Gaussian model should pass at 95% and 99%."""
        idx = pd.bdate_range("2010-01-01", periods=3250)
        r = pd.Series(np.random.default_rng(8).normal(0, 0.01, 3250), index=idx)
        fc = rolling_var_forecasts(r, 250, [0.95, 0.99], {"G": lambda x, a: parametric_var(x, a)})
        summary = backtest_summary(fc)
        for a in (0.95, 0.99):
            row = summary.loc[("G", a)]
            assert row["rate"] == pytest.approx(1 - a, rel=0.3)
            assert row["kupiec_p"] > 0.05

    def test_summary_columns(self, returns):
        s = backtest_summary(rolling_var_forecasts(returns, 100, [0.99]))
        assert {"kupiec_p", "christoffersen_p", "cc_p", "basel_zone_last250"} <= set(s.columns)
        assert s.loc[("Historical", 0.99), "days"] == 300
