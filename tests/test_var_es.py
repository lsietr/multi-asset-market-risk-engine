"""VaR and Expected Shortfall: definitions, known values, sign conventions and invariants.

Independent checks used:
* numpy.quantile(method="inverted_cdf") for the historical VaR definition;
* numerical integration of the normal quantile function for Gaussian ES;
* published standard-normal values (z_0.99 = 2.3263, ES_0.975 = 2.3378).
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError
from risk_engine.expected_shortfall import gaussian_es, historical_es, parametric_es
from risk_engine.risk_summary import var_es_table
from risk_engine.var import (
    gaussian_var,
    historical_var,
    historical_var_interval,
    min_observations,
    parametric_var,
    tail_rank,
)

ALPHAS = [0.95, 0.975, 0.99]


@pytest.fixture
def ladder() -> np.ndarray:
    """Returns -0.001, -0.002, ..., -0.100: losses are exactly 0.001 * (1..100)."""
    return -np.arange(1, 101) / 1000.0


@pytest.fixture
def fat_tailed() -> np.ndarray:
    return np.random.default_rng(11).standard_t(4, 5000) * 0.01


class TestHistoricalVaR:
    def test_known_values(self, ladder):
        # m = 100: 95% -> k = 95; 97.5% -> k = ceil(97.5) = 98; 99% -> k = 99.
        assert math.isclose(historical_var(ladder, 0.95), 0.095)
        assert math.isclose(historical_var(ladder, 0.975), 0.098)
        assert math.isclose(historical_var(ladder, 0.99), 0.099)

    def test_rank_rule_250_days(self):
        assert tail_rank(250, 0.99) == 248      # third-largest loss
        assert tail_rank(250, 0.975) == 244     # seventh-largest loss
        assert tail_rank(250, 0.95) == 238      # thirteenth-largest loss
        assert tail_rank(100, 0.95) == 95       # 100 * 0.95 is not rounded up to 96

    @pytest.mark.parametrize("alpha", ALPHAS + [0.9, 0.999])
    def test_matches_inverted_cdf_definition(self, fat_tailed, alpha):
        expected = np.quantile(-fat_tailed, alpha, method="inverted_cdf")
        assert historical_var(fat_tailed, alpha) == pytest.approx(expected, abs=0)

    def test_is_an_observed_loss(self, fat_tailed):
        assert historical_var(fat_tailed, 0.99) in set(-fat_tailed)

    def test_sign_convention_losses_positive(self):
        losing = np.full(100, -0.02)       # lose 2% every day
        gaining = np.full(100, 0.02)       # gain 2% every day
        assert historical_var(losing, 0.99) == pytest.approx(0.02)
        assert historical_var(gaining, 0.99) == pytest.approx(-0.02)  # negative VaR = a gain

    def test_positive_homogeneity_and_translation(self, fat_tailed):
        v = historical_var(fat_tailed, 0.99)
        assert historical_var(3 * fat_tailed, 0.99) == pytest.approx(3 * v)
        assert historical_var(fat_tailed + 0.001, 0.99) == pytest.approx(v - 0.001)

    def test_minimum_sample_sizes(self):
        assert [min_observations(a) for a in ALPHAS] == [20, 40, 100]
        with pytest.raises(InsufficientDataError, match="100"):
            historical_var(np.zeros(99), 0.99)
        historical_var(np.zeros(100), 0.99)  # exactly enough

    def test_invalid_inputs(self, ladder):
        with pytest.raises(DataError):
            historical_var(np.array([0.01, np.nan] * 50), 0.95)
        with pytest.raises(ConfigError):
            historical_var(ladder, 99)
        with pytest.raises(InsufficientDataError):
            historical_var(np.array([]), 0.95)

    def test_converges_to_normal_quantile(self):
        r = np.random.default_rng(0).standard_normal(400_000)
        assert historical_var(r, 0.99) == pytest.approx(stats.norm.ppf(0.99), abs=0.02)


class TestVaRInterval:
    def test_interval_brackets_estimate_and_has_coverage(self, fat_tailed):
        ci = historical_var_interval(fat_tailed, 0.99, level=0.90)
        assert ci.lower <= historical_var(fat_tailed, 0.99) <= ci.upper
        assert ci.coverage >= 0.90

    def test_small_sample_gives_open_upper_bound(self):
        # With 100 days at 99% there are too few tail points to bound the quantile above.
        ci = historical_var_interval(np.random.default_rng(1).normal(size=100), 0.99, level=0.90)
        assert ci.upper == math.inf

    def test_coverage_by_simulation(self):
        """The interval should contain the true N(0,1) 99% quantile in >= ~90% of samples."""
        rng, q, hits, n = np.random.default_rng(5), stats.norm.ppf(0.99), 0, 400
        for _ in range(n):
            ci = historical_var_interval(-rng.standard_normal(500), 0.99, level=0.90)
            hits += ci.lower <= q < ci.upper
        assert hits / n > 0.86


class TestParametricVaR:
    def test_standard_normal_values(self):
        assert gaussian_var(0, 1, 0.95) == pytest.approx(1.644854, abs=1e-6)
        assert gaussian_var(0, 1, 0.975) == pytest.approx(1.959964, abs=1e-6)
        assert gaussian_var(0, 1, 0.99) == pytest.approx(2.326348, abs=1e-6)

    def test_mean_shifts_var(self):
        assert gaussian_var(0.001, 0.01, 0.99) == pytest.approx(0.01 * 2.326348 - 0.001, abs=1e-8)

    def test_zero_mean_is_default(self):
        r = np.random.default_rng(2).normal(0.002, 0.01, 1000)
        sigma = r.std(ddof=1)
        assert parametric_var(r, 0.99) == pytest.approx(sigma * stats.norm.ppf(0.99))
        assert parametric_var(r, 0.99, include_mean=True) == pytest.approx(
            -r.mean() + sigma * stats.norm.ppf(0.99))

    def test_negative_sigma_rejected(self):
        with pytest.raises(ConfigError):
            gaussian_var(0.0, -0.01, 0.99)


class TestExpectedShortfall:
    def test_historical_known_values(self, ladder):
        # 95%: m(1-a) = 5 -> mean of the 5 largest losses 0.096..0.100.
        assert historical_es(ladder, 0.95) == pytest.approx(0.098)
        # 97.5%: m(1-a) = 2.5, k = 98, weight 0.5 on L_(98):
        #   (0.5*0.098 + 0.099 + 0.100) / 2.5 = 0.0992
        assert historical_es(ladder, 0.975) == pytest.approx(0.0992)
        # 99%: k = 99, weight 0 on L_(99) -> ES = L_(100).
        assert historical_es(ladder, 0.99) == pytest.approx(0.100)

    def test_basel_window_weights(self):
        """m = 250 at 97.5%: six largest losses plus a quarter of the seventh, / 6.25."""
        losses = np.arange(1, 251, dtype=float)
        expected = (0.25 * 244 + sum(range(245, 251))) / 6.25
        assert historical_es(-losses, 0.975) == pytest.approx(expected)

    def test_matches_tail_integral_numerically(self, fat_tailed):
        """Integrate the empirical quantile function directly and compare."""
        losses = np.sort(-fat_tailed)
        m, a = losses.size, 0.975
        q = lambda u: losses[min(math.ceil(m * u - 1e-12), m) - 1]
        grid = np.linspace(a, 1, 200_001)[1:]
        approx = np.mean([q(u) for u in grid])
        assert historical_es(fat_tailed, a) == pytest.approx(approx, rel=1e-3)

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_es_at_least_var(self, fat_tailed, alpha):
        assert historical_es(fat_tailed, alpha) >= historical_var(fat_tailed, alpha)
        assert parametric_es(fat_tailed, alpha) >= parametric_var(fat_tailed, alpha)

    def test_gaussian_es_closed_form_against_integration(self):
        for a in ALPHAS:
            integral, _ = integrate.quad(stats.norm.ppf, a, 1)
            assert gaussian_es(0, 1, a) == pytest.approx(integral / (1 - a), rel=1e-6)

    def test_basel_calibration_point(self):
        """Gaussian ES at 97.5% is close to Gaussian VaR at 99%."""
        assert gaussian_es(0, 1, 0.975) == pytest.approx(2.337803, abs=1e-6)
        assert abs(gaussian_es(0, 1, 0.975) - gaussian_var(0, 1, 0.99)) < 0.012

    def test_es_converges_for_normal_sample(self):
        r = np.random.default_rng(4).standard_normal(400_000)
        assert historical_es(r, 0.975) == pytest.approx(gaussian_es(0, 1, 0.975), abs=0.02)

    def test_fat_tails_raise_es_relative_to_var(self, fat_tailed):
        """For Student-t(4) data, historical ES/VaR exceeds the Gaussian ratio."""
        gauss_ratio = gaussian_es(0, 1, 0.99) / gaussian_var(0, 1, 0.99)
        hist_ratio = historical_es(fat_tailed, 0.99) / historical_var(fat_tailed, 0.99)
        assert hist_ratio > gauss_ratio


class TestRiskTable:
    def test_table_shape_units_and_window(self):
        idx = pd.bdate_range("2020-01-01", periods=600)
        r = pd.Series(np.random.default_rng(9).normal(0, 0.01, 600), index=idx)
        t = var_es_table(r, ALPHAS, 1_000_000, window=250)
        assert t.shape[0] == 9
        assert t.attrs["n_obs"] == 250 and t.attrs["window_start"] == idx[-250]
        np.testing.assert_allclose(t["var_usd"], t["var_pct"] * 1_000_000)
        assert (t["es_pct"] >= t["var_pct"]).all()
        assert t.loc[("Historical", 0.99), "var_pct"] == historical_var(r.iloc[-250:], 0.99)

    def test_window_longer_than_sample(self):
        r = pd.Series(np.zeros(100), index=pd.bdate_range("2020-01-01", periods=100))
        with pytest.raises(InsufficientDataError):
            var_es_table(r, [0.95], 1_000_000, window=250)
