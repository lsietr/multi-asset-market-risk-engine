"""Student-t closed forms, the nu estimator, simulation and Monte Carlo VaR/ES."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from risk_engine.backtesting import backtest_summary, rolling_var_forecasts
from risk_engine.exceptions import ConfigError, DataError
from risk_engine.expected_shortfall import gaussian_es, student_t_es
from risk_engine.monte_carlo import (
    T_MODEL,
    combine_forecasts,
    fit_t_dof,
    model_comparison_table,
    monte_carlo_var_es,
    rolling_monte_carlo_forecasts,
    rolling_student_t_forecasts,
    simulate_returns,
    t_log_likelihood,
)
from risk_engine.var import gaussian_var, student_t_var, t_scale_from_sigma

COV = np.array([[4.0, 1.2, 0.0], [1.2, 1.0, -0.3], [0.0, -0.3, 2.25]]) * 1e-4
TICKERS = ["A", "B", "C"]
W = {"A": 0.5, "B": 0.3, "C": 0.2}


def mvt_sample(nu: float, n: int, seed: int) -> pd.DataFrame:
    x = simulate_returns(COV, n, np.random.default_rng(seed), distribution="t", nu=nu)
    return pd.DataFrame(x, columns=TICKERS, index=pd.bdate_range("2010-01-01", periods=n))


class TestStudentTClosedForms:
    @pytest.mark.parametrize("nu", [3, 5, 30])
    @pytest.mark.parametrize("alpha", [0.95, 0.975, 0.99])
    def test_es_equals_integral_of_quantiles(self, nu, alpha):
        numeric = integrate.quad(lambda u: stats.t.ppf(u, nu), alpha, 1, limit=200)[0] / (1 - alpha)
        assert student_t_es(0.0, 1.0, nu, alpha) == pytest.approx(numeric, rel=1e-8)

    def test_large_nu_tends_to_gaussian(self):
        assert student_t_var(0, 1, 1e7, 0.99) == pytest.approx(gaussian_var(0, 1, 0.99), rel=1e-5)
        assert student_t_es(0, 1, 1e7, 0.99) == pytest.approx(gaussian_es(0, 1, 0.99), rel=1e-5)

    def test_scale_matches_standard_deviation(self):
        nu, sigma = 5.0, 0.01
        s = t_scale_from_sigma(sigma, nu)
        assert stats.t.std(nu, scale=s) == pytest.approx(sigma)

    def test_fat_tails_cross_over(self):
        # Same variance: the t has a LOWER 95% VaR but a HIGHER 99% VaR and ES than the normal.
        s = t_scale_from_sigma(1.0, 4.0)
        assert student_t_var(0, s, 4.0, 0.95) < gaussian_var(0, 1.0, 0.95)
        assert student_t_var(0, s, 4.0, 0.99) > gaussian_var(0, 1.0, 0.99)
        assert student_t_es(0, s, 4.0, 0.975) > gaussian_es(0, 1.0, 0.975)

    @pytest.mark.parametrize("nu", [2.0, 1.5, float("nan")])
    def test_rejects_infinite_variance(self, nu):
        with pytest.raises(ConfigError):
            student_t_var(0, 1, nu, 0.99)


class TestFitDof:
    def test_likelihood_matches_scipy(self):
        x = mvt_sample(6.0, 300, 1).to_numpy()
        cov = np.cov(x, rowvar=False, ddof=1)
        maha = np.einsum("ij,jk,ik->i", x, np.linalg.inv(cov), x)
        nu = 7.3
        ours = t_log_likelihood(nu, maha, 3, float(np.linalg.slogdet(cov)[1]))
        ref = stats.multivariate_t(loc=np.zeros(3), shape=cov * (nu - 2) / nu, df=nu).logpdf(x).sum()
        assert ours == pytest.approx(ref, rel=1e-10)

    @pytest.mark.parametrize("nu", [4.0, 8.0])
    def test_recovers_simulated_nu(self, nu):
        fit = fit_t_dof(mvt_sample(nu, 20_000, 2))
        assert fit.nu == pytest.approx(nu, rel=0.15)
        assert not fit.at_upper_bound

    def test_gaussian_data_give_large_nu(self):
        x = np.random.default_rng(3).multivariate_normal(np.zeros(3), COV, size=20_000)
        assert fit_t_dof(x).nu > 50

    def test_collinear_assets_fail_loudly(self):
        x = mvt_sample(5.0, 500, 4)
        x["D"] = x["A"]
        with pytest.raises(DataError, match="positive definite"):
            fit_t_dof(x)


class TestSimulation:
    @pytest.mark.parametrize("dist, nu", [("normal", None), ("t", 5.0)])
    def test_covariance_is_matched(self, dist, nu):
        x = simulate_returns(COV, 400_000, np.random.default_rng(5), distribution=dist, nu=nu)
        assert np.allclose(np.cov(x, rowvar=False), COV, atol=2e-6)
        assert np.allclose(x.mean(axis=0), 0, atol=1e-4)

    def test_t_has_fatter_tails(self):
        rng = np.random.default_rng(6)
        n = simulate_returns(COV, 200_000, rng)[:, 0]
        t = simulate_returns(COV, 200_000, rng, distribution="t", nu=5.0)[:, 0]
        assert stats.kurtosis(t) > 2 > abs(stats.kurtosis(n))

    def test_reproducible_with_seed(self):
        a = simulate_returns(COV, 1000, np.random.default_rng(7))
        b = simulate_returns(COV, 1000, np.random.default_rng(7))
        c = simulate_returns(COV, 1000, np.random.default_rng(8))
        assert np.array_equal(a, b) and not np.array_equal(a, c)

    def test_bad_inputs(self):
        with pytest.raises(ConfigError):
            simulate_returns(COV, 1000, np.random.default_rng(0), distribution="cauchy")
        with pytest.raises(ConfigError):
            simulate_returns(COV, 1000, np.random.default_rng(0), distribution="t", nu=2.0)


@pytest.fixture(scope="module")
def window():
    return mvt_sample(5.0, 250, 9)


@pytest.fixture(scope="module")
def returns():
    return mvt_sample(5.0, 400, 12)


class TestMonteCarloVaR:
    @pytest.mark.parametrize("dist", ["normal", "t"])
    def test_converges_to_closed_form(self, window, dist):
        for e in monte_carlo_var_es(window, W, [0.95, 0.975, 0.99], distribution=dist, n_sims=200_000, seed=11):
            assert abs(e.var - e.closed_form_var) < 4 * e.var_se
            assert abs(e.es - e.closed_form_es) < 4 * e.es_se
            assert e.var_interval.lower <= e.var <= e.var_interval.upper
            assert e.es >= e.var

    def test_standard_error_shrinks_like_root_n(self, window):
        small = monte_carlo_var_es(window, W, [0.99], n_sims=20_000, seed=1)[0].var_se
        large = monte_carlo_var_es(window, W, [0.99], n_sims=320_000, seed=1)[0].var_se
        assert small / large == pytest.approx(4.0, rel=0.35)      # sqrt(16) = 4

    def test_closed_form_uses_portfolio_sigma(self, window):
        e = monte_carlo_var_es(window, W, [0.99], n_sims=20_000, seed=1)[0]
        w = np.array([W[t] for t in TICKERS])
        sigma_p = math.sqrt(w @ np.cov(window.to_numpy(), rowvar=False, ddof=1) @ w)
        assert e.closed_form_var == pytest.approx(gaussian_var(0, sigma_p, 0.99))
        # equals the univariate parametric VaR of the daily-rebalanced portfolio returns
        assert sigma_p == pytest.approx(float((window @ pd.Series(W)).std(ddof=1)))

    def test_comparison_table(self, window):
        t = model_comparison_table(window, W, [0.95, 0.99], 1e6, n_sims=50_000)
        assert set(t.index.get_level_values("model")) == {"Gaussian (zero mean)", T_MODEL}
        assert t.attrs["nu"] > 2
        assert (t["mc_var_se"] > 0).all()
        assert t.loc[(T_MODEL, 0.99), "closed_form_var"] > t.loc[("Gaussian (zero mean)", 0.99), "closed_form_var"]

    def test_too_few_simulations_per_batch_rejected(self, window):
        with pytest.raises(ConfigError, match="tail observations per batch"):
            monte_carlo_var_es(window, W, [0.99], n_sims=10_000, n_batches=20)

    def test_weight_mismatch_rejected(self, window):
        with pytest.raises(ConfigError):
            monte_carlo_var_es(window, {"A": 0.5, "B": 0.5}, [0.99], n_sims=10_000)


class TestRollingForecasts:
    def test_student_t_no_look_ahead(self, returns):
        fc, nus = rolling_student_t_forecasts(returns, W, 200, [0.99])
        changed = returns.copy()
        changed.iloc[300:] *= 5.0
        fc2, _ = rolling_student_t_forecasts(changed, W, 200, [0.99])
        cutoff = returns.index[300]
        pd.testing.assert_frame_equal(fc.var.loc[:cutoff], fc2.var.loc[:cutoff])
        assert len(nus) == 200 and (nus > 2).all()

    def test_student_t_matches_manual_forecast(self, returns):
        fc, nus = rolling_student_t_forecasts(returns, W, 200, [0.99])
        sample = returns.iloc[50:250]                     # forecast for position 250
        nu = fit_t_dof(sample).nu
        sigma_p = float((sample @ pd.Series(W)).std(ddof=1))
        expected = student_t_var(0, t_scale_from_sigma(sigma_p, nu), nu, 0.99)
        assert fc.var[(T_MODEL, 0.99)].iloc[50] == pytest.approx(expected)
        assert nus.iloc[50] == pytest.approx(nu)

    def test_monte_carlo_forecasts_and_combination(self, returns):
        mc = rolling_monte_carlo_forecasts(returns, W, 200, [0.95, 0.99], n_sims=2_000, seed=3)
        again = rolling_monte_carlo_forecasts(returns, W, 200, [0.95, 0.99], n_sims=2_000, seed=3)
        pd.testing.assert_frame_equal(mc.var, again.var)
        rp = returns @ pd.Series(W)[TICKERS]
        assert np.allclose(mc.realised_loss, -rp.iloc[200:])
        both = combine_forecasts(rolling_var_forecasts(rp, 200, [0.95, 0.99]), mc)
        summary = backtest_summary(both)
        assert len(summary) == 2 * 2 + 2 * 2
        with pytest.raises(DataError):
            combine_forecasts(mc, rolling_var_forecasts(rp.iloc[1:], 200, [0.95, 0.99]))
