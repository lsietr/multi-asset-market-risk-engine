"""CPI release dates and the release-day comparison."""

import numpy as np
import pandas as pd
import pytest

from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError
from risk_engine.macro import (
    align_release_days,
    matched_placebo_test,
    comparison_by_period,
    event_window_profile,
    load_cpi_release_dates,
    release_day_comparison,
)


class TestReleaseDateFile:
    def test_committed_file(self):
        rel = load_cpi_release_dates()
        assert len(rel) == 142
        assert rel["release_date"].is_monotonic_increasing
        months = set(rel["reference_month"].astype(str))
        assert "2025-10" not in months          # not published: 2025 lapse in appropriations
        sep = rel.loc[rel["reference_month"].astype(str) == "2025-09", "release_date"].iloc[0]
        assert sep == pd.Timestamp("2025-10-24")
        # spot checks against the embargo lines of archived releases
        assert pd.Timestamp("2015-03-24") in set(rel["release_date"])
        assert pd.Timestamp("2024-02-13") in set(rel["release_date"])

    @pytest.mark.parametrize("body, match", [
        ("2024-01,2024-02-10\n", "weekend"),                          # a Saturday
        ("2024-02,2024-02-13\n", "precede"),                           # before the month ends
        ("2024-01,2024-02-13\n2024-01,2024-03-12\n", "duplicate"),
    ])
    def test_invalid_files_rejected(self, tmp_path, body, match):
        f = tmp_path / "dates.csv"
        f.write_text("# test\nreference_month,release_date\n" + body)
        with pytest.raises(DataError, match=match):
            load_cpi_release_dates(f)

    def test_missing_file(self, tmp_path):
        with pytest.raises(DataError):
            load_cpi_release_dates(tmp_path / "none.csv")


class TestAlignment:
    def test_holiday_release_rolls_to_next_trading_day(self):
        # Good Friday 2017-04-14: NYSE closed, CPI published -> reaction in Monday 2017-04-17's return.
        idx = pd.DatetimeIndex(["2017-04-12", "2017-04-13", "2017-04-17", "2017-04-18"])
        out = align_release_days(pd.to_datetime(["2017-04-13", "2017-04-14"]), idx)
        assert out["event_day"].tolist() == [pd.Timestamp("2017-04-13"), pd.Timestamp("2017-04-17")]
        assert out["rolled"].tolist() == [False, True]

    def test_outside_sample_dropped(self):
        idx = pd.bdate_range("2020-01-06", periods=10)
        out = align_release_days(pd.to_datetime(["2019-12-11", "2020-01-06", "2020-01-14", "2020-02-13"]), idx)
        assert out["event_day"].tolist() == [pd.Timestamp("2020-01-14")]   # first day has no prior close


@pytest.fixture
def toy():
    """200 days; every 20th day (from day 10) is a release with |R| = 2%, other days |R| = 1%."""
    idx = pd.bdate_range("2020-01-01", periods=200)
    sign = np.where(np.arange(200) % 2 == 0, 1.0, -1.0)
    r = 0.01 * sign
    events = idx[10::20]
    r[np.isin(idx, events)] *= 2
    return pd.DataFrame({"X": r, "Y": 0.01 * sign}, index=idx), events


class TestComparison:
    # |R| is constant within each group by construction, which scipy flags as a degenerate moment.
    @pytest.mark.filterwarnings("ignore:Precision loss occurred:RuntimeWarning")
    def test_hand_example(self, toy):
        returns, events = toy
        t = release_day_comparison(returns, events)
        assert t.loc["X", "release_days"] == 10 and t.loc["X", "other_days"] == 190
        assert t.loc["X", "abs_ratio"] == pytest.approx(2.0)
        assert t.loc["X", "mean_abs_release"] == pytest.approx(0.02)
        assert t.loc["X", "welch_abs_p"] < 1e-6
        assert t.loc["Y", "abs_ratio"] == pytest.approx(1.0)

    def test_too_few_events(self, toy):
        returns, events = toy
        with pytest.raises(InsufficientDataError):
            release_day_comparison(returns, events[:3])

    def test_missing_values_rejected(self, toy):
        returns, events = toy
        bad = returns.copy()
        bad.iloc[5, 0] = np.nan
        with pytest.raises(DataError):
            release_day_comparison(bad, events)

    def test_by_period(self):
        idx = pd.bdate_range("2019-01-01", periods=600)
        rng = np.random.default_rng(0)
        returns = pd.DataFrame({"X": rng.normal(0, 0.01, 600)}, index=idx)
        events = idx[5::21]
        t = comparison_by_period(returns, events, "2020-01-01")
        periods = t.index.get_level_values("period").unique()
        assert len(periods) == 3
        n = t.xs("X", level="series")["release_days"]
        assert n.iloc[0] == n.iloc[1] + n.iloc[2]
        with pytest.raises(ConfigError):
            comparison_by_period(returns, events, "2030-01-01")


def test_event_window_profile(toy):
    returns, events = toy
    prof = event_window_profile(returns["X"], events, window=3)
    assert list(prof.index) == [-3, -2, -1, 0, 1, 2, 3]
    assert prof.loc[0, "mean_abs_return"] == pytest.approx(0.02)
    assert prof.loc[1, "mean_abs_return"] == pytest.approx(0.01)
    assert (prof["n_events"] == 10).all()
    assert prof["baseline"].iloc[0] == pytest.approx(np.abs(returns["X"]).mean())
    with pytest.raises(ConfigError):
        event_window_profile(returns["X"], events, window=0)


class TestPlacebo:
    def test_detects_larger_release_day_moves(self, toy):
        returns, events = toy
        res = matched_placebo_test(returns["X"], events, n_draws=500, seed=1)
        assert res["observed_mean_abs"] == pytest.approx(0.02)
        assert res["placebo_mean_abs"] == pytest.approx(0.01)
        assert res["p_value"] == pytest.approx(1 / 501)

    def test_no_effect_gives_large_p_value(self):
        idx = pd.bdate_range("2015-01-01", periods=1500)
        r = pd.Series(np.random.default_rng(2).standard_t(4, 1500) * 0.01, index=idx)
        events = idx[10::21]
        res = matched_placebo_test(r, events, n_draws=1000, seed=3)
        assert 0.02 < res["p_value"] < 0.98
        assert res["ratio"] == pytest.approx(1.0, abs=0.25)

    def test_matches_on_month_volatility(self):
        # Volatile second half; releases only there. Month-matching compares against equally volatile days.
        idx = pd.bdate_range("2020-01-01", periods=400)
        rng = np.random.default_rng(4)
        vol = np.where(np.arange(400) < 200, 0.005, 0.02)
        r = pd.Series(rng.normal(0, 1, 400) * vol, index=idx)
        events = idx[210::21]
        res = matched_placebo_test(r, events, n_draws=1000, seed=5)
        assert res["p_value"] > 0.02          # no release effect once the regime is matched
        naive = release_day_comparison(r.to_frame("r"), events)
        assert naive.loc["r", "abs_ratio"] > 1.5   # the unmatched comparison is fooled
