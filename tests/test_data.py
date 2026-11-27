"""Data pipeline: returns, cleaning/alignment, caching and download handling.

No test touches the network: downloads are replaced by fakes.
"""

import math

import numpy as np
import pandas as pd
import pytest

from risk_engine import data as data_mod
from risk_engine.data import (
    cache_path,
    clean_prices,
    get_prices,
    log_returns,
    simple_returns,
)
from risk_engine.exceptions import DataError, InsufficientDataError


def _dates(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n, name="date")


class TestReturns:
    def test_known_simple_and_log_returns(self):
        prices = pd.DataFrame({"X": [100.0, 110.0, 99.0]}, index=_dates(3))
        r = simple_returns(prices)["X"].to_numpy()
        lr = log_returns(prices)["X"].to_numpy()
        np.testing.assert_allclose(r, [0.10, -0.10])
        np.testing.assert_allclose(lr, [math.log(1.1), math.log(0.9)])

    def test_log_return_identity(self):
        prices = pd.DataFrame({"X": [50.0, 55.0, 52.0, 60.0]}, index=_dates(4))
        np.testing.assert_allclose(log_returns(prices), np.log1p(simple_returns(prices)))

    def test_log_returns_add_over_time_simple_returns_compound(self):
        prices = pd.DataFrame({"X": [100.0, 120.0, 90.0]}, index=_dates(3))
        assert math.isclose(log_returns(prices)["X"].sum(), math.log(90 / 100))
        assert math.isclose((1 + simple_returns(prices)["X"]).prod() - 1, -0.10)

    def test_returns_labelled_by_end_date(self):
        prices = pd.DataFrame({"X": [100.0, 110.0]}, index=_dates(2))
        assert simple_returns(prices).index[0] == prices.index[1]

    def test_missing_values_rejected(self):
        prices = pd.DataFrame({"X": [100.0, np.nan, 99.0]}, index=_dates(3))
        with pytest.raises(DataError, match="missing"):
            simple_returns(prices)

    def test_insufficient_observations(self):
        with pytest.raises(InsufficientDataError):
            simple_returns(pd.DataFrame({"X": [100.0]}, index=_dates(1)))


class TestCleaning:
    def test_date_with_any_missing_asset_is_dropped_for_all(self):
        idx = _dates(5)
        raw = pd.DataFrame(
            {"A": [100, 101, 102, 103, 104], "B": [50, 51, np.nan, 53, 54]}, index=idx, dtype=float
        )
        clean, report = clean_prices(raw)
        assert idx[2] not in clean.index
        assert report.dropped_dates == [idx[2]]
        assert report.missing == {"B": [idx[2]]}
        # The next return spans two days for BOTH assets (same interval).
        r = simple_returns(clean)
        assert math.isclose(r.loc[idx[3], "A"], 103 / 101 - 1)
        assert math.isclose(r.loc[idx[3], "B"], 53 / 51 - 1)

    def test_no_forward_fill(self):
        raw = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, np.nan, 3.0]}, index=_dates(3))
        clean, _ = clean_prices(raw)
        assert len(clean) == 2  # the NaN row is removed, not filled

    def test_unsorted_index_is_sorted_and_duplicates_reported(self):
        idx = pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-02", "2024-01-04"])
        raw = pd.DataFrame({"A": [3.0, 2.0, 999.0, 4.0]}, index=idx)
        clean, report = clean_prices(raw)
        assert clean.index.is_monotonic_increasing
        assert report.duplicate_dates == [pd.Timestamp("2024-01-02")]
        assert clean.loc["2024-01-02", "A"] == 2.0  # first occurrence kept

    def test_non_positive_prices_removed_and_reported(self):
        raw = pd.DataFrame({"A": [10.0, 0.0, 11.0, -1.0, 12.0]}, index=_dates(5))
        clean, report = clean_prices(raw)
        assert len(report.non_positive["A"]) == 2
        assert (clean["A"] > 0).all()

    def test_large_moves_flagged_but_kept(self):
        raw = pd.DataFrame({"A": [100.0, 85.0, 86.0]}, index=_dates(3))
        clean, report = clean_prices(raw, large_move_threshold=0.10)
        assert len(clean) == 3
        assert len(report.large_moves) == 1
        assert math.isclose(report.large_moves.iloc[0]["simple_return"], -0.15)

    def test_stale_runs_flagged(self):
        raw = pd.DataFrame({"A": [1.0, 2.0, 2.0, 2.0, 3.0, 4.0]}, index=_dates(6))
        _, report = clean_prices(raw, stale_run_threshold=3)
        assert len(report.stale_runs) == 1
        assert report.stale_runs.iloc[0]["length"] == 3

    def test_insufficient_common_dates(self):
        raw = pd.DataFrame({"A": [1.0, np.nan], "B": [np.nan, 1.0]}, index=_dates(2))
        with pytest.raises(InsufficientDataError):
            clean_prices(raw)

    def test_report_renders(self):
        raw = pd.DataFrame({"A": [1.0, 1.05, 1.1]}, index=_dates(3))
        _, report = clean_prices(raw)
        assert "DATA QUALITY REPORT" in str(report)


class TestCache:
    def test_cache_round_trip_and_reuse(self, tmp_path):
        calls = []

        def fake_fetcher(tickers, start, end):
            calls.append(1)
            return pd.DataFrame({"A": [1.0, 1.1], "B": [2.0, 2.2]}, index=_dates(2))

        start = pd.Timestamp("2024-01-01")
        p1, m1 = get_prices(["A", "B"], start, None, cache_dir=tmp_path, fetcher=fake_fetcher)
        p2, m2 = get_prices(["A", "B"], start, None, cache_dir=tmp_path, fetcher=fake_fetcher)
        assert len(calls) == 1 and m2["loaded_from_cache"] and not m1["loaded_from_cache"]
        pd.testing.assert_frame_equal(p1, p2, check_freq=False)
        assert "downloaded_at_utc" in m2
        get_prices(["A", "B"], start, None, cache_dir=tmp_path, fetcher=fake_fetcher, refresh=True)
        assert len(calls) == 2

    def test_cache_name_depends_on_request(self, tmp_path):
        s = pd.Timestamp("2015-01-01")
        assert cache_path(tmp_path, ["A"], s, None) != cache_path(tmp_path, ["B"], s, None)


class TestYahooFetch:
    """yfinance is replaced by a fake: we test OUR handling of its output."""

    @staticmethod
    def _fake_frame(tickers, n=3):
        cols = pd.MultiIndex.from_product([["Close", "Volume"], tickers], names=["Price", "Ticker"])
        idx = pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=n), name="Date")
        return pd.DataFrame(np.arange(1, n * len(cols) + 1, dtype=float).reshape(n, -1), index=idx, columns=cols)

    def test_extracts_close_and_makes_end_inclusive(self, monkeypatch):
        import yfinance

        seen = {}

        def fake_download(tickers, **kwargs):
            seen.update(kwargs)
            return self._fake_frame(tickers)

        monkeypatch.setattr(yfinance, "download", fake_download)
        out = data_mod.fetch_yahoo_prices(["A", "B"], pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-31"))
        assert list(out.columns) == ["A", "B"]
        assert seen["end"] == "2024-02-01"  # yfinance end is exclusive
        assert seen["auto_adjust"] is True

    def test_empty_download_raises(self, monkeypatch):
        import yfinance

        monkeypatch.setattr(yfinance, "download", lambda tickers, **kw: pd.DataFrame())
        with pytest.raises(DataError, match="no data"):
            data_mod.fetch_yahoo_prices(["A"], pd.Timestamp("2024-01-01"))

    def test_ticker_with_no_data_raises(self, monkeypatch):
        import yfinance

        def fake_download(tickers, **kwargs):
            frame = self._fake_frame(tickers)
            frame[("Close", "B")] = np.nan
            return frame

        monkeypatch.setattr(yfinance, "download", fake_download)
        with pytest.raises(DataError, match="B"):
            data_mod.fetch_yahoo_prices(["A", "B"], pd.Timestamp("2024-01-01"))


class TestIncompleteSession:
    """A live intraday price must never be stored as a daily close."""

    @staticmethod
    def _prices():
        idx = pd.to_datetime(["2026-11-25", "2026-11-27"])
        return pd.DataFrame({"A": [1.0, 1.1]}, index=idx)

    def test_today_dropped_during_session(self):
        now = pd.Timestamp("2026-11-27 15:00", tz="America/New_York").tz_convert("UTC")
        kept, dropped = data_mod.drop_incomplete_session(self._prices(), now)
        assert dropped == [pd.Timestamp("2026-11-27")] and len(kept) == 1

    def test_today_kept_after_close_buffer(self):
        now = pd.Timestamp("2026-11-27 19:00", tz="America/New_York").tz_convert("UTC")
        kept, dropped = data_mod.drop_incomplete_session(self._prices(), now)
        assert dropped == [] and len(kept) == 2

    def test_utc_date_rollover_uses_new_york_date(self):
        # 01:00 UTC on 28 Nov is still 27 Nov (20:00) in New York: session complete.
        kept, _ = data_mod.drop_incomplete_session(self._prices(), pd.Timestamp("2026-11-28 01:00", tz="UTC"))
        assert len(kept) == 2
