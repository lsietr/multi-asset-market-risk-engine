"""Market data pipeline: download, cache, clean, align and compute returns.

Pipeline
--------
1. ``get_prices``      : read adjusted closes from the local cache, or download
                         them from Yahoo Finance (via yfinance) and cache them.
2. ``clean_prices``    : sort, de-duplicate, reject non-positive prices, align
                         all assets on common trading dates, and produce a
                         :class:`DataQualityReport`.
3. ``simple_returns`` / ``log_returns`` : computed only AFTER alignment.

Missing-data policy (decided in Phase 1)
----------------------------------------
Only dates on which *every* asset has a valid price are kept. Every dropped
date is reported. Prices and returns are never forward-filled, because a
forward-filled price creates an artificial zero return that understates
volatility.

Because returns are computed after alignment, a dropped date makes the next
return span two trading days *for every asset at once*, so all assets'
returns always cover the same time interval.

Downloaded data is third-party data: it is cached in ``data/raw/`` and is
excluded from version control.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from risk_engine.config import PROJECT_ROOT, load_config
from risk_engine.exceptions import DataError, InsufficientDataError

PriceFetcher = Callable[[Sequence[str], pd.Timestamp, pd.Timestamp | None], pd.DataFrame]


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

@dataclass
class DataQualityReport:
    """Everything the cleaning step observed or changed. Nothing is hidden."""

    tickers: list[str]
    n_raw_dates: int
    n_clean_dates: int
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    duplicate_dates: list[pd.Timestamp] = field(default_factory=list)
    non_positive: dict[str, list[pd.Timestamp]] = field(default_factory=dict)
    missing: dict[str, list[pd.Timestamp]] = field(default_factory=dict)
    dropped_dates: list[pd.Timestamp] = field(default_factory=list)
    stale_runs: pd.DataFrame = field(default_factory=pd.DataFrame)
    large_moves: pd.DataFrame = field(default_factory=pd.DataFrame)
    large_move_threshold: float = 0.10
    stale_run_threshold: int = 3

    def summary_table(self) -> pd.DataFrame:
        """One row per ticker with counts of every issue found."""
        rows = []
        for t in self.tickers:
            n_stale = 0 if self.stale_runs.empty else int((self.stale_runs["ticker"] == t).sum())
            n_large = 0 if self.large_moves.empty else int((self.large_moves["ticker"] == t).sum())
            rows.append(
                {
                    "ticker": t,
                    "missing_dates": len(self.missing.get(t, [])),
                    "non_positive_prices": len(self.non_positive.get(t, [])),
                    f"stale_runs_ge_{self.stale_run_threshold}": n_stale,
                    f"moves_gt_{self.large_move_threshold:.0%}": n_large,
                }
            )
        return pd.DataFrame(rows).set_index("ticker")

    def __str__(self) -> str:
        lines = [
            "DATA QUALITY REPORT",
            f"  Assets          : {', '.join(self.tickers)}",
            f"  Raw dates       : {self.n_raw_dates}",
            f"  Clean dates     : {self.n_clean_dates} "
            f"({self.first_date.date()} to {self.last_date.date()})",
            f"  Dropped dates   : {len(self.dropped_dates)}",
            f"  Duplicate dates : {len(self.duplicate_dates)}",
            "",
            self.summary_table().to_string(),
        ]
        if not self.large_moves.empty:
            lines += ["", "  Large moves flagged for verification (NOT removed):",
                      self.large_moves.to_string(index=False)]
        return "\n".join(lines)


@dataclass
class MarketData:
    """Aligned prices and returns, labelled with their source.

    ``is_synthetic`` must be checked by any consumer that displays results,
    so that synthetic data is never presented as real market data.
    """

    prices: pd.DataFrame
    simple_returns: pd.DataFrame
    log_returns: pd.DataFrame
    quality: DataQualityReport
    source: str
    is_synthetic: bool
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Download and cache
# ---------------------------------------------------------------------------

def fetch_yahoo_prices(
    tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Download daily adjusted closing prices from Yahoo Finance.

    ``auto_adjust=True`` makes the "Close" field split- and dividend-adjusted,
    so returns computed from it are total returns. yfinance treats ``end`` as
    exclusive, so one day is added to make the requested end date inclusive.

    Raises :class:`DataError` if any ticker comes back empty: partial data is
    never returned silently.
    """
    import yfinance as yf  # imported lazily so offline code paths never need it

    yf_end = None if end is None else (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        list(tickers),
        start=start.strftime("%Y-%m-%d"),
        end=yf_end,
        auto_adjust=True,
        actions=False,
        progress=False,
        threads=False,
        multi_level_index=True,
    )
    if raw is None or raw.empty:
        raise DataError(f"Yahoo Finance returned no data for {list(tickers)}")
    if "Close" not in raw.columns.get_level_values(0):
        raise DataError(f"unexpected yfinance format, columns: {list(raw.columns)[:6]}")
    close = raw["Close"]
    if isinstance(close, pd.Series):  # defensive: single-ticker shape
        close = close.to_frame(name=tickers[0])
    missing = [t for t in tickers if t not in close.columns or close[t].isna().all()]
    if missing:
        raise DataError(f"no price data returned for {missing}")
    close = close[list(tickers)].copy()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "date"
    close.columns.name = None
    return close


#: Hour (New York time) after which today's bar is treated as a completed close.
#: US equity sessions close at 16:00 ET (13:00 on half-days); 18:00 leaves a buffer.
SESSION_COMPLETE_HOUR_NY = 18


def drop_incomplete_session(
    prices: pd.DataFrame, now_utc: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Remove a bar for today's New York date if the session may still be open.

    During market hours Yahoo returns the *live* price as today's "close".
    Treating it as a closing price would mix an intraday observation into a
    daily close-to-close series, so it is dropped (conservatively, even on
    half-days) unless the download happened after 18:00 New York time.
    """
    now_utc = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    now_ny = now_utc.tz_convert("America/New_York")
    today_ny = pd.Timestamp(now_ny.date())
    if now_ny.hour >= SESSION_COMPLETE_HOUR_NY:
        cutoff_mask = prices.index > today_ny  # only future-dated rows (should not exist)
    else:
        cutoff_mask = prices.index >= today_ny
    return prices[~cutoff_mask], list(prices.index[cutoff_mask])


def cache_path(
    cache_dir: Path, tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp | None
) -> Path:
    """Deterministic cache file name for a (tickers, start, end) request."""
    end_label = "latest" if end is None else end.strftime("%Y%m%d")
    name = f"yahoo_adjclose_{'-'.join(tickers)}_{start.strftime('%Y%m%d')}_{end_label}.csv"
    return Path(cache_dir) / name


def save_price_cache(prices: pd.DataFrame, path: Path, metadata: dict[str, Any]) -> None:
    """Write prices to CSV and provenance metadata to a JSON sidecar file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, float_format="%.10g")
    path.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2, default=str))


def load_price_cache(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read cached prices and their metadata."""
    if not path.is_file():
        raise DataError(f"cache file not found: {path}")
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index.name = "date"
    meta_path = path.with_suffix(".meta.json")
    metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return prices, metadata


def get_prices(
    tickers: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp | None = None,
    *,
    cache_dir: Path | str = PROJECT_ROOT / "data" / "raw",
    refresh: bool = False,
    fetcher: PriceFetcher = fetch_yahoo_prices,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return raw prices from the cache, downloading them if needed.

    Using the cache by default makes every run reproducible: the same file
    gives the same numbers. Pass ``refresh=True`` to download again (for
    example to extend an open-ended sample to the latest close).
    """
    path = cache_path(Path(cache_dir), tickers, start, end)
    if path.is_file() and not refresh:
        prices, metadata = load_price_cache(path)
        metadata["loaded_from_cache"] = True
        return prices, metadata

    prices = fetcher(tickers, start, end)
    incomplete: list[pd.Timestamp] = []
    if end is None:
        prices, incomplete = drop_incomplete_session(prices)
    metadata = {
        "source": "Yahoo Finance via yfinance",
        "field": "Close with auto_adjust=True (split- and dividend-adjusted)",
        "tickers": list(tickers),
        "requested_start": start.date().isoformat(),
        "requested_end": "latest" if end is None else end.date().isoformat(),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yfinance_version": _yfinance_version(),
        "dropped_possibly_incomplete_sessions": [d.date().isoformat() for d in incomplete],
        "licence_note": "Third-party data for personal research use; do not redistribute.",
    }
    save_price_cache(prices, path, metadata)
    metadata["loaded_from_cache"] = False
    return prices, metadata


def _yfinance_version() -> str:
    try:
        import yfinance as yf

        return str(yf.__version__)
    except Exception:  # pragma: no cover - informational only
        return "unknown"


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def _stale_runs(prices: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Find runs of >= ``threshold`` consecutive identical prices per asset."""
    records = []
    for ticker in prices.columns:
        s = prices[ticker]
        # A new run starts whenever the price differs from the previous one.
        run_id = (s != s.shift()).cumsum()
        for _, run in s.groupby(run_id):
            if len(run) >= threshold:
                records.append(
                    {"ticker": ticker, "start": run.index[0].date(),
                     "end": run.index[-1].date(), "length": len(run)}
                )
    return pd.DataFrame(records, columns=["ticker", "start", "end", "length"])


def clean_prices(
    raw: pd.DataFrame,
    *,
    large_move_threshold: float = 0.10,
    stale_run_threshold: int = 3,
    min_dates: int = 2,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Clean and align raw prices; return (clean prices, quality report).

    Changes made to the data
    ------------------------
    * index converted to a sorted, timezone-naive ``DatetimeIndex``;
    * duplicate dates: first occurrence kept, duplicates reported;
    * non-positive or infinite prices set to missing and reported;
    * dates on which ANY asset is missing are dropped and reported.

    Things only *reported* (never altered)
    --------------------------------------
    * runs of unchanged prices (possible stale quotes);
    * daily moves larger than ``large_move_threshold`` (to be verified
      against an independent source; genuine crashes must stay in the data).
    """
    if raw.empty:
        raise InsufficientDataError("price table is empty")

    prices = raw.copy()
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index))
    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    prices.index = prices.index.normalize()
    prices.index.name = "date"
    prices = prices.sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce").astype(float)
    tickers = list(prices.columns)
    n_raw = len(prices)

    dup_mask = prices.index.duplicated(keep="first")
    duplicate_dates = list(prices.index[dup_mask])
    prices = prices[~dup_mask]

    invalid = ~np.isfinite(prices) | (prices <= 0)
    invalid &= prices.notna()  # NaN is "missing", handled below, not "invalid"
    non_positive = {t: list(prices.index[invalid[t]]) for t in tickers if invalid[t].any()}
    prices = prices.mask(invalid)

    missing = {t: list(prices.index[prices[t].isna()]) for t in tickers if prices[t].isna().any()}
    keep = prices.notna().all(axis=1)
    dropped_dates = list(prices.index[~keep])
    clean = prices[keep]

    if len(clean) < min_dates:
        raise InsufficientDataError(
            f"only {len(clean)} common trading dates after cleaning; need >= {min_dates}"
        )

    stacked = (clean / clean.shift(1) - 1.0).stack()  # (date, ticker) -> return
    flagged = stacked[stacked.abs() > large_move_threshold]  # NaN compares False
    large_moves = flagged.rename("simple_return").reset_index()
    large_moves.columns = ["date", "ticker", "simple_return"]

    report = DataQualityReport(
        tickers=tickers,
        n_raw_dates=n_raw,
        n_clean_dates=len(clean),
        first_date=clean.index[0],
        last_date=clean.index[-1],
        duplicate_dates=duplicate_dates,
        non_positive=non_positive,
        missing=missing,
        dropped_dates=dropped_dates,
        stale_runs=_stale_runs(clean, stale_run_threshold),
        large_moves=large_moves,
        large_move_threshold=large_move_threshold,
        stale_run_threshold=stale_run_threshold,
    )
    return clean, report


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def _check_clean(prices: pd.DataFrame) -> None:
    if len(prices) < 2:
        raise InsufficientDataError("at least two prices are needed to compute a return")
    if prices.isna().any().any():
        raise DataError("prices contain missing values; run clean_prices first")
    if (prices <= 0).any().any():
        raise DataError("prices must be strictly positive")


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple returns R_t = P_t / P_{t-1} - 1, labelled by the END date t."""
    _check_clean(prices)
    return (prices / prices.shift(1) - 1.0).iloc[1:]


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns r_t = ln(P_t / P_{t-1}) = ln(1 + R_t), labelled by date t."""
    _check_clean(prices)
    return np.log(prices / prices.shift(1)).iloc[1:]


# ---------------------------------------------------------------------------
# One-call entry point
# ---------------------------------------------------------------------------

def load_market_data(
    config: dict[str, Any] | None = None,
    *,
    refresh: bool = False,
    fetcher: PriceFetcher = fetch_yahoo_prices,
) -> MarketData:
    """Run the full real-data pipeline described in the configuration."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    tickers = list(cfg["portfolio"]["weights"].index)
    raw, metadata = get_prices(
        tickers,
        data_cfg["start_date"],
        data_cfg["end_date"],
        cache_dir=PROJECT_ROOT / data_cfg.get("cache_dir", "data/raw"),
        refresh=refresh,
        fetcher=fetcher,
    )
    clean, report = clean_prices(
        raw,
        large_move_threshold=data_cfg.get("large_move_threshold", 0.10),
        stale_run_threshold=data_cfg.get("stale_run_threshold", 3),
    )
    return MarketData(
        prices=clean,
        simple_returns=simple_returns(clean),
        log_returns=log_returns(clean),
        quality=report,
        source=metadata.get("source", "Yahoo Finance via yfinance"),
        is_synthetic=False,
        metadata=metadata,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: ``python -m risk_engine.data [--refresh]`` prints the quality report."""
    parser = argparse.ArgumentParser(description="Download/cache prices and report data quality.")
    parser.add_argument("--refresh", action="store_true", help="re-download instead of using cache")
    args = parser.parse_args(argv)
    md = load_market_data(refresh=args.refresh)
    print(f"Source: {md.source} | downloaded {md.metadata.get('downloaded_at_utc')} "
          f"| from cache: {md.metadata.get('loaded_from_cache')}")
    print(md.quality)


if __name__ == "__main__":
    main()
