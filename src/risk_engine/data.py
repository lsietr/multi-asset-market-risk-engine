"""Market data pipeline: download, cache, clean, align.

Phase 1 - not yet implemented.

Planned contents:
    - download_prices(tickers, start, end) via yfinance (adjusted closes).
    - Local CSV caching in data/raw/ (never committed to Git).
    - Missing-value handling and trading-date alignment.
    - simple_returns(prices), log_returns(prices).
    - Data-quality report: gaps, stale prices, outliers, coverage.
"""
