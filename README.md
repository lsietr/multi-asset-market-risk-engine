# Multi-Asset Portfolio Market Risk Engine

> **Status: Phase 0 — environment and architecture.** No risk results have
> been computed yet. This README grows as each phase is completed.

An educational, reproducible Python engine that measures, validates and
communicates the market risk of a hypothetical USD 1,000,000 multi-asset ETF
portfolio. It is **not** a regulatory-compliant FRTB capital model.

## The problem

A risk manager needs to answer four questions every day:

1. **How much could we lose?** — Value at Risk (VaR) and Expected Shortfall (ES).
2. **Can we trust that number?** — out-of-sample backtesting with formal tests.
3. **What happens in a crisis?** — historical and hypothetical stress tests.
4. **Where does the risk come from?** — risk attribution by asset.

## Default portfolio

| Asset | Proxy ETF | Weight |
|---|---|---:|
| US equities | SPY | 40% |
| US Treasury bonds (7–10y) | IEF | 25% |
| European equities | VGK | 15% |
| Gold | GLD | 10% |
| Emerging market equities | EEM | 10% |

ETFs are simplified proxies for asset-class exposures.

## Architecture

```
config/default_config.toml   single source of every parameter
src/risk_engine/
    config.py        load + validate configuration
    data.py          download, cache, clean, align prices -> returns
    synthetic.py     labelled synthetic data for offline tests
    portfolio.py     returns, P&L, volatility, covariance, drawdown
    var.py           historical / parametric / Monte Carlo VaR
    expected_shortfall.py
    backtesting.py   rolling forecasts, Kupiec, Christoffersen
    stress.py        historical + hypothetical scenarios
    attribution.py   marginal / component risk contributions
    macro.py         exploratory inflation-announcement analysis
    plotting.py      Plotly figures shared by notebooks + dashboard
app.py               Streamlit dashboard (presentation only, no maths)
notebooks/           methodology explanations
tests/               pytest suite
docs/                methodology plan, data sources, development log
reports/             research report and figures
```

Data flows one way: **config → data → portfolio → risk models →
validation / stress / attribution → plotting → dashboard.**

## Installation (macOS / Linux)

Requires Python 3.11 or 3.12.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

For exact reproduction use `pip install -r requirements-lock.txt` instead of
`requirements.txt`.

## Running the dashboard

```bash
streamlit run app.py
```

## Documentation

- [Methodology plan](docs/methodology_plan.md)
- [Data sources and licensing](docs/data_sources.md)
- [Development log](docs/development_log.md)

## Data

Market data is downloaded from Yahoo Finance via `yfinance` and cached
locally. It is **not** redistributed in this repository.

## Roadmap

- [x] Phase 0 — Environment and architecture
- [ ] Phase 1 — Data pipeline and portfolio analytics
- [ ] Phase 2 — Historical / parametric VaR and Expected Shortfall
- [ ] Phase 3 — Out-of-sample backtesting and coverage tests
- [ ] Phase 4 — Stress testing and Streamlit dashboard
- [ ] Phase 5 — Monte Carlo VaR, risk attribution, macro extension
- [ ] Phase 6 — Research report and publication
