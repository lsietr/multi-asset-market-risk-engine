# Multi-Asset Portfolio Market Risk Engine

> **Status: complete (Phases 0–6)** — data pipeline, VaR/ES, backtesting, stress
> testing, Monte Carlo, risk attribution, an exploratory CPI study, a Streamlit
> dashboard and a research report. 315 automated tests.

An educational, reproducible Python engine that measures, validates and
communicates the market risk of a hypothetical USD 1,000,000 multi-asset ETF
portfolio. It is **not** a regulatory-compliant FRTB capital model.

**Read the [research report](reports/research_report.md)** for the methods,
results and their interpretation.

![Executive overview of the dashboard](reports/screenshots/overview.png)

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
    var.py           historical / Gaussian / Student-t VaR
    monte_carlo.py   Cholesky simulation, Student-t fit, MC VaR/ES, rolling forecasts
    expected_shortfall.py
    backtesting.py   rolling forecasts, Kupiec, Christoffersen
    stress.py        historical + hypothetical scenarios
    attribution.py   Euler marginal / component risk contributions
    macro.py         exploratory CPI release-day analysis
    plotting.py      Plotly figures shared by notebooks + dashboard
app.py               Streamlit entry point (sidebar inputs, navigation)
dashboard/
    analysis.py      every dashboard number, computed without Streamlit
    views.py         the six pages (presentation only, no maths)
notebooks/           methodology explanations
tests/               pytest suite
docs/                methodology plan, data sources, development log
data/reference/      public-domain reference data (BLS CPI release dates)
reports/             research report, figures, screenshots and the scripts that build them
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
`requirements.txt`. To rebuild the report's static figures
(`python reports/build_report_assets.py`) also install
`requirements-report.txt` (Kaleido, which uses a local Chrome).

## Screenshots

| | |
|---|---|
| ![Risk analytics](reports/screenshots/risk_analytics.png) | ![Backtesting](reports/screenshots/backtesting.png) |
| ![Stress testing](reports/screenshots/stress_testing.png) | ![Risk attribution](reports/screenshots/risk_attribution.png) |

Screenshots of the local dashboard on real data to 25 November 2026
(rebuild with `python reports/capture_screenshots.py`).

## Running the dashboard

```bash
python -m risk_engine.data      # first run only: download and cache prices
streamlit run app.py
```

Pages: **Executive overview** (headline VaR/ES, drawdown, capital vs risk by
asset class, data quality), **Risk analytics** (VaR/ES by method and level,
Student-t and Monte Carlo comparison, loss distribution, order-statistic
confidence interval, volatility, correlations), **Backtesting** (historical,
Gaussian and Student-t forecasts vs losses, Kupiec/Christoffersen, Basel
zones), **Stress testing** (all scenarios, asset-level P&L, historical paths,
custom-scenario builder), **Risk attribution** (Euler contributions with
reconciliation) and **Macro: CPI releases** (exploratory). Weights, portfolio
value, confidence levels, windows and rebalancing are set in the sidebar and
validated; invalid inputs stop the app with a message, and weights are never
silently re-normalised. Choosing synthetic data puts a SYNTHETIC banner on
every page.

**Public demo mode.** `RISK_ENGINE_SYNTHETIC_ONLY=true streamlit run app.py`
offers synthetic data only (no real-data option, no download button). Use it
for any public deployment: Yahoo Finance data are for personal use and must
not be redistributed. See [docs/deployment.md](docs/deployment.md).

## Phase 1 results (Yahoo Finance data, 2015-01-02 to 2026-11-25)

| | Value |
|---|---:|
| Portfolio annualised volatility (daily rebalanced) | 11.6% |
| Weighted average of asset volatilities | 15.3% |
| Maximum drawdown | 22.1% (Dec 2021 – Oct 2022) |
| Portfolio excess kurtosis | 12.5 (normal = 0) |

Daily returns are strongly fat-tailed, and the stock–bond correlation moved
from about −0.4 (2015–2020) to positive values in 2022. Both facts matter
for the VaR models in Phase 2. Full details are in the
[development log](docs/development_log.md) and
`notebooks/01_data_and_portfolio_analytics.ipynb`.

Refresh the data cache with `python -m risk_engine.data --refresh`.

## Phase 2 results: one-day risk on USD 1,000,000 (last 250 trading days to 2026-11-25)

| Confidence | Historical VaR | Gaussian VaR | Historical ES | Gaussian ES |
|---|---:|---:|---:|---:|
| 95% | 1.34% ($13.4k) | 1.31% ($13.1k) | 1.81% ($18.1k) | 1.64% ($16.4k) |
| 97.5% | 1.54% ($15.4k) | 1.56% ($15.6k) | 2.15% ($21.5k) | 1.86% ($18.6k) |
| 99% | 2.46% ($24.6k) | 1.85% ($18.5k) | 2.48% ($24.8k) | 2.12% ($21.2k) |

Over the full sample the Gaussian model overstates 95% VaR but understates
99% VaR and ES — the signature of fat tails. See
`notebooks/02_value_at_risk_and_expected_shortfall.ipynb`.

## Phase 3 results: out-of-sample backtest (2,742 one-day forecasts, 250-day window)

| 99% VaR model | Expected exceptions | Observed | Kupiec p | Christoffersen p |
|---|---:|---:|---:|---:|
| Historical simulation | 27.4 | 32 | 0.39 | 0.0004 |
| Gaussian (zero mean) | 27.4 | 60 | < 0.0001 | 0.002 |

The Gaussian model fails at 99% but is well calibrated at 95%. Historical
simulation has the right average coverage, but its exceptions cluster in
stress periods (2020, 2022). See `notebooks/03_var_backtesting.ipynb`.

## Phase 4 results: stress tests on USD 1,000,000 (static positions)

| Scenario | Portfolio return | P&L (USD) |
|---|---:|---:|
| Equity sell-off (−20%, hypothetical) | −13.0% | −130,000 |
| Rates +100 bp (IEF via duration 6.79, convexity 56) | −1.6% | −16,275 |
| Combined equity, rates and gold (hypothetical) | −16.6% | −166,275 |
| COVID-19 crash, 19 Feb – 23 Mar 2020 | −20.8% | −207,731 |
| 2022 tightening, 3 Jan – 12 Oct 2022 | −22.0% | −220,399 |
| March 2023 banking turmoil, 8 – 17 Mar 2023 | +0.3% | +2,917 |

Treasuries cushioned the COVID crash and the 2023 banking turmoil, but fell
alongside equities in 2022, the worst scenario for this portfolio. Rate shocks
reach the bond ETF only through the issuer's published duration and
convexity (as of 2026-11-25). See `notebooks/04_stress_testing.ipynb`.

## Phase 5 results (data to 2026-11-25)

| 99% VaR model (backtest, 2,742 days) | Exceptions (27.4 expected) | Kupiec p |
|---|---:|---:|
| Historical simulation | 32 | 0.39 |
| Gaussian | 60 | < 0.0001 |
| Student-t (nu re-estimated daily, median 8.2) | 47 | 0.0006 |

Fat tails reduce, but do not remove, the Gaussian model's failure:
volatility that changes over time is the bigger problem. Monte Carlo
estimates match the closed forms within simulation error.

| Last 250 days | SPY | IEF | VGK | GLD | EEM |
|---|---:|---:|---:|---:|---:|
| Capital | 40% | 25% | 15% | 10% | 10% |
| Share of volatility (Euler) | 43% | 4% | 18% | 15% | 20% |
| Share of historical ES 97.5% | 45% | 2% | 17% | 14% | 23% |

Exploratory: on US CPI release days, IEF's absolute daily moves were about
1.3 times those on other days, concentrated in 2021–2026 and robust to a
month-matched placebo test; no consensus or surprise data are used and no
causal claim is made. See notebooks 05 and 06.

## Documentation

- [Methodology plan](docs/methodology_plan.md)
- [Data sources and licensing](docs/data_sources.md)
- [Development log](docs/development_log.md)
- [Research report](reports/research_report.md)
- [Running, sharing and deploying](docs/deployment.md)

## Data

Market data is downloaded from Yahoo Finance via `yfinance` and cached
locally. It is **not** redistributed in this repository. The only committed
data are our own synthetic series and the public-domain BLS CPI release
dates in `data/reference/`.

## Licence

Code and documentation are released under the [MIT Licence](LICENSE). The
licence covers this repository's own content only: market data are **not**
included and remain subject to their providers' terms (Yahoo Finance data are
downloaded by each user for personal use); BLS CPI release dates are public
domain; IEF duration and convexity are cited from the issuer's public page.

## Roadmap

- [x] Phase 0 — Environment and architecture
- [x] Phase 1 — Data pipeline and portfolio analytics
- [x] Phase 2 — Historical / parametric VaR and Expected Shortfall
- [x] Phase 3 — Out-of-sample backtesting and coverage tests
- [x] Phase 4 — Stress testing and Streamlit dashboard
- [x] Phase 5 — Monte Carlo VaR, risk attribution, macro extension
- [x] Phase 6 — Research report and release preparation
- [x] Release preparation (MIT licence, publication checklist)
