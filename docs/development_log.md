# Development Log

Records decisions, errors, assumptions and limitations, phase by phase.
Decisions are attributed: **[Owner]** = decided by the project owner,
**[Proposed]** = proposed by the mentor and awaiting the owner's approval.

---

## 2026-11-27 — Phase 0: environment and architecture

### Environment inspection (read-only)

| Item | Finding | Consequence |
|---|---|---|
| OS | macOS 26.6.2, Apple Silicon (arm64) | — |
| Default `python3` | Anaconda 3.13.5, conda `base` auto-activated | Not used: outside the 3.11/3.12 target and shared with other work |
| python.org Python | 3.11.9 at `/usr/local/bin/python3.11` | **Used** for the project virtual environment |
| Package managers | conda present; no Homebrew, pyenv or uv | Plain `venv` + `pip` chosen (no new system software needed) |
| Git | 2.50.1; **no global `user.name` / `user.email`** | Owner must set identity before the first commit |
| GitHub CLI | not installed | Not needed until publication (Phase 6) |

### Decisions

- **[Owner]** Work on branch `phase-0/environment-setup`.
- **[Proposed]** `src/` layout with an installable package `risk_engine`
  (`pip install -e .`), so tests, notebooks and the dashboard all import the
  same code without path hacks.
- **[Proposed]** Configuration in TOML, read with the standard-library
  `tomllib` (no extra dependency).
- **[Proposed]** `requirements.txt` holds minimum versions of direct
  dependencies; `requirements-lock.txt` pins the exact resolved environment.
- **[Proposed]** Downloaded market data is git-ignored; synthetic data is
  committed.

### Resolved versions (from `requirements-lock.txt`)

numpy 2.4.6, pandas 3.1.1, scipy 1.17.1, plotly 7.2.0, streamlit 1.67.0,
yfinance 1.8.0, notebook 7.6.5, pytest 9.2.0.

Note: pandas 3.x enables copy-on-write and a dedicated string dtype by
default; tutorials written for pandas 1.x/2.x may behave differently.

### Tests

`pytest`: 11 passed (environment smoke tests only — no financial logic yet).

### Issues encountered

- `pip install -e .` warned that `README.md` was missing because it was
  written after the install. Harmless; resolved once the README existed.

### Open decisions for later phases

| Phase | Decision | Proposed default |
|---|---|---|
| 1 | Rebalancing convention | Daily rebalanced to constant weights |
| 1 | Missing-data policy | Keep common trading dates only; report drops; never forward-fill returns |
| 2 | Historical VaR quantile convention | To be discussed |
| 2 | Include mean in parametric VaR? | To be discussed |
| 2 | Estimation window | 250 trading days, with 500 as a sensitivity check |

---

## 2026-11-27 — Phase 1: data pipeline and portfolio analytics

### Decisions

- **[Owner]** Daily rebalancing to constant target weights; positions fixed
  over the one-day horizon; transaction costs ignored. Buy-and-hold is
  implemented for comparison only.
- **[Owner]** Missing data: common trading dates only, every drop reported,
  no forward-filling. Returns computed after alignment.
- **[Owner]** Autonomous execution mode adopted.
- **[Mentor]** Git identity set repository-locally (handle `lserpietri`,
  account email) so milestone commits can be made; can be changed to a GitHub
  `noreply` address before publication.
- **[Mentor]** Inputs are validated and never silently corrected (weights are
  not re-normalised; 99 is rejected as a confidence level).
- **[Mentor]** Cache by default (reproducibility); `--refresh` to re-download.
  Each cache file has a JSON sidecar recording source, field, request and
  UTC download time.
- **[Mentor]** Incomplete-session rule: a bar dated "today" in New York is
  dropped unless downloaded after 18:00 ET (see Issues).
- **[Mentor]** Large moves (> 10%) and stale runs (>= 3 identical prices) are
  flagged, never removed.
- **[Mentor]** Synthetic data: i.i.d. Gaussian log returns with illustrative
  (not estimated) parameters, fixed seed, labelled in the file name, file
  header, `MarketData.is_synthetic` and `MarketData.source`.
- **[Mentor]** Notebooks committed without outputs (embedded chart data would
  redistribute Yahoo-derived series); enforced by a test.

### Issues encountered

1. **Intraday bar stored as a close.** The first download ran at 13:26 New
   York time on 2026-11-27 (half-day session after Thanksgiving). For an
   open-ended request, the provider returns the current price as that day's
   close; had the session still been open, an intraday price would have
   entered a close-to-close series. Fixed with `drop_incomplete_session`
   (conservative: on half-days a valid close may be dropped until 18:00 ET).
   Tested, including the UTC/New York date rollover.
2. **Suspicious IEF stale run** (2020-09-21 to 2020-09-23, identical adjusted
   closes). Likely a provider issue; cannot be verified with the current free
   source. Disclosed, kept (2 of 2,992 returns).
3. **GLD −10.3% on 2026-01-30** flagged by the > 10% rule; cross-checked
   against news coverage of the January 2026 precious-metals sell-off. Kept.
4. pandas 3 changed `DataFrame.stack` to keep missing values; the large-move
   filter was written to be correct under both behaviours.

### Results (real data, 2015-01-02 to 2026-11-25, 2,992 daily returns)

| | SPY | IEF | VGK | GLD | EEM | Portfolio |
|---|---:|---:|---:|---:|---:|---:|
| Annualised volatility | 17.6% | 6.5% | 18.7% | 16.5% | 21.3% | 11.6% |
| Skewness | −0.30 | 0.15 | −0.94 | −0.46 | −0.44 | −0.40 |
| Excess kurtosis | 13.8 | 3.0 | 13.6 | 6.2 | 7.0 | 12.5 |
| Worst day | −10.9% | −2.5% | −11.8% | −10.3% | −12.5% | −6.9% |

- Diversification: portfolio volatility 11.57% vs 15.27% weighted average of
  asset volatilities (diversification ratio 1.32).
- Maximum drawdown 22.1% (peak 2021-12-27, trough 2022-10-14, recovered
  2024-02-07): the 2022 episode in which equities and Treasuries fell together.
- SPY–IEF correlation by calendar year: −0.35 to −0.51 over 2015–2020, then
  −0.09 (2021), +0.19 (2022), between −0.09 and +0.18 in 2023–2026.
- Days beyond 4 standard deviations: 0.57% observed vs 0.0063% under normality.
- Buy-and-hold drift: SPY weight grows from 40% to 60%; annualised volatility
  12.5% vs 11.6% under daily rebalancing.
- Verified identity: sample variance of the portfolio series equals
  w'Sw to 11 significant figures.

### Tests

`pytest`: **101 passed** (config validation, returns, cleaning/alignment,
cache, mocked downloads, incomplete-session rule, portfolio analytics with
hand-computed examples, synthetic data, notebook hygiene). No test uses the
network.

### Limitations

- Single free data source; no independent price verification.
- Annualisation by sqrt(252) assumes i.i.d. returns, contradicted by the
  observed volatility clustering.
- Full-sample covariance and correlation hide regime changes (see stock–bond
  correlation).

### Open decisions for Phase 2

| Decision | Recommendation |
|---|---|
| Historical VaR quantile convention | Order statistic matching VaR = inf{l : F_n(l) >= alpha} |
| Historical ES estimator | Tail-integral definition, (1/(1-alpha)) * integral of the empirical quantile |
| Mean in parametric VaR | Zero mean (primary); with-mean as sensitivity |
| Estimation window | 250 days (primary); 500 days as sensitivity |

---

## 2026-11-28 — Phase 2: Value at Risk and Expected Shortfall

### Decisions (all four recommendations accepted by the owner)

- **[Owner]** Historical VaR = order statistic L_(k), k = ceil(m * alpha)
  (exactly inf{l : F_m(l) >= alpha}; no interpolation).
- **[Owner]** Historical ES = tail integral of the empirical quantile function,
  [(k - m*alpha) L_(k) + sum_{j>k} L_(j)] / (m(1 - alpha)).
- **[Owner]** Parametric Gaussian VaR/ES with zero mean as primary; with-mean
  as sensitivity. sigma is the sample standard deviation (ddof = 1).
- **[Owner]** Estimation window 250 trading days (primary), 500 (sensitivity).
- **[Mentor]** Minimum sample m(1 - alpha) >= 1 (20 / 40 / 100 days at
  95 / 97.5 / 99%); below this the estimator is rejected, not returned.
- **[Mentor]** Added a distribution-free order-statistic confidence interval
  for historical VaR to quantify estimation error.
- **[Mentor]** USD figures = VaR% x current portfolio value (start of horizon).

### Independent verification

- Historical VaR equals `numpy.quantile(..., method="inverted_cdf")` exactly.
- Historical ES matches direct numerical integration of the empirical
  quantile function; hand-computed ladder examples (e.g. 0.0992 at 97.5%).
- Gaussian ES matches numerical integration of Phi^{-1}; z-values and
  ES_0.975 = 2.3378 match standard tables.
- Order-statistic interval coverage checked by simulation (> 86% observed for
  a nominal 90% interval, 400 replications).

### Results (portfolio value USD 1,000,000; data to 2026-11-25)

| One-day | Hist. VaR | Gauss. VaR | Hist. ES | Gauss. ES |
|---|---:|---:|---:|---:|
| 250d, 95% | 1.34% ($13.4k) | 1.31% | 1.81% | 1.64% |
| 250d, 97.5% | 1.54% | 1.56% | 2.15% ($21.5k) | 1.86% |
| 250d, 99% | 2.46% ($24.6k) | 1.85% ($18.5k) | 2.48% | 2.12% |
| Full sample, 95% | 1.06% | 1.20% | 1.70% | 1.50% |
| Full sample, 99% | 1.98% | 1.70% | 2.96% | 1.94% |

- Fat-tail crossover: on the full sample Gaussian VaR is *higher* than
  historical at 95% but *lower* at 99%; Gaussian ES at 99% is 34% below
  historical.
- 250-day 99% historical VaR rests on 2.5 tail observations; the three
  largest losses in the window are almost equal (2.46–2.48%), so ES99 ≈ VaR99.
  The 90% distribution-free interval for the true 99% VaR has no finite upper
  bound with 250 days.
- The zero-mean assumption raises Gaussian VaR by about 0.015 percentage
  points (250d) — immaterial but conservative.

### Tests

`pytest`: **134 passed** (32 new VaR/ES tests).

### Limitations

- Historical simulation assumes the last m days are representative and
  i.i.d.; it reacts to new regimes only as they enter the window.
- Gaussian model ignores fat tails and skewness documented in Phase 1.
- Both use equal weights on all window observations (no volatility scaling).

### Phase 3 choices (made without escalation, as natural consequences of Phase 2)

- Backtest window = estimation window (250 days, 500 as sensitivity).
- Models backtested: historical and Gaussian (zero mean), at 95 / 97.5 / 99%.
- Test significance level 5% (configured).

---

## 2026-11-28 — Phase 3: out-of-sample backtesting and model validation

### Decisions

- **[Mentor]** Backtest window = estimation window (250 days; 500 sensitivity),
  following the owner's Phase 2 decision.
- **[Mentor]** Forecasts call the *same* VaR functions as spot risk, so the
  backtested estimator is the reported estimator.
- **[Mentor]** Exception = realised loss strictly greater than forecast VaR.
- **[Mentor]** Tests: Kupiec POF (chi2, 1 df), Christoffersen independence
  (chi2, 1 df), conditional coverage (sum, chi2, 2 df), 5% significance.
  0 log 0 = 0 via `scipy.special.xlogy` for zero / all exceptions and empty
  transition counts.
- **[Mentor]** Basel traffic light derived from the binomial CDF (95% and
  99.99% thresholds), verified to reproduce green 0–4 / yellow 5–9 / red 10+.

### Look-ahead safeguards (tested)

- Forecast at position t uses positions t-W..t-1 only; first forecast date is
  the (W+1)-th return.
- Perturbing R_t and all later returns leaves every forecast up to and
  including t unchanged.

### Results (2,742 forecasts, 2015-12-31 to 2026-11-25, 250-day window)

| Model | alpha | Expected | Observed | Kupiec p | Christoffersen p |
|---|---|---:|---:|---:|---:|
| Historical | 95% | 137.1 | 146 | 0.44 | 0.14 |
| Historical | 97.5% | 68.6 | 85 | 0.052 | 0.0003 |
| Historical | 99% | 27.4 | 32 | 0.39 | 0.0004 |
| Gaussian (zero mean) | 95% | 137.1 | 136 | 0.92 | 0.023 |
| Gaussian (zero mean) | 97.5% | 68.6 | 91 | 0.009 | 0.0008 |
| Gaussian (zero mean) | 99% | 27.4 | 60 | < 0.0001 | 0.002 |

- Gaussian 99% VaR: coverage decisively rejected (2.19% exception rate); red
  zone on 21.7% of days; up to 15 exceptions in 250 days (Sept 2022).
- Historical 99% VaR: coverage not rejected, but exceptions cluster (7 in
  2020, 9 in 2022); yellow zone on 23.1% of days, never red.
- Largest breach: 2020-03-12, loss 6.91% vs historical VaR 2.38% / Gaussian
  VaR 1.59%.
- 500-day window: historical 99% coverage rejected (37 vs 24.9, p = 0.023):
  slower adaptation worsens performance.

### Tests

`pytest`: **157 passed** (22 new backtesting tests incl. hand-computed
likelihoods, edge cases and a simulated correct-model check).

### Limitations

- Asymptotic chi2 approximations are rough with few exceptions; no exact or
  bootstrap p-values yet.
- Christoffersen test only detects first-order (day-to-day) clustering.
- Overlapping rolling windows make yearly counts dependent.
- Candidate remediation (not implemented): volatility-scaled / filtered
  historical simulation, EWMA volatility.
