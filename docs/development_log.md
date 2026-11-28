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

---

## 2026-11-28 — Phase 4: stress testing and dashboard

### Decisions

- **[Owner]** Accepted the recommended design: (1) rate shocks reach IEF only
  through a duration–convexity mapping with the issuer's published, dated
  figures; (2) hypothetical scenarios are transparent, adjustable,
  instantaneous shock vectors labelled as assumptions; (3) historical
  scenarios replay fixed windows on today's weights with static positions,
  reporting compounded asset returns, portfolio loss and the worst drawdown
  inside the window; (4) four Streamlit pages with a synthetic-data banner;
  macro page deferred to Phase 5.
- **[Mentor]** Convexity units: iShares displays 0.56; interpreted as the
  market convention $C/100$, so $C = 56$. Verified rather than assumed: a
  bullet bond with the fund's average maturity, coupon and yield has modified
  duration 6.79 (matches the published 6.79) and convexity 54.9.
- **[Mentor]** Event windows taken from close to close; start dates that are
  not trading days snap to the previous close. Dates sourced (see
  `docs/data_sources.md`) and confirmed in our SPY series.
- **[Mentor]** Default hypothetical shock sizes (−20% equities, +100 bp,
  +150 bp with equities −10% and gold +10%, gold −20%, combined) are
  round, illustrative assumptions, not calibrated. The inflation scenario's
  gold direction is flagged as uncertain (GLD returned −0.8% in 2022).
- **[Mentor]** Historical scenarios disabled on synthetic data.
- **[Mentor]** Dashboard: all computation in `dashboard/analysis.py` (no
  Streamlit), rendering in `dashboard/views.py`; nothing is downloaded unless
  the user presses *Download latest prices*. Charts use a colour palette
  validated for colour-vision deficiency; every chart has a title, axis
  titles with units and a source line, enforced by `plotting.style`.

### Results (USD 1,000,000; data to 2026-11-25)

| Scenario | Portfolio return | P&L (USD) |
|---|---:|---:|
| Equity sell-off (−20%) | −13.00% | −130,000 |
| Rates +100 bp (IEF −6.51%) | −1.63% | −16,275 |
| Inflation shock | −7.89% | −78,888 |
| Gold sell-off (−20%) | −2.00% | −20,000 |
| Combined: equity, rates and gold | −16.63% | −166,275 |
| COVID-19 crash, 2020-02-19 to 2020-03-23 (23 days) | −20.77% | −207,731 |
| 2022 tightening, 2022-01-03 to 2022-10-12 (195 days) | −22.04% | −220,399 |
| March 2023 banking turmoil, 2023-03-08 to 2023-03-17 (7 days) | +0.29% | +2,917 |

- COVID: IEF +6.4% offset part of the equity losses (SPY −33.7%, VGK −36.3%,
  EEM −30.8%). 2022: stocks and bonds fell together (IEF −15.4%). March
  2023: IEF +4.5% and GLD +9.0% more than offset equity losses.
- Duration mapping vs history: with the observed change in the 10-year yield,
  today's D and C predict IEF +5.65% / −13.99% / +4.04% against observed
  +6.38% / −15.38% / +4.51% in the three windows (today's D understates,
  consistent with a higher empirical sensitivity in those years: rolling
  250-day estimates ranged from about 6.8 to 7.8).
- Stress vs VaR: √T × the one-day 99% historical VaR estimated before each
  window was 7.1% for COVID (realised loss 20.8%, about 3×) and 21.1% for 2022
  (realised 22.0%).

### Tests

`pytest`: **230 passed** (38 stress tests: hand-checked scenario arithmetic,
duration/convexity against closed forms, finite differences and exact
repricing, historical replay against the buy-and-hold engine, configuration
validation; 15 plotting tests; 20 dashboard tests incl. headless Streamlit
runs of every page on synthetic data and of the entry point on the cached
real data). Notebook 04 executed end to end without errors.

### Issues encountered

- Streamlit's development server did not reload edited helper modules; the
  server is restarted after changes to `dashboard/` or `risk_engine/`.
- Missing values rendered as "None" in `st.dataframe`; fixed with the
  `placeholder` argument.
- Chart legends overlapped titles or axis titles; legends are now pinned to
  the bottom of each figure.
- My first notebook draft claimed empirical duration was highest in the
  low-yield years; the computed rolling estimates showed the opposite
  (highest in 2022–23). The text was corrected to match the numbers.

### Limitations

- Hypothetical shock sizes are judgement. Historical scenarios replay one
  path each. Static positions ignore management action.
- Parallel-shift rate mapping only; ignores curve twists, carry and the
  change in duration as yields move. Published duration must be refreshed.
- No reverse stress test (which scenario produces a given loss?) yet.

---

## 2026-11-28 — Phase 5: Monte Carlo VaR, fat tails, risk attribution and CPI release days

### Decisions

- **[Owner]** Accepted: (1) Gaussian Monte Carlo (Cholesky, 100,000 draws,
  fixed seed, standard errors, convergence to closed forms) plus a
  multivariate Student-t with nu by maximum likelihood, both backtested;
  (2) Euler attribution for volatility, Gaussian/t VaR and ES (closed forms)
  and historical ES (tail-scenario average); (3) CPI release days vs other
  days with public BLS dates and no consensus; nowcast surprise only if a
  public archive could be confirmed.
- **[Mentor]** nu estimated with location 0 and covariance fixed at the
  sample covariance (profile likelihood), bounded to [2.1, 500].
- **[Mentor]** Monte Carlo standard error by batch means (20 batches).
  Guard added after the first convergence run: each batch must contain at
  least 10 tail draws (20,000 simulations at 99%), because with 100-draw
  batches the standard error was unreliable (an estimate 3 standard errors
  from the closed form at 2,000 simulations).
- **[Mentor]** Student-t backtested only for daily-rebalanced weights
  (its forecasts use constant weights).
- **[Mentor]** CPI: release dates taken from BLS archive file names and
  spot-checked against three embargo lines; Good Friday releases (2017,
  2020) rolled to the next trading day rather than dropped; exploratory
  split at 2021-01-01; month-matched placebo test added because volatility
  clustering invalidates the independence behind the standard tests.
- **[Mentor]** Cleveland Fed nowcast surprise not used: no documented public
  archive of historical nowcasts found (the accepted design made it
  conditional on that).

### Verification

- Student-t ES closed form equals numerical integration of the t quantile
  function (relative error < 1e-8); nu -> infinity recovers the Gaussian.
- Profile log-likelihood equals `scipy.stats.multivariate_t` to 1e-10;
  simulated nu = 4 and 8 recovered within 15%.
- Monte Carlo vs closed form over 300 independent seeds: Gaussian 95% VaR
  mean error z = +0.71, estimated SE 5.23e-5 vs actual error s.d. 5.27e-5;
  Student-t 99% z = +0.13, SE 1.58e-4 vs 1.64e-4. No bias; calibrated SEs.
- Euler contributions reconcile to 1e-17 and match finite differences.

### Results (data to 2026-11-25)

- Estimation-window nu = 5.9 (full sample 4.6). 99% one-day VaR: Gaussian
  1.85%, Student-t 2.05%; 97.5% ES: Gaussian 1.86%, Student-t 2.12%,
  historical 2.15%.
- Backtest at 99% (2,742 days; 27.4 expected): historical 32, Gaussian 60,
  Student-t 47 (Kupiec p = 0.0006, Christoffersen p = 0.009), Monte Carlo
  Gaussian 59, Monte Carlo t 45. At 97.5% the t is no better than the
  Gaussian (92 vs 91). Fat tails help at 99%, but time-varying volatility is
  the main failure.
- Attribution, last 250 days (share of volatility / of historical ES 97.5%):
  SPY 43% / 45%, IEF 4% / 2%, VGK 18% / 17%, GLD 15% / 14%, EEM 20% / 23%,
  against capital 40/25/15/10/10. Full sample: IEF 0.9% of volatility and
  -0.8% of historical ES. Rolling: IEF's share was negative in most years to
  2020 and 8-11% in 2023-24.
- CPI release days (142): IEF mean |R| 1.28x other days (Welch p = 0.004,
  Brown-Forsythe p < 0.001, placebo p = 0.0005), driven by 2021-2026 (1.37x,
  placebo p = 0.0005) not 2015-2020 (1.15x, placebo p = 0.08). Portfolio,
  SPY and VGK about 1.2-1.3x from 2021 only (placebo p 0.006-0.03); gold and
  EEM no difference.

### Tests

`pytest`: **308 passed** (34 Monte Carlo / Student-t, 16 attribution, 15
macro, plus new plotting and dashboard tests including both new pages on the
cached real data). Notebooks 05 and 06 executed end to end without errors.

### Issues encountered

- Command-line requests to BLS and FRED hung (likely bot protection); the
  public archive page was read in a browser instead.
- A perfectly collinear covariance matrix passed `numpy.linalg.cholesky`
  through rounding; an explicit eigenvalue check now rejects it.
- Notebook 05 wording initially overstated the convergence ("error halves");
  ratios scatter around 2 and the text now says so.

### Limitations

- Constant-parameter models on a 250-day window cannot capture volatility
  clustering; EWMA/GARCH-filtered models are the natural next extension.
- Euler contributions are local; historical ES contributions rest on about
  six tail days.
- CPI study: no surprise measure, dependence and multiple testing,
  confounding news; exploratory association only.

---

## 2026-11-28 — Phase 6: research report and release preparation

### Decisions

- **[Owner]** Accepted: (1) a Markdown research report in `reports/` with
  static figures of computed results and only verified references; (2) no
  public deployment with live Yahoo data — screenshots and local
  instructions instead, plus an optional synthetic-only public mode;
  (3) publication only with explicit approval at the time, after rewriting
  the commit email to a GitHub no-reply address supplied by the owner.
- **[Mentor]** Reference verification: ten references confirmed against
  publisher / index pages. Kupiec (1995) is cited as the verified Federal
  Reserve working paper because the often-quoted *Journal of Derivatives*
  version could not be confirmed; Tasche (1999) could not be located and was
  dropped; Tasche (2008) is cited as arXiv:0708.2542; Jorion (2007) was not
  needed.
- **[Mentor]** Static figures via Kaleido (optional `requirements-report.txt`,
  uses the local Chrome). Screenshots captured with a headless Chrome driven
  through the DevTools protocol in light mode, after headless command-line
  screenshots captured pages mid-render.
- **[Mentor]** Every number quoted in the report is generated into
  `reports/key_results.json` by `reports/build_report_assets.py`; tests check
  that the report's stress P&Ls, backtest counts and headline figures match it.
- **[Mentor]** Public-demo switch `RISK_ENGINE_SYNTHETIC_ONLY` (environment or
  Streamlit secrets) removes the real-data option and the download button;
  tested.
- **[Mentor]** Backtest chart: a distinct marker shape per model, so
  overlapping exceptions stay readable and are not distinguished by colour
  alone.

### Tests

`pytest`: **315 passed** (6 report consistency tests and the public-demo
test added). The report assets were rebuilt from the cached data and every
figure was inspected.

### Not done (awaiting the owner)

Publication (remote, push, deployment), licence choice, commit-email
rewrite, author name on the report.

---

## 2026-11-28 — Release preparation

### Decisions (owner)

- Licence **MIT**; repository to be **public**; keep the existing commit
  author address (no history rewrite); no personal name on the report.
- The MIT copyright line uses the handle already shown as the commit author.

### Checks

- Audit of tracked files: no absolute local paths, e-mail addresses or
  secrets; no downloaded market data (only the synthetic series and the
  public-domain CPI release dates); notebooks without outputs.
- The GitHub CLI is not installed, so the empty GitHub repository is created
  by the owner in the browser; adding the remote and pushing wait for the
  owner's explicit go-ahead.
