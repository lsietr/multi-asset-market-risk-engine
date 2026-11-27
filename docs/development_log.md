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
