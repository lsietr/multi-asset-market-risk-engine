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
