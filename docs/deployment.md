# Running, Sharing and Deploying

*Status: Phase 6. Nothing has been published: there is no Git remote and no
deployment. Publication happens only with the owner's explicit approval.*

## 1. Run locally (the primary way to use the engine)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt   # exact versions (or requirements.txt for minimums)
pip install -e .
python -m risk_engine.data             # download and cache Yahoo Finance prices (local only)
pytest
streamlit run app.py
```

Optional, for the report's static figures and screenshots (needs a local
Chrome): `pip install -r requirements-report.txt`, then
`python reports/build_report_assets.py` and, with the dashboard running,
`python reports/capture_screenshots.py`.

## 2. Why the real-data dashboard is not deployed publicly

Prices come from Yahoo Finance through the unofficial `yfinance` library,
and Yahoo's terms indicate personal use. A public web app that downloads
those prices and displays them (charts of prices, returns and P&L, the
data-quality table) would redistribute them. The repository therefore
commits no downloaded data, notebooks are committed without outputs, and the
shared material is limited to results computed by the engine (the report's
figures and statistics, and screenshots of the local dashboard).

## 3. Optional public demo on synthetic data

The app has a public-demo mode in which real data can be neither downloaded
nor displayed:

```bash
RISK_ENGINE_SYNTHETIC_ONLY=true streamlit run app.py
```

In this mode the sidebar offers no real-data choice and no download button,
every page carries the SYNTHETIC banner, every chart's source line says
"SYNTHETIC DATA", and the historical-scenario and CPI analyses are disabled.
The switch is also read from Streamlit secrets under the same name. An
automated test (`tests/test_dashboard.py::test_public_demo_mode_never_offers_real_data`)
enforces this behaviour.

Outline for Streamlit Community Cloud (**only after publication is
approved**; check the platform's current documentation first):

1. Push the repository to GitHub (see Section 4 first).
2. Create an app pointing at `app.py` on the main branch, Python 3.11.
3. The engine lives in `src/`, so the deployment must install the package
   itself as well as `requirements.txt` (for example a final `.` line in the
   requirements file used for deployment).
4. Add the secret `RISK_ENGINE_SYNTHETIC_ONLY = "true"`.
5. Open the app and confirm the SYNTHETIC banner and the absence of the
   download button before sharing the link.

## 4. Pre-publication checklist (owner decisions marked)

- [ ] **Owner:** approve publication and choose the repository visibility.
- [ ] **Owner:** choose a licence (none is included yet; without one, others
      may view but not reuse the code).
- [ ] **Owner:** provide the GitHub no-reply address. Commits currently use
      the address in the repository-local Git configuration; before the first
      push the history should be rewritten to the no-reply address (this
      changes every commit hash, so the `v0.x` tags must be re-created).
- [ ] `git ls-files data/raw data/processed` lists only `.gitkeep` files.
- [ ] `pytest` passes, including the hygiene test that notebooks have no
      outputs.
- [ ] No secrets or credentials in the repository (`.env`,
      `.streamlit/secrets.toml` and key files are git-ignored).
- [ ] Add your name to the research report if you want it attributed.
