"""Streamlit dashboard for the Multi-Asset Portfolio Market Risk Engine.

Run from the project root with the virtual environment active:

    streamlit run app.py

Data: real prices are read from the local cache in ``data/raw`` (created by
``python -m risk_engine.data``). Nothing is downloaded unless you press the
download button. Synthetic data are only used when selected in the sidebar,
and every page then carries a SYNTHETIC banner.

Environment switches
--------------------
RISK_ENGINE_DEFAULT_SOURCE=synthetic  start on synthetic data (used by the
    automated dashboard tests, which must not depend on downloaded files).
RISK_ENGINE_SYNTHETIC_ONLY=true       public-demo mode: real market data can
    be neither downloaded nor displayed; only labelled synthetic data are
    offered. Use this for any public deployment, because Yahoo Finance data
    are for personal use and must not be redistributed (docs/deployment.md).
    Also read from Streamlit secrets under the same name.
"""

from __future__ import annotations

import os

import streamlit as st

from dashboard import views
from dashboard.analysis import DashboardInputs, run_analysis, validate_inputs
from risk_engine.config import PROJECT_ROOT, VALID_REBALANCING, load_config
from risk_engine.data import MarketData, cache_path, load_market_data
from risk_engine.exceptions import RiskEngineError
from risk_engine.stress import load_stress_config
from risk_engine.synthetic import synthetic_market_data

REAL, SYNTHETIC = "Real market data (Yahoo Finance)", "Synthetic data (labelled demonstration)"
LEVEL_CHOICES = [0.90, 0.95, 0.975, 0.99, 0.995]

st.set_page_config(page_title="Market Risk Engine", page_icon=":material/monitoring:", layout="wide")


@st.cache_resource
def config() -> dict:
    return load_config()


@st.cache_resource
def stress_config() -> dict:
    return load_stress_config(config())


def real_cache_exists() -> bool:
    cfg = config()
    path = cache_path(PROJECT_ROOT / cfg["data"]["cache_dir"], list(cfg["portfolio"]["weights"].index),
                      cfg["data"]["start_date"], cfg["data"]["end_date"])
    return path.is_file()


@st.cache_resource(show_spinner="Loading market data…", max_entries=2)
def market_data(source: str) -> MarketData:
    if source == SYNTHETIC:
        return synthetic_market_data(seed=config()["synthetic"]["random_seed"])
    return load_market_data(config())   # reads the local cache; never downloads here (checked by caller)


@st.cache_resource(show_spinner="Computing risk measures…", max_entries=16)
def analysis(source: str, inputs: DashboardInputs):
    cfg = config()
    return run_analysis(
        market_data(source), inputs,
        asset_names=cfg["portfolio"]["asset_names"], asset_classes=cfg["portfolio"]["asset_classes"],
        stress_config=stress_config(),
        significance=cfg.get("backtest", {}).get("test_significance_level", 0.05),
        mc_settings=cfg.get("monte_carlo", {}),
        macro_settings={**cfg.get("macro", {}),
                        "cpi_release_dates_path": PROJECT_ROOT / cfg["macro"]["cpi_release_dates"]}
        if "macro" in cfg else None,
    )


TRUE_VALUES = ("1", "true", "yes", "on")


def synthetic_only() -> bool:
    """Public-demo mode: environment variable first, then Streamlit secrets."""
    flag = os.environ.get("RISK_ENGINE_SYNTHETIC_ONLY", "")
    if not flag:
        try:
            flag = str(st.secrets.get("RISK_ENGINE_SYNTHETIC_ONLY", ""))
        except Exception:   # no secrets file: not configured
            flag = ""
    return flag.strip().lower() in TRUE_VALUES


def sidebar() -> tuple[str, DashboardInputs | None, list[str]]:
    cfg = config()
    port, risk = cfg["portfolio"], cfg["risk"]
    st.sidebar.header("Inputs")
    if synthetic_only():
        source = SYNTHETIC
        st.sidebar.info("Public demo: **synthetic data only**. Real market data are available when you run the "
                        "engine locally (see the README).", icon=":material/science:")
    else:
        default_source = SYNTHETIC if os.environ.get("RISK_ENGINE_DEFAULT_SOURCE") == "synthetic" else REAL
        source = st.sidebar.radio("Data", [REAL, SYNTHETIC], index=[REAL, SYNTHETIC].index(default_source),
                                  key="source")
    value = st.sidebar.number_input("Portfolio value (USD)", min_value=1.0, value=float(port["initial_value_usd"]),
                                    step=50_000.0, format="%.0f", key="value")
    st.sidebar.markdown("**Weights (% of value)**")
    weights = {}
    for t, w in port["weights"].items():
        weights[t] = st.sidebar.number_input(f"{t} · {port['asset_names'][t]}", min_value=0.0, max_value=100.0,
                                             value=round(100 * w, 4), step=1.0, format="%.1f", key=f"w_{t}")
    total = sum(weights.values())
    (st.sidebar.success if abs(total - 100) < 1e-4 else st.sidebar.error)(f"Total {total:.1f}% (must be 100%)")
    levels = st.sidebar.multiselect("Confidence levels", LEVEL_CHOICES, default=risk["confidence_levels"],
                                    format_func=views.lv, key="levels")
    est = st.sidebar.number_input("Estimation window (trading days)", min_value=20, max_value=2500,
                                  value=int(risk["estimation_window_days"]), step=10, key="est_window")
    bt = st.sidebar.number_input("Backtest window (trading days)", min_value=20, max_value=2500,
                                 value=int(cfg.get("backtest", {}).get("rolling_window_days", 250)), step=10,
                                 key="bt_window")
    rebal = st.sidebar.radio("Rebalancing", VALID_REBALANCING, index=VALID_REBALANCING.index(port["rebalancing"]),
                             format_func=views.REBALANCING_LABEL.get, key="rebalancing")
    inputs, errors = validate_inputs(weights, value, levels, est, bt, rebal)

    st.sidebar.divider()
    if source == REAL:
        if st.sidebar.button("Download latest prices", help="Fetches adjusted closes from Yahoo Finance "
                             "and replaces the local cache."):
            with st.spinner("Downloading from Yahoo Finance…"):
                try:
                    load_market_data(config(), refresh=True)
                except RiskEngineError as exc:
                    st.sidebar.error(f"Download failed: {exc}")
                else:
                    market_data.clear()
                    analysis.clear()
                    st.rerun()
    st.sidebar.caption("Educational risk engine; not investment advice and not a regulatory capital model.")
    return source, inputs, errors


def main() -> None:
    source, inputs, errors = sidebar()
    if synthetic_only() and source != SYNTHETIC:          # defence in depth
        st.error("Real market data are disabled in this deployment.")
        st.stop()
    if source == REAL and not real_cache_exists():
        st.title("Multi-Asset Portfolio Market Risk Engine")
        st.info("No cached market data yet. Press **Download latest prices** in the sidebar to fetch adjusted "
                "closes from Yahoo Finance (stored locally, never committed), or choose synthetic data.")
        st.stop()
    if errors:
        st.title("Multi-Asset Portfolio Market Risk Engine")
        st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.stop()
    try:
        a = analysis(source, inputs)
    except RiskEngineError as exc:
        st.title("Multi-Asset Portfolio Market Risk Engine")
        st.error(f"The engine could not compute results for these inputs: {exc}")
        st.stop()

    theme = getattr(st.context, "theme", None)
    mode = "dark" if theme is not None and theme.type == "dark" else "light"
    names = config()["portfolio"]["asset_names"]
    rates = stress_config()["rate_sensitivities"]
    pages = [
        st.Page(lambda: views.overview(a, mode), title="Executive overview", icon=":material/dashboard:",
                url_path="overview", default=True),
        st.Page(lambda: views.risk_analytics(a, mode), title="Risk analytics", icon=":material/query_stats:",
                url_path="risk"),
        st.Page(lambda: views.backtesting(a, mode), title="Backtesting", icon=":material/fact_check:",
                url_path="backtesting"),
        st.Page(lambda: views.stress_testing(a, mode, asset_names=names, rate_sensitivities=rates),
                title="Stress testing", icon=":material/bolt:", url_path="stress"),
        st.Page(lambda: views.risk_attribution(a, mode, asset_names=names), title="Risk attribution",
                icon=":material/donut_small:", url_path="attribution"),
        st.Page(lambda: views.cpi_releases(a, mode), title="Macro: CPI releases", icon=":material/event:",
                url_path="macro"),
    ]
    st.navigation(pages, position="top").run()


main()
