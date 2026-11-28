"""Streamlit page renderers. Every number shown comes from an :class:`Analysis`."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.analysis import ROLLING_VOL_WINDOW, Analysis, custom_scenario
from risk_engine import plotting as pl
from risk_engine.plotting import format_level as lv
from risk_engine.stress import run_hypothetical

PCT = "{:.2%}"
USD = "${:,.0f}"
REBALANCING_LABEL = {"daily_rebalanced": "rebalanced daily", "buy_and_hold": "buy-and-hold"}


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def table(df: pd.DataFrame, formats: Mapping[str, str] | str | None = None, *, hide_index: bool = False) -> None:
    st.dataframe(df.style.format(formats, na_rep="–") if formats else df, width="stretch", hide_index=hide_index,
                 placeholder="–")


def data_banner(a: Analysis) -> None:
    """Prominent synthetic-data warning, or the provenance of the real data."""
    if a.market.is_synthetic:
        st.warning(
            "**SYNTHETIC DATA.** Every figure on this page is computed from simulated prices, "
            "not market observations. Choose *Real market data* in the sidebar for actual results.",
            icon=":material/warning:",
        )
    else:
        meta = a.market.metadata
        when = meta.get("downloaded_at_utc", "unknown time")
        st.caption(f"{a.source}. Prices downloaded {when}"
                   f"{' (read from the local cache)' if meta.get('loaded_from_cache') else ''}.")


def headline_level(a: Analysis) -> float:
    return max(a.inputs.confidence_levels)


def window_caption(a: Analysis) -> str:
    t = a.risk_table.attrs
    return (f"Estimation window: last {t['n_obs']} trading days, {t['window_start']:%d %b %Y} to "
            f"{t['window_end']:%d %b %Y}. One-day horizon; losses are positive.")


# ---------------------------------------------------------------------------
# Executive overview
# ---------------------------------------------------------------------------

def overview(a: Analysis, mode: str) -> None:
    data_banner(a)
    st.title("Executive overview")
    V, lvl = a.inputs.portfolio_value, headline_level(a)
    hist = a.risk_table.loc[("Historical", lvl)]
    gauss = a.risk_table.loc[("Gaussian (zero mean)", lvl)]
    st.caption(window_caption(a))

    def pct_of_value(x: float) -> dict:
        return dict(delta=f"{x:.2%} of value", delta_color="off", delta_arrow="off")

    c = st.columns(4)
    c[0].metric("Portfolio value", pl.format_usd(V), delta="USD, from the sidebar", delta_color="off", delta_arrow="off")
    c[1].metric(f"VaR {lv(lvl)}, historical", pl.format_usd(hist.var_usd), **pct_of_value(hist.var_pct),
                help=f"One-day loss exceeded on about one day in {1 / (1 - lvl):.0f}, if the last "
                     f"{a.inputs.estimation_window} days are representative.")
    c[2].metric(f"ES {lv(lvl)}, historical", pl.format_usd(hist.es_usd), **pct_of_value(hist.es_pct),
                help="Average one-day loss on the days beyond VaR.")
    c[3].metric(f"VaR {lv(lvl)}, Gaussian", pl.format_usd(gauss.var_usd), **pct_of_value(gauss.var_pct),
                help="Zero-mean normal model with the window's sample volatility.")

    c = st.columns(4)
    s = a.summary.iloc[0]
    c[0].metric("Annualised volatility", f"{s.ann_volatility:.1%}", delta="full sample", delta_color="off",
                delta_arrow="off", help=f"{int(s.observations)} daily returns, square-root-of-time scaling.")
    md = a.max_drawdown
    c[1].metric("Maximum drawdown", f"{md.depth:.1%}",
                delta=f"{md.peak_date:%b %Y} to {md.trough_date:%b %Y}" if md.peak_date else "",
                delta_color="off", delta_arrow="off")
    bt = a.backtest.loc[("Historical", lvl)]
    c[2].metric(f"Backtest exceptions, VaR {lv(lvl)}", f"{int(bt.observed)}",
                delta=f"{bt.expected:.1f} expected in {int(bt.days)} days", delta_color="off", delta_arrow="off",
                help=f"Historical model. Kupiec p = {bt.kupiec_p:.3f}, Christoffersen p = {bt.christoffersen_p:.4f}.")
    worst = min(a.stress, key=lambda r: r.pnl_usd)
    c[3].metric("Worst stress scenario", pl.format_usd(worst.pnl_usd, True),
                delta=f"{worst.portfolio_return:+.1%} · {worst.name}", delta_color="off", delta_arrow="off")

    left, right = st.columns(2)
    with left:
        start = a.growth.index[0]
        chart(pl.portfolio_value_chart(
            a.growth, source=a.source, mode=mode,
            title=f"Growth of {pl.format_usd(V)} invested on {start:%d %b %Y}"))
        st.caption(f"Backtest of today's weights, {REBALANCING_LABEL[a.inputs.rebalancing]}; dividends "
                   "reinvested (adjusted closes); no costs or taxes.")
    with right:
        chart(pl.drawdown_chart(a.drawdown, source=a.source, mode=mode))

    left, right = st.columns([3, 2])
    with left:
        chart(pl.allocation_chart(a.exposures, source="Portfolio inputs (sidebar)", mode=mode))
    with right:
        st.subheader("Exposure by asset class")
        vol_share = a.attributions["Volatility"].table["pct_contribution"]
        risk_by_class = vol_share.groupby(a.exposures["asset_class"]).sum()
        classes = a.asset_class_exposure.rename(columns={"weight": "Weight", "exposure_usd": "Exposure (USD)"})
        classes["Share of volatility"] = risk_by_class.reindex(classes.index)
        table(classes.rename_axis("Asset class"),
              {"Weight": "{:.1%}", "Exposure (USD)": USD, "Share of volatility": "{:.1%}"})
        st.caption(f"Capital is not risk: share of portfolio volatility by Euler allocation over the last "
                   f"{a.inputs.estimation_window} days. See *Risk attribution*.")

    st.subheader("What the numbers say")
    gap = gauss.var_pct / hist.var_pct - 1
    lines = [
        f"On the last {a.inputs.estimation_window} days, the historical {lv(lvl)} one-day VaR is "
        f"**{pl.format_usd(hist.var_usd)}** ({hist.var_pct:.2%}); the Gaussian model gives "
        f"**{pl.format_usd(gauss.var_usd)}**, {abs(gap):.0%} {'lower' if gap < 0 else 'higher'}.",
        f"Out of sample, the historical model had **{int(bt.observed)}** exceptions against "
        f"{bt.expected:.1f} expected (Kupiec p = {bt.kupiec_p:.2f}; "
        f"{'coverage rejected' if bt.reject_coverage else 'coverage not rejected'} at 5%; "
        f"{'clustering detected' if bt.reject_independence else 'no clustering detected'}).",
        f"The worst scenario, *{worst.name}*, would cost **{pl.format_usd(-worst.pnl_usd)}** "
        f"({worst.loss_pct:.1%} of value).",
    ]
    st.markdown("\n".join(f"- {x}" for x in lines))

    with st.expander("Data quality and sources"):
        q = a.market.quality
        st.markdown(f"**{a.market.source}.** {q.n_clean_dates} common trading dates from "
                    f"{q.first_date:%d %b %Y} to {q.last_date:%d %b %Y}; {len(q.dropped_dates)} dates dropped "
                    "because a price was missing for at least one asset (no forward-filling).")
        table(q.summary_table())
        if not q.large_moves.empty:
            st.markdown("Daily moves above the large-move threshold are **flagged for verification, not removed**:")
            moves = q.large_moves.rename(columns={"date": "Date", "ticker": "Ticker", "simple_return": "Daily return"})
            table(moves, {"Daily return": "{:+.2%}", "Date": lambda d: f"{d:%d %b %Y}"}, hide_index=True)


# ---------------------------------------------------------------------------
# Risk analytics
# ---------------------------------------------------------------------------

RISK_COLUMNS = {"var_pct": "VaR (%)", "es_pct": "ES (%)", "var_usd": "VaR (USD)", "es_usd": "ES (USD)",
                "es_to_var": "ES / VaR"}
RISK_FORMATS = {"VaR (%)": PCT, "ES (%)": PCT, "VaR (USD)": USD, "ES (USD)": USD, "ES / VaR": "{:.2f}"}


def _risk_display(t: pd.DataFrame) -> pd.DataFrame:
    out = t.rename(columns=RISK_COLUMNS)
    out.attrs = {}   # window metadata is shown in the caption, not serialised with the table
    out.index = out.index.set_names(["Method", "Confidence"]).set_levels(
        [lv(x) for x in out.index.levels[1]], level=1)
    return out


def risk_analytics(a: Analysis, mode: str) -> None:
    data_banner(a)
    st.title("Risk analytics")
    st.caption(window_caption(a))

    st.subheader("Value at Risk and Expected Shortfall")
    table(_risk_display(a.risk_table), RISK_FORMATS)
    st.caption("Historical: order statistic of the last N losses (VaR) and the tail average including the "
               "fractional boundary observation (ES). Gaussian: zero mean is the primary model; the with-mean "
               "row is a sensitivity check. ES at 97.5% is the measure used in the Basel market-risk "
               "framework; this engine is an educational model, not a regulatory one.")
    if st.toggle("Compare with the full sample", key="risk_full_sample"):
        n = a.full_sample_risk_table.attrs["n_obs"]
        st.markdown(f"**Full sample ({n} days).** Over long samples the fat-tail crossover appears: "
                    "the Gaussian model tends to overstate VaR at 95% and understate it at 99%.")
        table(_risk_display(a.full_sample_risk_table), RISK_FORMATS)

    st.subheader("Fat tails and Monte Carlo")
    mc = a.mc_table
    st.markdown(f"A multivariate Student-t fitted to the same window by maximum likelihood has "
                f"**ν = {a.t_nu:.1f}** degrees of freedom (a normal distribution corresponds to ν → ∞). "
                f"Monte Carlo uses {mc.attrs['n_sims']:,} simulations (seed {mc.attrs['seed']}) of all five "
                "assets through the Cholesky factor of the covariance matrix.")
    show = mc[["closed_form_var", "mc_var", "mc_var_se", "closed_form_es", "mc_es", "mc_es_se", "var_usd", "es_usd"]]
    show = show.rename(columns={"closed_form_var": "VaR closed form", "mc_var": "VaR Monte Carlo",
                                "mc_var_se": "VaR std error", "closed_form_es": "ES closed form",
                                "mc_es": "ES Monte Carlo", "mc_es_se": "ES std error",
                                "var_usd": "VaR MC (USD)", "es_usd": "ES MC (USD)"})
    show.index = show.index.set_names(["Model", "Confidence"]).set_levels([lv(x) for x in show.index.levels[1]], level=1)
    show.attrs = {}
    table(show, {"VaR closed form": PCT, "VaR Monte Carlo": PCT, "VaR std error": "{:.4%}",
                 "ES closed form": PCT, "ES Monte Carlo": PCT, "ES std error": "{:.4%}",
                 "VaR MC (USD)": USD, "ES MC (USD)": USD})
    st.caption("For a linear portfolio the simulated loss is exactly normal (or t), so Monte Carlo must agree with "
               "the closed form within a few standard errors; that agreement is the validation. Simulation "
               "becomes necessary for non-linear positions such as options. With the same variance, the "
               "Student-t gives a lower VaR at 95% but a higher VaR and ES deeper in the tail.")

    lvl = st.selectbox("Confidence level for the loss distribution", a.inputs.confidence_levels,
                       index=len(a.inputs.confidence_levels) - 1, format_func=lv,
                       key="risk_level")
    row = a.risk_table.loc[("Historical", lvl)]
    left, right = st.columns([3, 1])
    with left:
        chart(pl.return_distribution_chart(a.window_returns, row.var_pct, row.es_pct, lvl,
                                           source=a.source, mode=mode))
    with right:
        ci = a.var_intervals[lvl]
        st.markdown("**How precise is historical VaR?**")
        upper = "no upper bound" if not np.isfinite(ci.upper) else f"{ci.upper:.2%}"
        lower = "no lower bound" if not np.isfinite(ci.lower) else f"{ci.lower:.2%}"
        st.markdown(f"A distribution-free {ci.coverage:.0%} confidence interval for the true {lv(lvl)} VaR "
                    f"runs from **{lower}** to **{upper}**.")
        st.caption("From order statistics: the number of sample losses below the true quantile is "
                   "Binomial(N, α). Assumes i.i.d. returns. With few tail observations the interval is wide, "
                   "or has no upper bound.")

    left, right = st.columns([3, 2])
    with left:
        chart(pl.rolling_volatility_chart(a.rolling_vol, window=ROLLING_VOL_WINDOW, source=a.source, mode=mode))
    with right:
        st.subheader("Asset volatility")
        vol = pd.DataFrame({"Annualised volatility": a.asset_vol_window,
                            "Weight": a.inputs.weight_series})
        table(vol, {"Annualised volatility": "{:.1%}", "Weight": "{:.1%}"})
        st.caption(f"Estimation window, {a.inputs.estimation_window} days.")

    which = st.radio("Correlation sample", ["Estimation window", "Full sample"], horizontal=True, key="corr_sample")
    corr = a.correlation_window if which == "Estimation window" else a.correlation_full
    chart(pl.correlation_heatmap(corr, source=a.source, mode=mode))

    st.subheader("Return distribution summary (full sample)")
    s = a.summary.iloc[0]
    rows = [("Observations (days)", f"{int(s.observations):,}"),
            ("Mean daily return", f"{s.mean_daily:.4%}"), ("Daily volatility", f"{s.vol_daily:.3%}"),
            ("Annualised mean (arithmetic)", f"{s.ann_mean_arithmetic:.2%}"),
            ("Annualised volatility", f"{s.ann_volatility:.2%}"),
            ("Skewness", f"{s.skewness:.2f}"), ("Excess kurtosis", f"{s.excess_kurtosis:.2f}"),
            ("Worst day", f"{s.worst_day:+.2%}"), ("Best day", f"{s.best_day:+.2%}"),
            ("Jarque–Bera statistic", f"{s.jarque_bera_stat:,.0f}"),
            ("Jarque–Bera p-value", f"{s.jarque_bera_pvalue:.2g}")]
    st.dataframe(pd.DataFrame(rows, columns=["Statistic", "Portfolio"]), hide_index=True, width="content")
    st.caption("Excess kurtosis above 0 and a Jarque–Bera p-value near 0 reject normality: "
               "large losses are more frequent than a normal distribution implies.")


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def backtesting(a: Analysis, mode: str) -> None:
    data_banner(a)
    st.title("Backtesting")
    f = a.forecasts
    st.caption(f"{len(f.var)} one-day-ahead forecasts from {f.var.index[0]:%d %b %Y} to {f.var.index[-1]:%d %b %Y}. "
               f"Each uses only the {f.window} returns before the forecast day (no look-ahead). "
               "An exception is a day whose loss exceeds that day's VaR.")
    for note in a.backtest_notes:
        st.info(note)
    if a.t_nu_history is not None:
        h = a.t_nu_history
        st.caption(f"Student-t: ν re-estimated every day on the previous {f.window} days "
                   f"(median {h.median():.1f}, range {h.min():.1f}–{h.max():.1f}).")
    lvl = st.selectbox("Confidence level", a.inputs.confidence_levels, index=len(a.inputs.confidence_levels) - 1,
                       format_func=lv, key="bt_level")
    chart(pl.var_backtest_chart(f, lvl, source=a.source, mode=mode))

    st.subheader("Coverage and independence tests")
    t = a.backtest.reset_index()
    t["alpha"] = t["alpha"].map(lv)
    t["reject_coverage"] = t["reject_coverage"].map({True: "Rejected", False: "Not rejected"})
    t["reject_independence"] = t["reject_independence"].map({True: "Rejected", False: "Not rejected"})
    cols = {"model": "Model", "alpha": "Confidence", "days": "Days", "expected": "Expected", "observed": "Observed",
            "rate": "Rate", "kupiec_p": "Kupiec p", "reject_coverage": "Coverage (5%)",
            "christoffersen_p": "Christoffersen p", "reject_independence": "Independence (5%)",
            "cc_p": "Conditional coverage p", "last250_exceptions": "Last 250 days",
            "basel_zone_last250": "Basel zone (last 250)"}
    table(t[list(cols)].rename(columns=cols),
          {"Expected": "{:.1f}", "Rate": PCT, "Kupiec p": "{:.4f}", "Christoffersen p": "{:.4f}",
           "Conditional coverage p": "{:.4f}", "Last 250 days": "{:.0f}"}, hide_index=True)
    st.markdown(
        "- **Kupiec (1995):** is the exception *rate* consistent with 1 − α? Zero exceptions can also reject.\n"
        "- **Christoffersen (1998):** do exceptions *cluster* (an exception today makes one tomorrow likelier)?\n"
        "- A p-value is the probability of a result this extreme **if the model were correct**, not the "
        "probability that the model is correct. Not rejecting is not proof: with few expected exceptions "
        "the tests have little power.")

    exc = f.exceptions().xs(lvl, level="alpha", axis=1)
    by_year = exc.groupby(exc.index.year).sum()
    by_year["Expected"] = exc.groupby(exc.index.year).size() * (1 - lvl)
    by_year.index.name = "Year"
    with st.expander(f"Exceptions per calendar year at {lv(lvl)}"):
        table(by_year, "{:.1f}")

    if a.exception_counts is not None:
        chart(pl.exception_count_chart(a.exception_counts, source=a.source, mode=mode))
        st.caption("Basel (1996) traffic-light zones for 99% VaR over 250 days, from the binomial distribution: "
                   "green 0–4, yellow 5–9, red 10+. Shown as a reference scale only.")
    else:
        st.info("Select 99% in the sidebar to see the Basel traffic-light view.")


# ---------------------------------------------------------------------------
# Stress testing
# ---------------------------------------------------------------------------

def _asset_table(assets: pd.DataFrame, names: Mapping[str, str]) -> pd.DataFrame:
    out = assets.copy()
    out.insert(0, "Asset", [names.get(t, t) for t in out.index])
    out = out.rename(columns={"weight": "Weight", "position_usd": "Position (USD)", "shock": "Return",
                              "contribution": "Contribution", "pnl_usd": "P&L (USD)", "share_of_pnl": "Share of P&L",
                              "shock_basis": "Basis"})
    return out.drop(columns=["Share of P&L"])


ASSET_FORMATS = {"Weight": "{:.1%}", "Position (USD)": USD, "Return": "{:+.2%}", "Contribution": "{:+.2%}",
                 "P&L (USD)": "{:+,.0f}"}


def stress_testing(a: Analysis, mode: str, *, asset_names: Mapping[str, str], rate_sensitivities) -> None:
    data_banner(a)
    st.title("Stress testing")
    st.caption("Scenario analysis attaches no probability to an outcome: it answers *what would we lose if…*. "
               "Hypothetical scenarios are instantaneous shocks whose sizes are assumptions; historical "
               "scenarios replay observed prices on today's weights with static positions.")
    for note in a.stress_notes:
        st.info(note)

    chart(pl.stress_summary_chart(a.stress, source=f"{a.source}. Hypothetical shocks: configuration file.",
                                  mode=mode))
    lvl = headline_level(a)
    var_usd = a.risk_table.loc[("Historical", lvl), "var_usd"]
    rows = []
    for r in a.stress:
        rows.append({"Scenario": r.name, "Type": r.kind.capitalize(),
                     "Window": (f"{r.base_date:%d %b %Y} to {r.end_date:%d %b %Y} ({r.trading_days} days)"
                                if r.base_date is not None else "Instantaneous"),
                     "Return": r.portfolio_return, "P&L (USD)": r.pnl_usd,
                     "Worst point": np.nan if r.worst_return is None else r.worst_return,
                     "Max drawdown in window": np.nan if r.max_drawdown is None else r.max_drawdown,
                     f"Loss ÷ 1-day VaR {lv(lvl)}": -r.pnl_usd / var_usd})
    table(pd.DataFrame(rows), {"Return": "{:+.2%}", "P&L (USD)": "{:+,.0f}", "Worst point": "{:+.2%}",
                               "Max drawdown in window": "{:.2%}", f"Loss ÷ 1-day VaR {lv(lvl)}": "{:.1f}×"},
          hide_index=True)
    st.caption("The last column puts each scenario in units of today's one-day historical VaR. Historical windows "
               "span several weeks, so it compares different horizons and is a sense of scale only.")

    st.subheader("Scenario detail")
    name = st.selectbox("Scenario", [r.name for r in a.stress], key="stress_scenario")
    res = next(r for r in a.stress if r.name == name)
    st.markdown(res.description)
    left, right = st.columns([3, 2])
    with left:
        chart(pl.stress_contribution_chart(res, source=a.source if res.kind == "historical"
                                           else "Assumed shocks (configuration file)", mode=mode))
    with right:
        for note in res.notes:
            st.caption(note)
    table(_asset_table(res.assets, asset_names), ASSET_FORMATS)
    if res.kind == "historical":
        hist_cfg = [r for r in a.stress if r.kind == "historical"]
        chart(pl.historical_paths_chart(hist_cfg, source=a.source, mode=mode))

    st.subheader("Build your own scenario")
    st.caption("Shocks are instantaneous returns on today's positions. The Treasury ETF moves only through the "
               "yield shift, using its published duration and convexity.")
    rate_tickers = set(rate_sensitivities)
    tickers = [t for t in a.inputs.weight_series.index if t not in rate_tickers]
    cols = st.columns(len(tickers) + 1)
    shocks = {}
    for col, t in zip(cols, tickers):
        shocks[t] = col.number_input(f"{t} return (%)", min_value=-90.0, max_value=200.0, value=0.0, step=1.0,
                                     key=f"custom_{t}")
    bp = cols[-1].number_input("Yield shift (bp)", min_value=-500.0, max_value=500.0, value=0.0, step=25.0,
                               key="custom_bp")
    custom = run_hypothetical(custom_scenario(shocks, bp), a.inputs.weight_series, a.inputs.portfolio_value,
                              rate_sensitivities)
    m = st.columns(3)
    m[0].metric("Scenario P&L", pl.format_usd(custom.pnl_usd, True))
    m[1].metric("Portfolio return", f"{custom.portfolio_return:+.2%}")
    for t, rs in rate_sensitivities.items():
        m[2].metric(f"{t} return from {bp:+.0f} bp", f"{rs.price_return(bp):+.2%}",
                    help=f"−D·Δy + ½·C·Δy² with D = {rs.effective_duration}, C = {rs.convexity}")
    if custom.pnl_usd != 0:
        chart(pl.stress_contribution_chart(custom, source="User-entered shocks", mode=mode))

    with st.expander("How rate shocks become bond returns"):
        st.markdown(r"For a parallel yield change $\Delta y$, the second-order Taylor expansion of the price–yield "
                    r"function gives $\dfrac{\Delta P}{P} \approx -D\,\Delta y + \tfrac12 C\,(\Delta y)^2$.")
        rs_rows = [{"Ticker": t, "Effective duration (years)": rs.effective_duration,
                    "Convexity (as published)": rs.published_convexity, "Convexity used": rs.convexity,
                    "+100 bp return": rs.price_return(100), "−100 bp return": rs.price_return(-100),
                    "Source": rs.source, "As of": rs.as_of} for t, rs in rate_sensitivities.items()]
        table(pd.DataFrame(rs_rows), {"Effective duration (years)": "{:.2f}", "Convexity (as published)": "{:.2f}",
                                      "Convexity used": "{:.1f}", "+100 bp return": "{:+.2%}",
                                      "−100 bp return": "{:+.2%}"}, hide_index=True)
        for t, rs in rate_sensitivities.items():
            st.caption(f"{t}: {rs.note} Published convexity is quoted divided by 100. Source: {rs.url}")
        st.caption("Limitations: parallel shifts only; ignores curve twists, the passage of time (carry and "
                   "roll-down) and the change in duration as yields move.")


# ---------------------------------------------------------------------------
# Risk attribution
# ---------------------------------------------------------------------------

def risk_attribution(a: Analysis, mode: str, *, asset_names: Mapping[str, str]) -> None:
    from risk_engine.attribution import capital_vs_risk

    data_banner(a)
    st.title("Risk attribution")
    st.caption(f"Euler allocation on the last {a.inputs.estimation_window} trading days. Each asset's component "
               "contribution is its weight times the marginal effect of that weight on the risk measure; the "
               "components add up exactly to the portfolio figure.")
    c = st.columns(2)
    family = c[0].selectbox("Risk measure", ["Volatility", "Historical ES", "Gaussian ES", "Student-t ES",
                                             "Gaussian VaR"], index=1, key="att_measure")
    lvl = c[1].selectbox("Confidence level", a.inputs.confidence_levels,
                         index=a.inputs.confidence_levels.index(0.975) if 0.975 in a.inputs.confidence_levels
                         else len(a.inputs.confidence_levels) - 1,
                         format_func=lv, key="att_level", disabled=family == "Volatility")
    key = family if family == "Volatility" else f"{family} {lvl}"
    att = a.attributions[key]
    compare = [att] if family == "Volatility" else [a.attributions["Volatility"], att]
    shares = capital_vs_risk(compare)
    chart(pl.risk_contribution_chart(shares, source=a.source, mode=mode,
                                     title=f"Capital vs risk: {att.measure}"))

    unit = "annualised" if family == "Volatility" else "one-day"
    t = att.table.copy()
    if family == "Volatility":
        t[["mcr", "ccr"]] *= np.sqrt(252)
    t.insert(0, "Asset", [asset_names.get(x, x) for x in t.index])
    t["ccr_usd"] = t["ccr"] * a.inputs.portfolio_value
    total = pd.DataFrame({"Asset": ["Portfolio"], "weight": [t["weight"].sum()], "mcr": [np.nan],
                          "ccr": [t["ccr"].sum()], "pct_contribution": [t["pct_contribution"].sum()],
                          "ccr_usd": [t["ccr_usd"].sum()]}, index=["Total"])
    t = pd.concat([t, total])
    t = t.rename(columns={"weight": "Weight", "mcr": f"Marginal ({unit})", "ccr": f"Component ({unit})",
                          "pct_contribution": "Share of risk", "ccr_usd": "Component (USD)"})
    table(t, {"Weight": "{:.1%}", f"Marginal ({unit})": PCT, f"Component ({unit})": PCT,
              "Share of risk": "{:.1%}", "Component (USD)": USD})
    portfolio_total = att.total * (np.sqrt(252) if family == "Volatility" else 1.0)
    st.caption(f"Reconciliation: components sum to {t.loc['Total', f'Component ({unit})']:.4%}; the portfolio "
               f"{att.measure} is {portfolio_total:.4%} (difference {abs(att.reconciliation_error):.1e}).")
    st.markdown(
        "- **Marginal contribution**: the change in the risk measure per unit increase in that weight, others "
        "held fixed. Valid for small changes only.\n"
        "- **Zero-mean Gaussian and Student-t models** give the same percentage split as volatility, because each "
        "is a constant multiple of portfolio volatility. **Historical ES** differs: it is each asset's average "
        "loss on the portfolio's worst days, so it reflects how assets behave in the tail.\n"
        "- A **negative** contribution means the asset reduced portfolio risk over this window (a hedge).")


# ---------------------------------------------------------------------------
# Macro: CPI release days
# ---------------------------------------------------------------------------

def cpi_releases(a: Analysis, mode: str) -> None:
    data_banner(a)
    st.title("Macro: CPI release days")
    st.caption("Exploratory. Are daily returns more volatile on the days the US Consumer Price Index is published? "
               "No market expectation is used, so no inflation 'surprise' is measured, and nothing here "
               "establishes cause and effect.")
    for note in a.cpi_notes:
        st.info(note)
    if a.cpi_comparison is None:
        return
    al = a.cpi_alignment
    rolled = al[al["rolled"]]
    st.markdown(f"**{len(al)} releases** in the sample, from the BLS archive of CPI news releases. Releases are "
                "embargoed until 8:30 a.m. ET, before the stock market opens, so the release-day close-to-close "
                "return contains the reaction."
                + (f" {len(rolled)} releases fell on market holidays "
                   f"({', '.join(f'{d:%d %b %Y}' for d in rolled['release_date'])}) and are assigned to the next "
                   "trading day." if len(rolled) else ""))

    periods = list(a.cpi_comparison.index.get_level_values("period").unique())
    period = st.radio("Period", periods, horizontal=True, key="cpi_period")
    t = a.cpi_comparison.xs(period, level="period")
    show = t[["release_days", "other_days", "std_release", "std_other", "std_ratio", "abs_ratio",
              "welch_abs_p", "brown_forsythe_p", "placebo_ratio", "placebo_p"]].astype(float)
    show.columns = ["Release days", "Other days", "Std dev, release", "Std dev, other", "Std ratio",
                    "Mean |R| ratio", "Welch p (|R|)", "Brown–Forsythe p", "Placebo ratio", "Placebo p"]
    show.index.name = "Series"
    table(show, {"Release days": "{:.0f}", "Other days": "{:.0f}", "Std dev, release": PCT,
                 "Std dev, other": PCT, "Std ratio": "{:.2f}", "Mean |R| ratio": "{:.2f}",
                 "Welch p (|R|)": "{:.4f}", "Brown–Forsythe p": "{:.4f}", "Placebo ratio": "{:.2f}",
                 "Placebo p": "{:.4f}"})
    st.caption("Ratios above 1 mean larger moves on release days. Welch's t-test compares mean absolute returns; "
               "the Brown–Forsythe test compares variances and is robust to fat tails. The **placebo** test "
               "compares each release day with random non-release days from the same calendar month (2,000 draws, "
               "one-sided; the smallest attainable p is 0.0005), so it controls for the volatility regime. The "
               "period split at 2021 is an exploratory calendar choice.")

    series = st.selectbox("Series for the event-window profile", list(a.cpi_profiles), key="cpi_series")
    chart(pl.event_profile_chart(a.cpi_profiles[series], series=series,
                                 source=f"{a.source}; CPI release dates: U.S. Bureau of Labor Statistics", mode=mode))
    st.markdown(
        "**How to read this.** Daily returns are not independent (volatility clusters), so p-values are "
        "approximate. Many tests are run (6 series × 3 periods × 3 tests), so a few small p-values are expected "
        "by chance alone: with 54 tests at 5%, about 3 false positives. Only results that are strong and "
        "consistent across periods deserve attention. Other news can fall on the same days.")
