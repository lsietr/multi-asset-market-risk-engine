"""Rebuild the research report's figures and key numbers from the cached real data.

Run from the project root:

    python reports/build_report_assets.py

Writes static PNG figures to ``reports/figures/`` and every number quoted in
the report to ``reports/key_results.json``. Only results derived by this
engine are written (statistics and charts), never the downloaded price
series. Requires the Yahoo Finance cache (``python -m risk_engine.data``) and
``kaleido`` with a local Chrome for static image export. Refuses to run on
synthetic data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from risk_engine import plotting as pl
from risk_engine import portfolio as pf
from risk_engine.attribution import capital_vs_risk, historical_es_attribution, volatility_attribution
from risk_engine.backtesting import backtest_summary, rolling_exception_count, rolling_var_forecasts
from risk_engine.config import PROJECT_ROOT, load_config
from risk_engine.data import load_market_data
from risk_engine.macro import (
    comparison_by_period,
    event_window_profile,
    load_cpi_release_dates,
    matched_placebo_test,
)
from risk_engine.monte_carlo import combine_forecasts, model_comparison_table, rolling_student_t_forecasts
from risk_engine.risk_summary import var_es_table
from risk_engine.stress import load_stress_config, run_historical, run_hypothetical

OUT = PROJECT_ROOT / "reports"
FIG = OUT / "figures"
WIDTH, SCALE = 1000, 2


def save(fig, name: str, height: int | None = None) -> str:
    path = FIG / f"{name}.png"
    fig.write_image(path, width=WIDTH, height=height or fig.layout.height or 450, scale=SCALE)
    print("wrote", path.relative_to(PROJECT_ROOT))
    return f"figures/{name}.png"


def records(df: pd.DataFrame) -> list[dict]:
    out = df.reset_index()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return json.loads(out.to_json(orient="records", double_precision=6))


def main() -> None:
    cfg = load_config()
    md = load_market_data(cfg)
    if md.is_synthetic:
        sys.exit("refusing to build report assets from synthetic data")
    FIG.mkdir(parents=True, exist_ok=True)
    w, V = cfg["portfolio"]["weights"], cfg["portfolio"]["initial_value_usd"]
    levels, W = cfg["risk"]["confidence_levels"], cfg["risk"]["estimation_window_days"]
    rets = md.simple_returns
    rp = pf.portfolio_returns(rets, w)
    first, last = md.prices.index[0], md.prices.index[-1]
    src = f"Source: Yahoo Finance adjusted closes via yfinance, {first:%Y-%m-%d} to {last:%Y-%m-%d}; computed by this engine"
    results: dict = {"data": {"first_price": f"{first:%Y-%m-%d}", "last_price": f"{last:%Y-%m-%d}",
                              "n_returns": int(len(rp)), "downloaded_at_utc": md.metadata.get("downloaded_at_utc")}}

    # --- Portfolio analytics
    s = pf.return_summary(rp).iloc[0]
    mdd = pf.max_drawdown(rp)
    results["portfolio"] = {
        "ann_volatility": float(s.ann_volatility), "ann_mean_arithmetic": float(s.ann_mean_arithmetic),
        "skewness": float(s.skewness), "excess_kurtosis": float(s.excess_kurtosis),
        "worst_day": float(s.worst_day), "jarque_bera_p": float(s.jarque_bera_pvalue),
        "max_drawdown": mdd.depth, "drawdown_peak": f"{mdd.peak_date:%Y-%m-%d}",
        "drawdown_trough": f"{mdd.trough_date:%Y-%m-%d}",
        "drawdown_recovery": f"{mdd.recovery_date:%Y-%m-%d}" if mdd.recovery_date else None,
        "weighted_avg_asset_vol": float((pf.annualised_volatility(rets) * w.reindex(rets.columns)).sum()),
    }
    save(pl.drawdown_chart(pf.drawdown_series(rp), source=src), "fig1_drawdown", 380)

    # --- VaR and ES
    window_tbl = var_es_table(rp, levels, V, window=W)
    full_tbl = var_es_table(rp, levels, V)
    results["var_es_window"] = records(window_tbl)
    results["var_es_full"] = records(full_tbl)
    results["var_es_window_dates"] = [f"{window_tbl.attrs['window_start']:%Y-%m-%d}",
                                      f"{window_tbl.attrs['window_end']:%Y-%m-%d}"]
    row = window_tbl.loc[("Historical", 0.975)]
    save(pl.return_distribution_chart(rp.iloc[-W:], row.var_pct, row.es_pct, 0.975, source=src),
         "fig2_loss_distribution", 400)

    mc = model_comparison_table(rets.iloc[-W:], w, levels, V, n_sims=cfg["monte_carlo"]["n_simulations"],
                                seed=cfg["monte_carlo"]["random_seed"], n_batches=cfg["monte_carlo"]["n_batches"])
    results["monte_carlo"] = {"nu": mc.attrs["nu"], "n_sims": mc.attrs["n_sims"], "table": records(mc)}

    # --- Backtesting
    base = rolling_var_forecasts(rp, cfg["backtest"]["rolling_window_days"], levels)
    t_fc, nu_hist = rolling_student_t_forecasts(rets, w, cfg["backtest"]["rolling_window_days"], levels)
    fc = combine_forecasts(base, t_fc)
    bt = backtest_summary(fc, cfg["backtest"]["test_significance_level"])
    results["backtest"] = {"first_forecast": f"{fc.var.index[0]:%Y-%m-%d}", "n_forecasts": int(len(fc.var)),
                           "nu_median": float(nu_hist.median()), "summary": records(bt)}
    save(pl.var_backtest_chart(fc, 0.99, source=src), "fig3_var_backtest_99", 480)
    counts = rolling_exception_count(fc.exceptions().xs(0.99, level="alpha", axis=1), 250)
    save(pl.exception_count_chart(counts, source=src), "fig4_exception_counts", 430)

    # --- Stress testing
    sc = load_stress_config(cfg)
    stress = [run_hypothetical(s_, w, V, sc["rate_sensitivities"]) for s_ in sc["hypothetical"]]
    stress += [run_historical(s_, md.prices, w, V) for s_ in sc["historical"]]
    results["stress"] = [{"name": r.name, "kind": r.kind, "return": r.portfolio_return, "pnl_usd": r.pnl_usd,
                          "asset_returns": r.assets["shock"].round(6).to_dict()} for r in stress]
    save(pl.stress_summary_chart(stress, source=f"{src}. Hypothetical shocks: configuration file."),
         "fig5_stress_summary")
    save(pl.historical_paths_chart([r for r in stress if r.kind == "historical"], source=src),
         "fig6_historical_paths", 420)

    # --- Attribution
    win = rets.iloc[-W:]
    att_w = capital_vs_risk([volatility_attribution(pf.covariance_matrix(win), w),
                             historical_es_attribution(win, w, 0.975)])
    att_f = capital_vs_risk([volatility_attribution(pf.covariance_matrix(rets), w),
                             historical_es_attribution(rets, w, 0.975)])
    results["attribution_window"] = att_w.round(6).to_dict()
    results["attribution_full"] = att_f.round(6).to_dict()
    save(pl.risk_contribution_chart(att_w, source=src, title="Capital vs risk, last 250 trading days"),
         "fig7_risk_contributions")

    # --- CPI release days
    releases = load_cpi_release_dates(PROJECT_ROOT / cfg["macro"]["cpi_release_dates"])
    table = rets.copy()
    table.insert(0, "Portfolio", rp)
    comp = comparison_by_period(table, releases["release_date"], cfg["macro"]["regime_split"])
    plac = []
    for period in comp.index.get_level_values("period").unique():
        a, b = (pd.Timestamp(x) for x in period.split(" to "))
        for col in table.columns:
            r = matched_placebo_test(table.loc[a:b, col], releases["release_date"], n_draws=2_000, seed=0)
            plac.append({"period": period, "series": col, "placebo_ratio": r["ratio"], "placebo_p": r["p_value"]})
    comp = comp.join(pd.DataFrame(plac).set_index(["period", "series"]))
    results["cpi"] = records(comp[["release_days", "abs_ratio", "welch_abs_p", "brown_forsythe_p",
                                   "placebo_ratio", "placebo_p"]].astype(float))
    prof = event_window_profile(table["IEF"], releases["release_date"], cfg["macro"]["event_window_days"])
    save(pl.event_profile_chart(prof, series="IEF (7-10y Treasuries)",
                                source=f"{src}; CPI release dates: U.S. Bureau of Labor Statistics"),
         "fig8_cpi_profile_ief", 400)

    (OUT / "key_results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    print("wrote reports/key_results.json")


if __name__ == "__main__":
    main()
