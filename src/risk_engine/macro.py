"""Exploratory analysis of US CPI release days (Module G).

Decided in Phase 5 (owner approved)
-----------------------------------
Question: are daily returns more VOLATILE on days when the US CPI is
published than on other days? This needs no estimate of what markets
expected, so no proprietary consensus data are used and no "surprise" is
measured. (A surprise against the Cleveland Fed nowcast was considered; no
documented public archive of historical nowcasts was found, so it is not
used.)

Data: CPI release dates from the BLS archive of CPI news releases
(``data/reference/us_cpi_release_dates.csv``, public domain). Releases are
embargoed until 8:30 a.m. ET, before the 9:30 a.m. NYSE open, so the
close-to-close return labelled with the release date contains the reaction.

Statistics per series and period:
* mean, standard deviation and mean absolute return on release days vs other days;
* Welch's t-test on absolute returns (unequal variances);
* Brown-Forsythe test of equal variances (Levene's test centred on the median,
  robust to fat tails);
* a month-matched placebo test: each release day is replaced by a random
  non-release trading day from the SAME calendar month, many times. Because
  each draw stays in the release's own month, the comparison is made at the
  same volatility level, which the two tests above do not control for.

Caveats, stated wherever results are shown: daily returns are not
independent (volatility clusters), so p-values are approximate; many tests are
run, so some "significant" results are expected by chance; other news can
fall on the same days; an association is not a causal effect.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.config import PROJECT_ROOT
from risk_engine.exceptions import ConfigError, DataError, InsufficientDataError

DEFAULT_RELEASE_FILE = PROJECT_ROOT / "data" / "reference" / "us_cpi_release_dates.csv"


def load_cpi_release_dates(path: str | Path | None = None) -> pd.DataFrame:
    """Reference month and release date of every CPI release in the file (sorted, validated)."""
    path = Path(path) if path is not None else DEFAULT_RELEASE_FILE
    if not path.is_file():
        raise DataError(f"CPI release-date file not found: {path}")
    df = pd.read_csv(path, comment="#", dtype=str)
    if list(df.columns) != ["reference_month", "release_date"]:
        raise DataError("expected columns reference_month, release_date")
    df["reference_month"] = pd.PeriodIndex(df["reference_month"], freq="M")
    df["release_date"] = pd.to_datetime(df["release_date"], format="%Y-%m-%d")
    df = df.sort_values("release_date").reset_index(drop=True)
    if df["release_date"].duplicated().any() or df["reference_month"].duplicated().any():
        raise DataError("duplicate release dates or reference months")
    if (df["release_date"].dt.to_period("M") <= df["reference_month"]).any():
        raise DataError("a CPI release cannot precede the end of its reference month")
    if (df["release_date"].dt.day_of_week >= 5).any():
        raise DataError("a CPI release date falls on a weekend")
    return df


def align_release_days(release_dates: Sequence[pd.Timestamp] | pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Map each release to the first trading day whose close follows it.

    A release on a trading day maps to that day. A release on a market
    holiday (e.g. Good Friday 2017 and 2020, when BLS published but the NYSE
    was closed) rolls forward to the next trading day, whose close-to-close
    return contains the first reaction; ``rolled`` flags these. Releases
    outside the sample are dropped. Each return day must have a valid previous
    close, so the first day of ``index`` cannot be an event day.
    """
    rd = pd.DatetimeIndex(release_dates)
    pos = index.searchsorted(rd, side="left")          # first index date >= release date
    inside = (rd > index[0]) & (pos < len(index))
    rd, pos = rd[inside], pos[inside]
    out = pd.DataFrame({"release_date": rd, "event_day": index[pos]})
    out["rolled"] = out["event_day"] != out["release_date"]
    if out["event_day"].duplicated().any():
        raise DataError("two releases map to the same trading day")
    return out


def event_days(release_dates: Sequence[pd.Timestamp] | pd.Series, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Trading days carrying the first reaction to each release (see :func:`align_release_days`)."""
    return pd.DatetimeIndex(align_release_days(release_dates, index)["event_day"])


def release_day_comparison(
    returns: pd.DataFrame,
    release_dates: Sequence[pd.Timestamp] | pd.Series,
    *,
    min_events: int = 10,
) -> pd.DataFrame:
    """Release days vs other days, one row per column of ``returns``."""
    if returns.empty or returns.isna().to_numpy().any():
        raise DataError("returns must be non-empty and contain no missing values")
    events = event_days(release_dates, returns.index)
    if len(events) < min_events:
        raise InsufficientDataError(f"only {len(events)} release days in the sample (need {min_events})")
    is_event = returns.index.isin(events)
    rows = {}
    for col in returns.columns:
        on, off = returns.loc[is_event, col].to_numpy(), returns.loc[~is_event, col].to_numpy()
        welch = stats.ttest_ind(np.abs(on), np.abs(off), equal_var=False)
        bf = stats.levene(on, off, center="median")
        rows[col] = {
            "release_days": len(on), "other_days": len(off),
            "mean_release": on.mean(), "mean_other": off.mean(),
            "std_release": on.std(ddof=1), "std_other": off.std(ddof=1),
            "std_ratio": on.std(ddof=1) / off.std(ddof=1),
            "mean_abs_release": np.abs(on).mean(), "mean_abs_other": np.abs(off).mean(),
            "abs_ratio": np.abs(on).mean() / np.abs(off).mean(),
            "welch_abs_p": float(welch.pvalue), "brown_forsythe_p": float(bf.pvalue),
        }
    return pd.DataFrame(rows).T


def comparison_by_period(
    returns: pd.DataFrame,
    release_dates: Sequence[pd.Timestamp] | pd.Series,
    split: str | pd.Timestamp,
) -> pd.DataFrame:
    """:func:`release_day_comparison` for the full sample and before / from ``split``."""
    split = pd.Timestamp(split)
    if not returns.index[0] < split <= returns.index[-1]:
        raise ConfigError(f"split {split.date()} must fall inside the sample")
    first = returns.index[returns.index < split][-1]
    periods = {
        f"{returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}": returns,
        f"{returns.index[0]:%Y-%m-%d} to {first:%Y-%m-%d}": returns.loc[:first],
        f"{split:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}": returns.loc[split:],
    }
    frames = {name: release_day_comparison(r, release_dates) for name, r in periods.items()}
    out = pd.concat(frames, names=["period", "series"])
    return out


def event_window_profile(
    returns: pd.Series, release_dates: Sequence[pd.Timestamp] | pd.Series, window: int = 5,
) -> pd.DataFrame:
    """Mean absolute return k trading days before / after release days, k = -window..window.

    ``baseline`` is the mean absolute return over all days in the sample.
    Events too close to the sample edges for a given k are skipped for that k.
    """
    if window < 1:
        raise ConfigError("window must be at least 1")
    events = event_days(release_dates, returns.index)
    pos = returns.index.get_indexer(events)
    absr = np.abs(returns.to_numpy())
    rows = []
    for k in range(-window, window + 1):
        p = pos + k
        p = p[(p >= 0) & (p < len(absr))]
        rows.append({"offset": k, "mean_abs_return": absr[p].mean(), "n_events": len(p)})
    out = pd.DataFrame(rows).set_index("offset")
    out["baseline"] = absr.mean()
    return out


def matched_placebo_test(
    returns: pd.Series,
    release_dates: Sequence[pd.Timestamp] | pd.Series,
    *,
    n_draws: int = 2_000,
    seed: int = 0,
) -> dict[str, float]:
    """Month-matched placebo test for mean absolute return on release days.

    Statistic: T = mean |R| over release days. Each placebo draw picks, for
    every release, one non-release trading day in the same calendar month and
    computes T*. One-sided p-value (1 + #{T* >= T}) / (1 + n_draws).
    """
    if returns.isna().any():
        raise DataError("returns contain missing values")
    events = event_days(release_dates, returns.index)
    absr = np.abs(returns.to_numpy())
    is_event = returns.index.isin(events)
    month = returns.index.to_period("M")
    pools = []
    for e in events:
        pool = np.flatnonzero((month == e.to_period("M")) & ~is_event)
        if pool.size:
            pools.append((returns.index.get_loc(e), pool))
    if len(pools) < 10:
        raise InsufficientDataError("too few releases with same-month comparison days")
    rng = np.random.default_rng(seed)
    observed = float(np.mean([absr[i] for i, _ in pools]))
    picked = np.stack([absr[pool[rng.integers(pool.size, size=n_draws)]] for _, pool in pools])
    draws = picked.mean(axis=0)                       # one placebo mean per draw
    return {"observed_mean_abs": observed, "placebo_mean_abs": float(draws.mean()),
            "ratio": observed / float(draws.mean()),
            "p_value": float((1 + np.sum(draws >= observed)) / (1 + n_draws)),
            "n_events": len(pools), "n_draws": n_draws}
