"""Explicitly labelled SYNTHETIC data for offline tests and demonstrations.

The parameters below are ILLUSTRATIVE ASSUMPTIONS chosen to be of a plausible
order of magnitude. They are NOT estimates from market data and must never be
presented as such. Every object produced here is marked ``is_synthetic=True``
and every file name starts with ``SYNTHETIC_``.

Model
-----
Daily log returns are i.i.d. multivariate normal:

    r_t ~ N(m, S),   m_i = (mu_i - sigma_i^2 / 2) / 252,
                     S_ij = rho_ij * sigma_i * sigma_j / 252,

where mu_i and sigma_i are annual drift and volatility. Subtracting
sigma_i^2 / 2 makes E[P_t] grow at rate mu_i (the log-normal mean correction).
Because the model is Gaussian with constant parameters, synthetic data has
NO fat tails and NO volatility clustering, unlike real returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risk_engine.config import PROJECT_ROOT
from risk_engine.data import MarketData, clean_prices, log_returns, simple_returns
from risk_engine.exceptions import ConfigError

TRADING_DAYS_PER_YEAR = 252

#: Illustrative annual parameters (ASSUMPTIONS, not estimates).
ILLUSTRATIVE_ANNUAL_DRIFT = pd.Series(
    {"SPY": 0.08, "IEF": 0.03, "VGK": 0.06, "GLD": 0.04, "EEM": 0.06}
)
ILLUSTRATIVE_ANNUAL_VOL = pd.Series(
    {"SPY": 0.18, "IEF": 0.07, "VGK": 0.20, "GLD": 0.15, "EEM": 0.22}
)
ILLUSTRATIVE_CORRELATION = pd.DataFrame(
    [
        [1.00, -0.20, 0.80, 0.05, 0.70],
        [-0.20, 1.00, -0.15, 0.30, -0.10],
        [0.80, -0.15, 1.00, 0.10, 0.75],
        [0.05, 0.30, 0.10, 1.00, 0.15],
        [0.70, -0.10, 0.75, 0.15, 1.00],
    ],
    index=["SPY", "IEF", "VGK", "GLD", "EEM"],
    columns=["SPY", "IEF", "VGK", "GLD", "EEM"],
)


def generate_synthetic_prices(
    n_days: int = 2500,
    *,
    seed: int = 20150101,
    annual_drift: pd.Series = ILLUSTRATIVE_ANNUAL_DRIFT,
    annual_vol: pd.Series = ILLUSTRATIVE_ANNUAL_VOL,
    correlation: pd.DataFrame = ILLUSTRATIVE_CORRELATION,
    start_date: str = "2015-01-02",
    initial_price: float = 100.0,
) -> pd.DataFrame:
    """Simulate a deterministic (seeded) path of SYNTHETIC daily prices.

    Returns ``n_days + 1`` business-day prices starting at ``initial_price``.
    The same ``seed`` always produces the same output.
    """
    if n_days < 1:
        raise ConfigError("n_days must be >= 1")
    tickers = list(annual_vol.index)
    corr = correlation.loc[tickers, tickers].to_numpy()
    if not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1.0):
        raise ConfigError("correlation matrix must be symmetric with a unit diagonal")
    if np.linalg.eigvalsh(corr).min() < -1e-12:
        raise ConfigError("correlation matrix must be positive semi-definite")

    vol_d = annual_vol.loc[tickers].to_numpy() / np.sqrt(TRADING_DAYS_PER_YEAR)
    mean_d = (annual_drift.loc[tickers].to_numpy()
              - 0.5 * annual_vol.loc[tickers].to_numpy() ** 2) / TRADING_DAYS_PER_YEAR
    cov_d = corr * np.outer(vol_d, vol_d)

    rng = np.random.default_rng(seed)
    log_r = rng.multivariate_normal(mean_d, cov_d, size=n_days, method="cholesky")
    log_paths = np.vstack([np.zeros(len(tickers)), np.cumsum(log_r, axis=0)])
    dates = pd.bdate_range(start=start_date, periods=n_days + 1, name="date")
    return pd.DataFrame(initial_price * np.exp(log_paths), index=dates, columns=tickers)


def synthetic_market_data(n_days: int = 2500, *, seed: int = 20150101) -> MarketData:
    """Synthetic prices run through the SAME cleaning and return pipeline as real data."""
    prices = generate_synthetic_prices(n_days, seed=seed)
    clean, report = clean_prices(prices)
    return MarketData(
        prices=clean,
        simple_returns=simple_returns(clean),
        log_returns=log_returns(clean),
        quality=report,
        source=f"SYNTHETIC (Gaussian, illustrative parameters, seed={seed})",
        is_synthetic=True,
        metadata={"seed": seed, "n_days": n_days, "model": "iid multivariate normal log returns"},
    )


def write_synthetic_dataset(
    n_days: int = 2500, *, seed: int = 20150101, directory: Path | None = None
) -> Path:
    """Write the SYNTHETIC price file used for offline demos; returns its path."""
    directory = directory or PROJECT_ROOT / "data" / "synthetic"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"SYNTHETIC_prices_seed{seed}.csv"
    prices = generate_synthetic_prices(n_days, seed=seed)
    with path.open("w") as f:
        f.write(f"# SYNTHETIC DATA - NOT MARKET OBSERVATIONS. Gaussian model, seed={seed}.\n")
        prices.to_csv(f, float_format="%.8f")
    return path


if __name__ == "__main__":
    print(f"Wrote {write_synthetic_dataset()}")
