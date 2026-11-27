"""Multi-Asset Portfolio Market Risk Engine.

An educational, reproducible market risk engine for a hypothetical
multi-asset ETF portfolio. It is NOT a regulatory-compliant FRTB
capital model.

Module layout (one responsibility per module):

    config       Load and validate the TOML configuration.
    data         Download, cache, clean and align market prices.
    synthetic    Generate explicitly labelled synthetic datasets.
    portfolio    Returns, P&L, volatility, covariance, drawdown.
    var          Historical, parametric and Monte Carlo Value at Risk.
    expected_shortfall  Historical and parametric Expected Shortfall.
    backtesting  Rolling out-of-sample VaR forecasts and coverage tests.
    stress       Historical and hypothetical stress scenarios.
    attribution  Marginal / component risk contributions.
    macro        Exploratory inflation-announcement analysis.
    plotting     Plotly figure builders used by notebooks and the dashboard.

Sign convention used throughout: losses are POSITIVE numbers.
If R is a portfolio return, the loss is L = -R, and VaR / ES are
reported as positive quantities of L.
"""

__version__ = "0.0.1"
