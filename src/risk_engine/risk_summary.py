"""Side-by-side VaR / ES table across methods and confidence levels.

All figures are one-day, loss-positive, as % of portfolio value and in USD.
USD figures are VaR% x current portfolio value (the value at the start of the
one-day horizon).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from risk_engine.config import validate_portfolio_value, validate_window
from risk_engine.exceptions import InsufficientDataError
from risk_engine.expected_shortfall import historical_es, parametric_es
from risk_engine.var import historical_var, parametric_var

METHODS = ("Historical", "Gaussian (zero mean)", "Gaussian (with mean)")


def var_es_table(
    portfolio_rets: pd.Series,
    confidence_levels: Sequence[float],
    portfolio_value: float,
    *,
    window: int | None = None,
    methods: Sequence[str] = METHODS,
) -> pd.DataFrame:
    """VaR and ES for each (method, confidence level) on the last ``window`` days.

    ``window=None`` uses the full sample. The estimation window's first and
    last dates are stored in ``table.attrs`` for labelling.
    """
    value = validate_portfolio_value(portfolio_value)
    sample = portfolio_rets.dropna()
    if window is not None:
        window = validate_window(window, name="estimation window")
        if len(sample) < window:
            raise InsufficientDataError(f"need {window} returns, have {len(sample)}")
        sample = sample.iloc[-window:]

    estimators = {
        "Historical": (historical_var, historical_es, {}),
        "Gaussian (zero mean)": (parametric_var, parametric_es, {"include_mean": False}),
        "Gaussian (with mean)": (parametric_var, parametric_es, {"include_mean": True}),
    }
    rows = []
    for method in methods:
        var_fn, es_fn, kwargs = estimators[method]
        for alpha in confidence_levels:
            v = var_fn(sample, alpha, **kwargs)
            e = es_fn(sample, alpha, **kwargs)
            rows.append({
                "method": method, "confidence": alpha,
                "var_pct": v, "es_pct": e,
                "var_usd": v * value, "es_usd": e * value,
                "es_to_var": e / v if v > 0 else float("nan"),
            })
    table = pd.DataFrame(rows).set_index(["method", "confidence"])
    table.attrs.update(window_start=sample.index[0], window_end=sample.index[-1],
                       n_obs=len(sample), portfolio_value=value)
    return table
