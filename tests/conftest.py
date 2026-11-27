"""Shared fixtures: small, deterministic datasets with hand-checkable answers."""

import pandas as pd
import pytest


@pytest.fixture
def two_asset_returns() -> pd.DataFrame:
    """Two assets, two days. Used with weights A=0.6, B=0.4.

    Hand calculation (daily rebalanced):
        day 1: 0.6*0.10 + 0.4*(-0.05) = 0.04
        day 2: 0.6*(-0.20) + 0.4*0.10 = -0.08
    """
    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    return pd.DataFrame({"A": [0.10, -0.20], "B": [-0.05, 0.10]}, index=idx)


@pytest.fixture
def two_asset_weights() -> dict[str, float]:
    return {"A": 0.6, "B": 0.4}
