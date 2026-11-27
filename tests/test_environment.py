"""Phase 0 smoke tests: interpreter, dependencies, package and config file.

These tests check that the environment is reproducible. They do not test any
financial logic yet; that begins in Phase 1.
"""

import importlib
import math
import sys
import tomllib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "default_config.toml"

REQUIRED_PACKAGES = ["numpy", "pandas", "scipy", "plotly", "streamlit", "yfinance"]


def test_python_version_is_supported() -> None:
    assert sys.version_info[:2] in {(3, 11), (3, 12)}


@pytest.mark.parametrize("package", REQUIRED_PACKAGES)
def test_required_package_imports(package: str) -> None:
    importlib.import_module(package)


def test_risk_engine_package_is_importable() -> None:
    import risk_engine

    assert risk_engine.__version__ == "0.0.1"


def test_default_config_parses_and_has_required_sections() -> None:
    with CONFIG_PATH.open("rb") as f:
        config = tomllib.load(f)
    for section in ["portfolio", "data", "risk", "backtest", "monte_carlo", "synthetic"]:
        assert section in config, f"missing [{section}] section"


def test_default_config_weights_sum_to_one() -> None:
    # Sanity check of the config FILE only; full input validation is Phase 1.
    with CONFIG_PATH.open("rb") as f:
        weights = tomllib.load(f)["portfolio"]["weights"]
    assert set(weights) == {"SPY", "IEF", "VGK", "GLD", "EEM"}
    assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12)


def test_default_confidence_levels_include_basel_reference() -> None:
    with CONFIG_PATH.open("rb") as f:
        levels = tomllib.load(f)["risk"]["confidence_levels"]
    assert 0.975 in levels
    assert all(0.0 < a < 1.0 for a in levels)
