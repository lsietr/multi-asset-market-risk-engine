"""Input validation: every invalid input must raise, never be silently fixed."""

import math

import numpy as np
import pandas as pd
import pytest

from risk_engine.config import (
    load_config,
    validate_confidence_level,
    validate_date_range,
    validate_portfolio_value,
    validate_weights,
    validate_window,
)
from risk_engine.exceptions import ConfigError


class TestWeights:
    def test_valid_weights_returned_as_float_series(self):
        w = validate_weights({"SPY": 0.4, "IEF": 0.25, "VGK": 0.15, "GLD": 0.1, "EEM": 0.1})
        assert isinstance(w, pd.Series)
        assert math.isclose(w.sum(), 1.0)
        assert w.dtype == float

    def test_numpy_scalars_accepted(self):
        w = validate_weights({"A": np.float64(0.5), "B": np.float32(0.5)})
        assert math.isclose(w.sum(), 1.0)

    @pytest.mark.parametrize(
        "weights, message",
        [
            ({}, "at least one"),
            ({"A": 0.5, "B": 0.4}, "sum to 1"),
            ({"A": 1.2, "B": -0.2}, "negative"),
            ({"A": float("nan"), "B": 1.0}, "finite"),
            ({"A": float("inf"), "B": 0.0}, "finite"),
            ({"A": "0.5", "B": 0.5}, "real number"),
            ({"A": True, "B": 0.0}, "real number"),
            ({"": 1.0}, "non-empty"),
            ({"A": 40, "B": 60}, "sum to 1"),  # percentages typed by mistake
        ],
    )
    def test_invalid_weights_raise(self, weights, message):
        with pytest.raises(ConfigError, match=message):
            validate_weights(weights)

    def test_weights_are_not_renormalised(self):
        with pytest.raises(ConfigError, match="not re-normalised"):
            validate_weights({"A": 0.3, "B": 0.3})

    def test_short_positions_allowed_only_when_requested(self):
        w = validate_weights({"A": 1.5, "B": -0.5}, allow_short=True)
        assert w["B"] == -0.5

    def test_duplicate_tickers_in_series_rejected(self):
        with pytest.raises(ConfigError, match="duplicate"):
            validate_weights(pd.Series([0.5, 0.5], index=["A", "A"]))


class TestScalars:
    @pytest.mark.parametrize("value", [0, -1, float("nan"), "1e6", None])
    def test_invalid_portfolio_value(self, value):
        with pytest.raises(ConfigError):
            validate_portfolio_value(value)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, 99, -0.5, float("nan")])
    def test_invalid_confidence_level(self, alpha):
        with pytest.raises(ConfigError):
            validate_confidence_level(alpha)

    @pytest.mark.parametrize("alpha", [0.95, 0.975, 0.99])
    def test_valid_confidence_levels(self, alpha):
        assert validate_confidence_level(alpha) == alpha

    @pytest.mark.parametrize("window", [1, 0, 2.5, True, "250"])
    def test_invalid_window(self, window):
        with pytest.raises(ConfigError):
            validate_window(window)

    def test_numpy_integer_window_accepted(self):
        assert validate_window(np.int64(250)) == 250

    def test_date_range(self):
        start, end = validate_date_range("2015-01-01", "latest")
        assert start == pd.Timestamp("2015-01-01") and end is None
        with pytest.raises(ConfigError, match="after"):
            validate_date_range("2020-01-01", "2019-01-01")
        with pytest.raises(ConfigError):
            validate_date_range("not-a-date")


class TestConfigFile:
    def test_default_config_loads_and_validates(self):
        cfg = load_config()
        assert math.isclose(cfg["portfolio"]["weights"].sum(), 1.0)
        assert cfg["portfolio"]["initial_value_usd"] == 1_000_000
        assert cfg["risk"]["confidence_levels"] == [0.95, 0.975, 0.99]
        assert cfg["data"]["end_date"] is None

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "nope.toml")

    def test_bad_weights_in_file_raise(self, tmp_path):
        text = (load_config.__globals__["DEFAULT_CONFIG_PATH"]).read_text()
        bad = text.replace("SPY = 0.40   # US equities", "SPY = 0.50   # US equities")
        path = tmp_path / "bad.toml"
        path.write_text(bad)
        with pytest.raises(ConfigError, match="sum to 1"):
            load_config(path)
