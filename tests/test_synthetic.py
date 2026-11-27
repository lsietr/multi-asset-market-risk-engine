"""Synthetic data: reproducible, labelled, and statistically as specified."""

import numpy as np
import pandas as pd

from risk_engine.synthetic import (
    ILLUSTRATIVE_CORRELATION,
    ILLUSTRATIVE_ANNUAL_VOL,
    generate_synthetic_prices,
    synthetic_market_data,
    write_synthetic_dataset,
)


def test_same_seed_same_data():
    pd.testing.assert_frame_equal(generate_synthetic_prices(50, seed=1), generate_synthetic_prices(50, seed=1))


def test_different_seed_different_data():
    assert not generate_synthetic_prices(50, seed=1).equals(generate_synthetic_prices(50, seed=2))


def test_always_labelled_synthetic():
    md = synthetic_market_data(n_days=20)
    assert md.is_synthetic is True
    assert "SYNTHETIC" in md.source


def test_shape_and_positivity():
    p = generate_synthetic_prices(100)
    assert p.shape == (101, 5) and (p > 0).all().all()
    assert (p.iloc[0] == 100.0).all()


def test_illustrative_correlation_is_valid():
    c = ILLUSTRATIVE_CORRELATION.to_numpy()
    assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() > 0


def test_sample_moments_match_specification():
    """With 20,000 days the sample estimates must be close to the inputs."""
    lr = synthetic_market_data(n_days=20_000, seed=3).log_returns
    np.testing.assert_allclose(lr.corr().to_numpy(), ILLUSTRATIVE_CORRELATION.to_numpy(), atol=0.03)
    np.testing.assert_allclose(lr.std() * np.sqrt(252), ILLUSTRATIVE_ANNUAL_VOL, rtol=0.03)


def test_written_file_is_labelled(tmp_path):
    path = write_synthetic_dataset(30, seed=5, directory=tmp_path)
    assert path.name.startswith("SYNTHETIC_")
    assert path.read_text().startswith("# SYNTHETIC DATA")
