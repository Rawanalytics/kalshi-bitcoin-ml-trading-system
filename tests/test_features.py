"""Verify feature extraction produces sane values and rejects insufficient history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineering import (
    MIN_HISTORY_BARS,
    FeatureVector,
    extract_feature_dataset,
    extract_features,
)


def make_bars(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-04-30", periods=n, freq="2min")
    closes = 50_000 + np.cumsum(rng.normal(0, 30, size=n))
    return pd.DataFrame({
        "close_ts": ts,
        "open": closes,
        "high": closes + 5,
        "low": closes - 5,
        "close": closes,
        "volume": np.full(n, 1.0),
        "dollar_volume": np.full(n, 50_000.0),
        "n_ticks": np.full(n, 100),
    })


def test_extract_features_returns_none_for_insufficient_history() -> None:
    bars = make_bars(20)
    assert extract_features(bars, idx=5, primary_signal=1) is None


def test_extract_features_returns_full_vector() -> None:
    bars = make_bars(150)
    fv = extract_features(bars, idx=100, primary_signal=1)
    assert isinstance(fv, FeatureVector)
    arr = fv.to_array()
    assert len(arr) == len(FeatureVector.column_names())
    assert not np.isnan(arr).any()


def test_zero_signal_rejected() -> None:
    bars = make_bars(150)
    assert extract_features(bars, idx=100, primary_signal=0) is None


def test_hour_encoding_is_cyclical() -> None:
    bars = make_bars(150)
    fv = extract_features(bars, idx=100, primary_signal=1)
    # sin^2 + cos^2 should be ~1
    assert abs(fv.hour_sin ** 2 + fv.hour_cos ** 2 - 1.0) < 1e-6


def test_extract_feature_dataset_filters_no_signal_rows() -> None:
    bars = make_bars(200)
    # Signal: fire +1 at every other bar
    sig = pd.Series([0] * 200)
    sig.iloc[100] = 1
    sig.iloc[120] = -1
    sig.iloc[140] = 1
    df = extract_feature_dataset(bars, sig)
    # We expect at most 3 rows; might be fewer if horizon goes past end
    assert len(df) <= 3
    if len(df) > 0:
        assert "label" in df.columns
        assert "primary_signal" in df.columns
        assert df["primary_signal"].abs().max() <= 1


def test_feature_dataset_label_is_binary() -> None:
    bars = make_bars(200)
    sig = pd.Series([0] * 200)
    sig.iloc[100:110] = 1
    df = extract_feature_dataset(bars, sig)
    if len(df) > 0:
        assert set(df["label"].unique()).issubset({0, 1})
