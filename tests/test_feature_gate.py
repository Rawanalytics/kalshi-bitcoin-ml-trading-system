"""Unit tests for the feature-warmup gate (LIVE_MIN_FEATURES_REAL).

The gate suppresses REAL order emission when too few of the v12 model's 64
features are non-NaN - i.e. on cold, NaN-heavy vectors that occur in the first
minutes after each ~15-min market relaunch, before warmup-dependent features
(whale, cross-venue, rolling) fill in. The model was trained on full-history
feature values, so trading those cold vectors means extrapolating on inputs it
never saw in training.

Note: the 8 orderbook features (ob_*) are NaN by design even when fully warm
(they were NaN-imputed in training too), so the achievable max n_real is ~56,
not 64. Thresholds must be chosen relative to that - which is exactly why this
is an env-tunable knob to be calibrated on paper, not a hardcoded constant.
"""

from src.strategies.v12_model import _feature_gate_blocks


def test_gate_disabled_by_default():
    # min_features_real = 0 -> never blocks, regardless of n_real
    assert _feature_gate_blocks(0, 0) is False
    assert _feature_gate_blocks(0, 64) is False


def test_gate_blocks_cold_vector():
    # threshold 45, only 30 real features -> blocked
    assert _feature_gate_blocks(45, 30) is True


def test_gate_allows_warm_vector():
    # threshold 45, 50 real features -> allowed
    assert _feature_gate_blocks(45, 50) is False


def test_gate_boundary_inclusive():
    # exactly at threshold -> allowed (n_real is not < min)
    assert _feature_gate_blocks(45, 45) is False
    # one below -> blocked
    assert _feature_gate_blocks(45, 44) is True


def test_gate_negative_threshold_disabled():
    # defensive: negative threshold behaves like disabled
    assert _feature_gate_blocks(-1, 0) is False
    assert _feature_gate_blocks(-5, 10) is False
