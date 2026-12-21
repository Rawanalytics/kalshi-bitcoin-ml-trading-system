"""Feature extraction for the meta-labeling LightGBM (v1 setup).

For each primary-signal event, we extract a fixed feature vector from the
trailing dollar bars. The meta-classifier learns which feature combinations
predict "primary signal will be correct" from training data.

Feature classes here (intentionally simple v1 set, ~12 features):

    Returns (price-level information):
        ret_1, ret_3, ret_5, ret_10  - log returns over the last N bars

    Volatility (uncertainty regime):
        vol_10, vol_30  - EWMA std of bar-level returns

    Z-scores (deviation from rolling mean at different lookbacks):
        z_10, z_30, z_60  - current price z-score over windows

    Activity:
        volume_ratio_10  - current bar's dollar volume vs trailing mean

    Cyclical time features:
        hour_sin, hour_cos  - hour of UTC day, encoded so 23:59 -> 00:00 is continuous

    Context:
        primary_signal  - the primary's bet direction (+1 long, -1 short)

We expect a baseline LightGBM trained on these features to:
    - Identify regimes where mean reversion fails (high vol, long-running trends)
    - Filter out signals whose features don't match the historical "winning" pattern
    - Output calibrated probabilities P(primary signal correct)

The set is deliberately small. Bigger feature sets without theory invite
overfitting (AFML Ch 8/11). We add features only if v1's importance plot
shows real lift from existing ones.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


# Number of trailing bars required to compute the largest-window feature.
MIN_HISTORY_BARS = 60


@dataclass(frozen=True)
class FeatureVector:
    ts: pd.Timestamp
    ret_1: float
    ret_3: float
    ret_5: float
    ret_10: float
    vol_10: float
    vol_30: float
    z_10: float
    z_30: float
    z_60: float
    volume_ratio_10: float
    hour_sin: float
    hour_cos: float
    primary_signal: int

    def to_array(self) -> np.ndarray:
        """Return feature values as a 1D numpy array in fixed column order."""
        return np.array([
            self.ret_1, self.ret_3, self.ret_5, self.ret_10,
            self.vol_10, self.vol_30,
            self.z_10, self.z_30, self.z_60,
            self.volume_ratio_10,
            self.hour_sin, self.hour_cos,
            float(self.primary_signal),
        ])

    @classmethod
    def column_names(cls) -> list[str]:
        return [
            "ret_1", "ret_3", "ret_5", "ret_10",
            "vol_10", "vol_30",
            "z_10", "z_30", "z_60",
            "volume_ratio_10",
            "hour_sin", "hour_cos",
            "primary_signal",
        ]


def extract_features(
    bars: pd.DataFrame,
    idx: int,
    primary_signal: int,
) -> FeatureVector | None:
    """Extract the feature vector at bar position `idx`.

    Returns None if there isn't enough history (idx < MIN_HISTORY_BARS).

    :param bars: DataFrame sorted by close_ts ascending, columns include
        'close', 'dollar_volume', 'close_ts'.
    :param idx: integer position into bars where the signal fired.
    :param primary_signal: +1 if the primary bets up, -1 if down.
    """
    if idx < MIN_HISTORY_BARS:
        return None
    if not (-1 <= primary_signal <= 1) or primary_signal == 0:
        return None

    closes = bars["close"].to_numpy(dtype=float)
    volumes = bars["dollar_volume"].to_numpy(dtype=float)
    ts = pd.Timestamp(bars["close_ts"].iloc[idx])

    # Log returns at different horizons (handle log(non-positive) defensively)
    def lr(i: int, lookback: int) -> float:
        prev = closes[i - lookback]
        cur = closes[i]
        if prev <= 0 or cur <= 0:
            return 0.0
        return float(np.log(cur / prev))

    ret_1 = lr(idx, 1)
    ret_3 = lr(idx, 3)
    ret_5 = lr(idx, 5)
    ret_10 = lr(idx, 10)

    # Bar-level returns for vol calculation
    bar_returns = np.diff(np.log(np.maximum(closes[max(0, idx - 60):idx + 1], 1e-12)))
    vol_10 = float(np.std(bar_returns[-10:], ddof=1)) if len(bar_returns) >= 10 else 0.0
    vol_30 = float(np.std(bar_returns[-30:], ddof=1)) if len(bar_returns) >= 30 else 0.0

    # Rolling z-scores
    def zscore(i: int, window: int) -> float:
        slice_ = closes[i - window + 1:i + 1]
        sd = float(np.std(slice_, ddof=1))
        if sd == 0:
            return 0.0
        return float((closes[i] - np.mean(slice_)) / sd)

    z_10 = zscore(idx, 10)
    z_30 = zscore(idx, 30)
    z_60 = zscore(idx, 60)

    # Volume regime
    cur_vol = volumes[idx]
    avg_vol_10 = float(np.mean(volumes[idx - 10:idx])) if idx >= 10 else cur_vol
    volume_ratio_10 = cur_vol / avg_vol_10 if avg_vol_10 > 0 else 1.0

    # Cyclical time-of-day encoding
    hour = ts.hour + ts.minute / 60.0
    hour_sin = float(np.sin(2 * np.pi * hour / 24))
    hour_cos = float(np.cos(2 * np.pi * hour / 24))

    return FeatureVector(
        ts=ts,
        ret_1=ret_1, ret_3=ret_3, ret_5=ret_5, ret_10=ret_10,
        vol_10=vol_10, vol_30=vol_30,
        z_10=z_10, z_30=z_30, z_60=z_60,
        volume_ratio_10=volume_ratio_10,
        hour_sin=hour_sin, hour_cos=hour_cos,
        primary_signal=int(primary_signal),
    )


def extract_feature_dataset(
    bars: pd.DataFrame,
    signal_series: pd.Series,
    horizon_bars: int = None,
) -> pd.DataFrame:
    """Build a (features, label) DataFrame across all non-zero signal events.

    Label = 1 if the primary signal would have been directionally correct
    over the next `horizon_minutes`. We use the simplest realized-direction
    label here; richer labels (triple barrier, Kalshi-implied) can be added
    later via separate functions.

    :returns: DataFrame with feature columns + 'label' + 'primary_signal' + 'ts'.
        Rows where features couldn't be extracted (insufficient history) are
        dropped automatically.
    """
    bars = bars.sort_values("close_ts").reset_index(drop=True)
    closes = bars["close"].to_numpy(dtype=float)
    bar_ts = pd.to_datetime(bars["close_ts"], utc=True)

    horizon = pd.Timedelta(minutes=15) if horizon_bars is None else None

    rows: list[dict] = []
    for i in range(len(bars)):
        sig = int(signal_series.iloc[i]) if i < len(signal_series) else 0
        if sig == 0:
            continue
        feats = extract_features(bars, i, sig)
        if feats is None:
            continue
        # Find the future bar index for label
        if horizon is not None:
            future_t = bar_ts.iloc[i] + horizon
            future_idx = bar_ts.searchsorted(future_t)
            if future_idx >= len(bars):
                continue
        else:
            future_idx = i + horizon_bars
            if future_idx >= len(bars):
                continue
        # Direction realized
        realized = int(np.sign(closes[future_idx] - closes[i]))
        if realized == 0:
            continue
        label = int(sig == realized)
        row = asdict(feats)
        row["label"] = label
        row["realized_dir"] = realized
        rows.append(row)

    return pd.DataFrame(rows)
