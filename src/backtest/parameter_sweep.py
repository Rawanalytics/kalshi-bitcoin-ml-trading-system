"""Parameter sweep with purged k-fold CV for the v1 strategies.

For each parameter combination, we:
    1. Generate signals on the full dataset using those parameters.
    2. Compute the realized 15-min direction at each signal (the label).
    3. Run purged k-fold CV: report mean hit rate across folds + std across folds.

A robust parameter combo has BOTH high mean hit rate AND low std. A combo
with high mean but high std is overfitting to a particular regime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.backtest.cv import purged_kfold_splits
from src.backtest.directional import (
    mean_reversion_signal,
    momentum_cusum_signal,
    random_signal,
)


@dataclass
class SweepResult:
    strategy: str
    params: dict
    n_signals: int
    overall_hit_rate: float | None
    cv_mean_hit_rate: float | None
    cv_std_hit_rate: float | None
    cv_min_hit_rate: float | None
    cv_max_hit_rate: float | None
    pvalue_vs_50: float | None


def _label_signal(
    bars: pd.DataFrame,
    signal: pd.Series,
    horizon_minutes: int,
) -> pd.DataFrame:
    """Attach a +1/-1 'realized' label to each non-zero signal row.

    Returns a DataFrame with columns: ts, signal, realized, correct.
    """
    bars = bars.sort_values("close_ts").reset_index(drop=True)
    ts = pd.to_datetime(bars["close_ts"], utc=True)
    close = bars["close"].astype(float).values
    horizon = pd.Timedelta(minutes=horizon_minutes)

    rows = []
    for i, t in enumerate(ts):
        sig = int(signal.iloc[i]) if i < len(signal) else 0
        if sig == 0:
            continue
        future_idx = ts.searchsorted(t + horizon)
        if future_idx >= len(bars):
            continue
        realized = int(np.sign(close[future_idx] - close[i]))
        if realized == 0:
            continue
        rows.append({
            "ts": t,
            "signal": sig,
            "realized": realized,
            "correct": int(sig == realized),
        })
    return pd.DataFrame(rows)


def evaluate_with_cv(
    bars: pd.DataFrame,
    signal: pd.Series,
    *,
    horizon_minutes: int = 15,
    n_folds: int = 5,
    embargo_minutes: int = 5,
    strategy: str = "unknown",
    params: dict | None = None,
) -> SweepResult:
    labeled = _label_signal(bars, signal, horizon_minutes)
    if labeled.empty:
        return SweepResult(
            strategy=strategy, params=params or {}, n_signals=0,
            overall_hit_rate=None, cv_mean_hit_rate=None, cv_std_hit_rate=None,
            cv_min_hit_rate=None, cv_max_hit_rate=None, pvalue_vs_50=None,
        )

    overall = float(labeled["correct"].mean())
    n = len(labeled)
    pvalue = float(stats.binomtest(int(labeled["correct"].sum()), n, p=0.5,
                                   alternative="greater").pvalue) if n >= 1 else None

    horizon = pd.Timedelta(minutes=horizon_minutes)
    embargo = pd.Timedelta(minutes=embargo_minutes)
    fold_hit_rates: list[float] = []

    for fold in purged_kfold_splits(
        labeled["ts"], n_folds=n_folds, horizon=horizon, embargo=embargo,
    ):
        if len(fold.test_idx) == 0:
            continue
        # We're evaluating a fixed strategy (no model fitting per fold), so
        # the train_idx isn't used here - but the CV split still gives us
        # K disjoint test sets that we evaluate on. Out-of-sample hit rate
        # is what we care about; purging is meaningful when we add ML in v2.
        sub = labeled.iloc[fold.test_idx]
        if len(sub) > 0:
            fold_hit_rates.append(float(sub["correct"].mean()))

    if not fold_hit_rates:
        return SweepResult(
            strategy=strategy, params=params or {}, n_signals=n,
            overall_hit_rate=overall, cv_mean_hit_rate=None, cv_std_hit_rate=None,
            cv_min_hit_rate=None, cv_max_hit_rate=None, pvalue_vs_50=pvalue,
        )

    arr = np.array(fold_hit_rates)
    return SweepResult(
        strategy=strategy, params=params or {}, n_signals=n,
        overall_hit_rate=overall,
        cv_mean_hit_rate=float(arr.mean()),
        cv_std_hit_rate=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        cv_min_hit_rate=float(arr.min()),
        cv_max_hit_rate=float(arr.max()),
        pvalue_vs_50=pvalue,
    )


def sweep_mean_reversion(
    bars: pd.DataFrame,
    *,
    k_sigma_grid=(1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
    window_grid=(10, 15, 20, 30, 40, 60),
    horizon_minutes: int = 15,
    n_folds: int = 5,
) -> list[SweepResult]:
    closes = bars.set_index("close_ts")["close"]
    out: list[SweepResult] = []
    for w in window_grid:
        for k in k_sigma_grid:
            sig = mean_reversion_signal(closes, window=w, k_sigma=k)
            res = evaluate_with_cv(
                bars, sig,
                horizon_minutes=horizon_minutes,
                n_folds=n_folds,
                strategy="mean_reversion",
                params={"window": w, "k_sigma": k},
            )
            out.append(res)
    return out


def sweep_momentum_cusum(
    bars: pd.DataFrame,
    *,
    h_grid=(0.0001, 0.0002, 0.0005, 0.001, 0.002),
    horizon_minutes: int = 15,
    n_folds: int = 5,
) -> list[SweepResult]:
    closes = bars.set_index("close_ts")["close"]
    out: list[SweepResult] = []
    for h in h_grid:
        sig = momentum_cusum_signal(closes, h=h)
        res = evaluate_with_cv(
            bars, sig,
            horizon_minutes=horizon_minutes,
            n_folds=n_folds,
            strategy="momentum_cusum",
            params={"h": h},
        )
        out.append(res)
    return out
