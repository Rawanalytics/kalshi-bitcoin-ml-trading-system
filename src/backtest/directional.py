"""Directional-accuracy backtest - does the strategy point the right way?

This is a lightweight, intentionally limited backtest. It bypasses the Kalshi
orderbook simulation entirely and answers one question:

    When the strategy fires a 'YES' (predict up) signal, does BTC actually
    move up over the next N minutes? When it fires 'NO', does it go down?

Why this simplification: the directional question is a NECESSARY condition for
edge. If the signal's directional accuracy is at or below 50%, the strategy
can't make money on Kalshi at any spread or fee level. If it's meaningfully
above 50%, the question becomes monetization (does the edge survive Kalshi
spread + fees), which the full backtester answers later.

What it does NOT account for:
    - Kalshi bid/ask spread eating edge
    - Fees
    - Implied probability of the YES quote at signal time (we just compare to
      the actual realized direction, not to whatever Kalshi was pricing)
    - Slippage / queue position

Output:
    DirectionalResult with hit_rate, n_signals, n_skipped_bars, mean_return,
    sharpe_of_returns_in_target_window. Plus a hit_rate confidence interval
    via the binomial test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.data.bars import dollar_bars
from src.features.cusum import cusum_filter


# Signal: takes a sequence of bar closes, returns +1 (up bet) / -1 (down bet)
# at each event time. None means no bet at this point.
SignalFn = Callable[[pd.Series], pd.Series]


@dataclass
class DirectionalResult:
    strategy: str
    n_bars: int
    n_signals: int
    n_wins: int
    n_losses: int
    n_ties: int
    hit_rate: float | None       # wins / (wins + losses), excludes ties
    hit_rate_ci_low: float | None    # 95% binomial CI
    hit_rate_ci_high: float | None
    mean_return_bps: float        # mean realized return in the prediction direction (bps)
    sharpe_of_returns: float | None
    pvalue_vs_50_50: float | None  # one-sided binomial test


def momentum_cusum_signal(closes: pd.Series, *, h: float = 0.001, lookback: int = 8) -> pd.Series:
    """Reproduce the MomentumCusum strategy's signal: bet UP when CUSUM fires up, DOWN when down."""
    log_returns = np.log(closes).diff().dropna()
    s_pos = 0.0
    s_neg = 0.0
    out = pd.Series(0, index=closes.index, dtype=int)
    for ts, r in log_returns.items():
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        if s_neg < -h:
            out.at[ts] = -1
            s_neg = 0.0
        elif s_pos > h:
            out.at[ts] = 1
            s_pos = 0.0
    return out


def mean_reversion_signal(closes: pd.Series, *, window: int = 20, k_sigma: float = 1.5) -> pd.Series:
    """Bet AGAINST the deviation when |z-score| > k_sigma."""
    out = pd.Series(0, index=closes.index, dtype=int)
    rolling_mean = closes.rolling(window).mean()
    rolling_std = closes.rolling(window).std()
    z = (closes - rolling_mean) / rolling_std
    out[z > k_sigma] = -1
    out[z < -k_sigma] = 1
    return out


def random_signal(closes: pd.Series, *, seed: int = 42) -> pd.Series:
    """Coin-flip baseline. Should hit ~50% by definition."""
    rng = np.random.default_rng(seed)
    out = pd.Series(rng.choice([-1, 1], size=len(closes)), index=closes.index)
    return out


def evaluate(
    bars: pd.DataFrame,
    signal: pd.Series,
    *,
    horizon_minutes: int = 15,
    strategy: str = "unknown",
) -> DirectionalResult:
    """For each non-zero signal, compare close at signal time to close N minutes later."""
    if bars.empty or signal.eq(0).all():
        return DirectionalResult(
            strategy=strategy, n_bars=len(bars), n_signals=0,
            n_wins=0, n_losses=0, n_ties=0, hit_rate=None,
            hit_rate_ci_low=None, hit_rate_ci_high=None,
            mean_return_bps=0.0, sharpe_of_returns=None,
            pvalue_vs_50_50=None,
        )

    bars = bars.sort_values("close_ts").reset_index(drop=True)
    bar_ts = pd.to_datetime(bars["close_ts"], utc=True)
    bar_close = bars["close"].astype(float).values

    horizon = pd.Timedelta(minutes=horizon_minutes)

    wins = losses = ties = 0
    returns_in_dir = []

    for i, ts in enumerate(bar_ts):
        sig = int(signal.iloc[i]) if i < len(signal) else 0
        if sig == 0:
            continue
        # Find the first bar whose close_ts >= ts + horizon
        target_ts = ts + horizon
        future_idx = bar_ts.searchsorted(target_ts)
        if future_idx >= len(bars):
            continue   # not enough future data
        future_price = bar_close[future_idx]
        actual_dir = np.sign(future_price - bar_close[i])
        if actual_dir == 0:
            ties += 1
            continue
        ret = (future_price - bar_close[i]) / bar_close[i]
        returns_in_dir.append(ret * sig)   # positive when our direction is right
        if sig == actual_dir:
            wins += 1
        else:
            losses += 1

    n_signals = wins + losses + ties
    if wins + losses == 0:
        return DirectionalResult(
            strategy=strategy, n_bars=len(bars), n_signals=n_signals,
            n_wins=wins, n_losses=losses, n_ties=ties, hit_rate=None,
            hit_rate_ci_low=None, hit_rate_ci_high=None,
            mean_return_bps=0.0, sharpe_of_returns=None,
            pvalue_vs_50_50=None,
        )

    hit_rate = wins / (wins + losses)
    # Wilson 95% CI for binomial
    n = wins + losses
    z = 1.96
    denom = 1 + z * z / n
    center = (hit_rate + z * z / (2 * n)) / denom
    margin = z * np.sqrt(hit_rate * (1 - hit_rate) / n + z * z / (4 * n * n)) / denom

    returns_arr = np.array(returns_in_dir)
    mean_ret_bps = float(returns_arr.mean() * 1e4) if len(returns_arr) else 0.0
    sd = returns_arr.std(ddof=1) if len(returns_arr) > 1 else None
    sharpe = float(returns_arr.mean() / sd * np.sqrt(len(returns_arr))) if sd and sd > 0 else None

    # One-sided binomial: P(>= wins | p=0.5)
    pvalue = float(stats.binomtest(wins, wins + losses, p=0.5, alternative="greater").pvalue)

    return DirectionalResult(
        strategy=strategy, n_bars=len(bars), n_signals=n_signals,
        n_wins=wins, n_losses=losses, n_ties=ties, hit_rate=hit_rate,
        hit_rate_ci_low=float(center - margin), hit_rate_ci_high=float(center + margin),
        mean_return_bps=mean_ret_bps, sharpe_of_returns=sharpe,
        pvalue_vs_50_50=pvalue,
    )
