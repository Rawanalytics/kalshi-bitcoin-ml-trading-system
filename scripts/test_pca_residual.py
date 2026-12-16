"""Quick test of the PCA residual pipeline.

Loads the basket (BTC + whatever else is available), aligns returns, runs the
rolling PCA, and reports:
  1. How many residual observations we computed
  2. Distribution of residual_z (should be roughly N(0,1) if pipeline is correct)
  3. Hurst exponent of the residual series (mean reversion: H<0.5, trend: H>0.5)
  4. OU half-life estimate (residual reverts faster = shorter half-life = better)

If H<0.5 with reasonable half-life (1-30 bars), the residual mean-reverts and
we have a candidate signal. If H~0.5, residual is random walk; if H>0.5, trend.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.features.pca_residual import (
    load_basket_bars,
    align_returns,
    rolling_pca_residuals,
)

console = Console()


def hurst_exponent(series: np.ndarray, min_lag: int = 2, max_lag: int = 50) -> float:
    """Estimate Hurst exponent via the variance-of-lagged-difference method.

    H<0.5: mean-reverting / anti-persistent
    H~0.5: random walk
    H>0.5: trending / persistent
    """
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    if len(series) < max_lag + 10:
        return float("nan")
    lags = np.arange(min_lag, min(max_lag, len(series) // 2))
    tau = []
    for lag in lags:
        diff = series[lag:] - series[:-lag]
        if len(diff) > 1 and diff.std() > 0:
            tau.append(np.std(diff))
        else:
            tau.append(np.nan)
    tau = np.array(tau)
    valid = ~np.isnan(tau) & (tau > 0)
    if valid.sum() < 5:
        return float("nan")
    log_lags = np.log(lags[valid])
    log_tau = np.log(tau[valid])
    # Linear fit: log(tau) = H * log(lag) + const
    slope, _ = np.polyfit(log_lags, log_tau, 1)
    return float(slope)


def ou_half_life(series: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck half-life of mean reversion.

    Fits AR(1): x_t = phi * x_{t-1} + e
    Half-life = -ln(2) / ln(phi) if phi in (0, 1).
    Returns nan if process isn't mean-reverting (phi >= 1 or <= 0).
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < 30:
        return float("nan")
    x_lag = s[:-1]
    x_cur = s[1:]
    if x_lag.std() == 0:
        return float("nan")
    phi = float(np.cov(x_lag, x_cur, ddof=1)[0, 1] / np.var(x_lag, ddof=1))
    if not (0 < phi < 1):
        return float("nan")
    return float(-np.log(2) / np.log(phi))


def main() -> None:
    base = Path("data")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=72)

    products = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD"]
    console.print(f"[bold]Loading basket bars (72h, $50K dollar bars)...[/]")
    bars = load_basket_bars(base, products, start=start, end=end)
    console.print(f"  loaded {len(bars)} assets:")
    for p, b in bars.items():
        console.print(f"    {p}: {len(b):,} bars  ({b['close_ts'].min()} -> {b['close_ts'].max()})")

    if "BTC-USD" not in bars or len(bars) < 2:
        console.print("[red]Need at least BTC + 1 other asset to run PCA.[/]")
        return

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="5min", help="time grid (e.g. 1min, 5min, 15min)")
    ap.add_argument("--window", type=int, default=100, help="rolling window in bars")
    ap.add_argument("--k", type=int, default=1, help="PCA components")
    args, _ = ap.parse_known_args()

    console.print(f"\n[bold]Aligning returns onto {args.freq} regular grid...[/]")
    returns = align_returns(bars, freq=args.freq)
    console.print(f"  aligned matrix: {returns.shape[0]} rows x {returns.shape[1]} assets")

    console.print(f"\n[bold]Running rolling PCA (window={args.window}, k={args.k})...[/]")
    residuals = rolling_pca_residuals(returns, btc_col="BTC-USD", window=args.window, n_components=args.k)
    console.print(f"  computed {len(residuals)} residual observations")

    if residuals.empty:
        console.print("[red]No residuals - increase --hours or check data alignment.[/]")
        return

    # Quality stats
    console.print(f"\n[bold]Residual statistics:[/]")
    t = Table()
    t.add_column("metric")
    t.add_column("value")
    r = residuals["residual"].dropna()
    z = residuals["residual_z"].dropna()
    t.add_row("mean residual", f"{r.mean():+.6f}")
    t.add_row("stdev residual", f"{r.std():.6f}")
    t.add_row("residual_z mean", f"{z.mean():+.4f}")
    t.add_row("residual_z stdev", f"{z.std():.4f}")
    t.add_row("|z| > 1.5 fraction", f"{(z.abs() > 1.5).mean():.3f}")
    t.add_row("|z| > 2.0 fraction", f"{(z.abs() > 2.0).mean():.3f}")
    console.print(t)

    console.print(f"\n[bold]Mean-reversion diagnostics on residual series:[/]")
    h = hurst_exponent(r.to_numpy())
    hl = ou_half_life(r.to_numpy())
    interp = (
        "MEAN-REVERTING (good)" if h < 0.45
        else "random walk (no edge)" if 0.45 <= h <= 0.55
        else "TRENDING (bad - would mean cross-asset shocks persist)"
    )
    diag = Table()
    diag.add_column("metric")
    diag.add_column("value")
    diag.add_column("interpretation")
    diag.add_row("Hurst exponent (H)", f"{h:.3f}", interp)
    diag.add_row("OU half-life (bars)", f"{hl:.1f}" if not np.isnan(hl) else "-",
                 "shorter = faster mean reversion")
    console.print(diag)

    console.print(
        f"\n[dim]If Hurst < 0.45 AND half-life is 5-30 bars, the residual "
        f"genuinely mean-reverts and is a candidate signal. We then test edge "
        f"vs Kalshi's quote - same joint dataset pipeline as before, just "
        f"swapping the primary signal generator.[/]"
    )


if __name__ == "__main__":
    main()
