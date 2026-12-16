"""Train the v1 meta-classifier on stored BTC tick data.

Usage:
    python -m scripts.train_meta_v1 --hours 24

Pipeline:
    1. Load BTC ticks, build dollar bars.
    2. Generate primary signals via mean_reversion(window=40, k_sigma=1.5).
    3. Extract features at each signal event; compute realized labels.
    4. Time-order split: 60% train, 20% calibration, 20% validation.
       (Strict time order - never look at future data.)
    5. Train LightGBM, fit calibrators, pick the best.
    6. Print Brier scores, ECE, feature importance, calibration verdict.

This is v1: predicts whether the primary signal is *directionally* correct.
v2 (after Kalshi orderbook data accumulates): predict whether the bet is
*monetizable* on Kalshi after fees + spread.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.backtest.directional import mean_reversion_signal
from src.data.bars import dollar_bars
from src.data.tick_store import TickStore
from src.features.engineering import FeatureVector, extract_feature_dataset
from src.models.meta_classifier import MetaClassifier

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-path", type=Path, default=Path("data"))
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--dollar-threshold", type=float, default=50_000.0)
    p.add_argument("--window", type=int, default=40)
    p.add_argument("--k-sigma", type=float, default=1.5)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Data
    store = TickStore(args.base_path, exchange="coinbase", product="BTC-USD")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=args.hours)
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    if ticks.empty:
        console.print("[red]No ticks. Run backfill first.[/]")
        return
    bars = dollar_bars(ticks, args.dollar_threshold)
    console.print(f"[cyan]Loaded {len(bars)} dollar bars[/]")

    # 2. Primary signal
    closes = bars.set_index("close_ts")["close"]
    signal = mean_reversion_signal(closes, window=args.window, k_sigma=args.k_sigma)

    # 3. Feature dataset
    df = extract_feature_dataset(bars, signal)
    console.print(f"[cyan]Built dataset: {len(df)} signal events with features[/]")
    if len(df) < 100:
        console.print("[red]Not enough events for meaningful train. Need more data.[/]")
        return

    # 4. Time-ordered split: 60/20/20
    df = df.sort_values("ts").reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.6)
    n_cal = int(n * 0.2)
    train = df.iloc[:n_train]
    cal = df.iloc[n_train : n_train + n_cal]
    val = df.iloc[n_train + n_cal :]

    feat_cols = FeatureVector.column_names()

    # Class balance check
    pos_train = float(train["label"].mean())
    pos_cal = float(cal["label"].mean())
    pos_val = float(val["label"].mean())
    console.print(
        f"[cyan]Split sizes:[/] train={len(train)} (pos={pos_train:.3f}) | "
        f"cal={len(cal)} (pos={pos_cal:.3f}) | val={len(val)} (pos={pos_val:.3f})"
    )

    # 5. Train
    clf = MetaClassifier(feature_names=feat_cols)
    result = clf.fit(
        train[feat_cols], train["label"].to_numpy(),
        cal[feat_cols], cal["label"].to_numpy(),
        val[feat_cols], val["label"].to_numpy(),
    )

    # 6. Report
    console.print("\n[bold]Calibration verdict:[/]")
    t = Table()
    for col in ("variant", "Brier", "ECE"):
        t.add_column(col)
    t.add_row("base (raw)", f"{result.base_brier:.4f}", f"{result.base_ece:.4f}")
    t.add_row("Platt scaling", f"{result.platt_brier:.4f}", f"{result.platt_ece:.4f}")
    t.add_row("Isotonic regression", f"{result.isotonic_brier:.4f}", f"{result.isotonic_ece:.4f}")
    console.print(t)
    console.print(f"[bold green]Selected calibrator: {result.calibrator_chosen}[/]")

    console.print("\n[bold]Feature importance (normalized):[/]")
    imp = sorted(result.feature_importances.items(), key=lambda kv: -kv[1])
    t2 = Table()
    t2.add_column("feature"); t2.add_column("importance")
    for k, v in imp:
        t2.add_row(k, f"{v:.4f}")
    console.print(t2)

    # 7. Validation set: probability distribution + threshold sweep
    val_probs = clf.predict_proba(val[feat_cols])
    val_labels = val["label"].to_numpy()
    unfiltered_acc = float(val_labels.mean())

    console.print("\n[bold]Validation probability distribution:[/]")
    quantiles = np.quantile(val_probs, [0.05, 0.25, 0.5, 0.75, 0.95])
    t_dist = Table()
    for col in ("p5", "p25", "median", "p75", "p95", "min", "max"):
        t_dist.add_column(col)
    t_dist.add_row(*[f"{x:.3f}" for x in [
        quantiles[0], quantiles[1], quantiles[2], quantiles[3], quantiles[4],
        float(val_probs.min()), float(val_probs.max()),
    ]])
    console.print(t_dist)

    spread = float(val_probs.max() - val_probs.min())
    console.print(f"  Probability spread: [yellow]{spread:.3f}[/]"
                  + ("  (narrow - model can't discriminate much)" if spread < 0.10
                     else "  (wide enough to discriminate)" if spread > 0.20
                     else ""))

    console.print(f"\n[bold]Threshold sweep on validation set "
                  f"(unfiltered baseline = {unfiltered_acc:.3f}):[/]")
    t_sweep = Table()
    for col in ("threshold", "n_kept", "% kept", "hit-rate", "lift"):
        t_sweep.add_column(col)

    best_lift = -1.0
    best_threshold = None
    for threshold in np.arange(0.40, 0.81, 0.02):
        keep = val_probs > threshold
        n_kept = int(keep.sum())
        if n_kept < 20:   # don't report tiny samples
            t_sweep.add_row(f"{threshold:.2f}", str(n_kept), f"{n_kept/len(val):.1%}",
                            "-", "-")
            continue
        kept_acc = float(val_labels[keep].mean())
        lift = kept_acc - unfiltered_acc
        marker = " *" if lift > best_lift else ""
        if lift > best_lift:
            best_lift = lift
            best_threshold = threshold
        t_sweep.add_row(
            f"{threshold:.2f}", str(n_kept), f"{n_kept/len(val):.1%}",
            f"{kept_acc:.3f}", f"{lift:+.3f}{marker}",
        )
    console.print(t_sweep)

    console.print()
    if best_threshold is None or best_lift <= 0.005:
        console.print(
            "[bold red]No threshold gives meaningful lift over unfiltered.[/] "
            "The meta-classifier has not learned to discriminate winning signals "
            "from losing ones with these features and this sample size."
        )
    else:
        console.print(
            f"[bold green]Best threshold: {best_threshold:.2f}, lift {best_lift:+.3f}[/]"
        )
        if best_lift < 0.02:
            console.print(
                "[yellow]Lift is small (<2%). Could be noise - re-evaluate when more data exists.[/]"
            )


if __name__ == "__main__":
    main()
