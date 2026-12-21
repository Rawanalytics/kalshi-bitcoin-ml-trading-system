"""Save the production v12 model for paper trading inference.

Loads all 5 per-fold caches written by `train_mispricing_v12.py --cache-dir data/v12_cache`,
concatenates the per-fold test_dfs (which together cover the full dataset since each
test set is disjoint by design), trains a fresh LightGBM with the same hyperparams v12
used in each fold, and pickles the trained model + the FEATURE_COLS list to disk.

Why this is needed: v12's main loop trains 5 separate fold models and never persists
any of them. For paper trading we need a single model trained on the full available
data (no holdout - paper trading IS the holdout). Concatenating fold test sets gives
us back the full input distribution.

Output:
    data/v12_model.pkl - dict with keys:
        "model": fitted LGBMClassifier
        "feature_cols": list of feature column names in the order used at fit time
        "trained_on": dict with {n_rows, label_no_wins_rate, train_ts}
        "v12_config": dict with the LGBM hyperparams (so paper trading can verify match)
        "production_strategy": dict with the production cell parameters
                               (fee_mode, conf_thresh, buffer, tb_cfg) selected from v12

Run:
    .venv/bin/python -m scripts.save_v12_production_model
    Expected runtime: ~3-10 minutes (LightGBM on 3.3M rows + sample weights).
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

console = Console(width=120)


def main(cache_dir: str, model_out: str, n_folds: int = 5) -> None:
    # Import v12's helpers - keeps us aligned with what v12 actually trained on.
    # We inherit FEATURE_COLS, compute_sample_weights, and lgb hyperparams from v12.
    from scripts.train_mispricing_v12 import FEATURE_COLS, compute_sample_weights
    import lightgbm as lgb

    cache_path = Path(cache_dir)
    if not cache_path.is_dir():
        console.print(f"[red]Cache dir not found: {cache_path}[/]")
        sys.exit(1)

    console.print(f"[bold]Loading {n_folds} v12 fold caches from {cache_path}[/]")
    test_dfs = []
    for k in range(1, n_folds + 1):
        p = cache_path / f"fold_{k}.pkl"
        if not p.is_file():
            console.print(f"  [red]Missing cache: {p}[/]")
            sys.exit(1)
        t0 = time.monotonic()
        with open(p, "rb") as f:
            data = pickle.load(f)
        td = data["test_df"]
        console.print(
            f"  fold {k}: {len(td):,} rows  "
            f"label_no_wins rate={td['label_no_wins'].mean():.3f}  "
            f"loaded in {time.monotonic() - t0:.1f}s"
        )
        test_dfs.append(td)

    # Concatenate. v12 split data via purged_kfold so test sets are disjoint
    # and together (modulo a small purged set) reconstruct the input distribution.
    full_df = pd.concat(test_dfs, axis=0, ignore_index=True)
    full_df = full_df.sort_values("signal_ts").reset_index(drop=True)
    console.print(
        f"\n[bold]Full reconstructed dataset:[/]  {len(full_df):,} rows  "
        f"label_no_wins rate={full_df['label_no_wins'].mean():.3f}  "
        f"signal_ts range: {full_df['signal_ts'].min()} -> {full_df['signal_ts'].max()}"
    )

    # Verify all feature columns are present
    missing = [c for c in FEATURE_COLS if c not in full_df.columns]
    if missing:
        console.print(f"[red]Missing feature cols in cache: {missing}[/]")
        sys.exit(1)

    X = full_df[FEATURE_COLS].to_numpy(dtype=float)
    y = full_df["label_no_wins"].to_numpy()

    console.print(f"\n[bold]Computing sample weights (AFML Ch4)...[/]")
    weights = compute_sample_weights(full_df)
    console.print(f"  weights: mean={weights.mean():.3f} std={weights.std():.3f}")

    # Same hyperparams v12 used per-fold
    lgb_params = dict(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=30,
        verbose=-1,
    )
    console.print(
        f"\n[bold]Training LightGBM[/] on {len(X):,} rows x {len(FEATURE_COLS)} features..."
    )
    console.print(f"  hyperparams: {lgb_params}")

    model = lgb.LGBMClassifier(**lgb_params)
    t0 = time.monotonic()
    model.fit(X, y, sample_weight=weights)
    train_secs = time.monotonic() - t0
    console.print(f"  trained in {train_secs:.1f}s")

    # Sanity check: predict on training data, report rough log-loss
    p = model.predict_proba(X)[:, 1]
    eps = 1e-12
    p_clipped = np.clip(p, eps, 1 - eps)
    train_ll = float(-np.average(
        y * np.log(p_clipped) + (1 - y) * np.log(1 - p_clipped),
        weights=weights,
    ))
    console.print(f"  in-sample log-loss: {train_ll:.4f}")

    # Top 5 importances for sanity
    fi = model.feature_importances_
    top = sorted(zip(FEATURE_COLS, fi), key=lambda x: -x[1])[:8]
    console.print(f"\n[bold]Top 8 features by raw importance:[/]")
    for name, imp in top:
        console.print(f"  {name:<32} {imp}")

    # Production strategy parameters (from v12 verdict - buffer=0.05 is the
    # 5/5-fold-positive cell at maker fees + conf_thresh=0.15)
    production_strategy = {
        "fee_mode": "maker",
        "conf_thresh": 0.15,
        "buffer": 0.05,
        "tb_cfg_name": "HTS-ish",
        "tb_tp_k_sigma": 99.0,
        "tb_sl_k_sigma": 99.0,
        "tb_time_cap_min": 15.0,
        "expected_mean_pnl_cents": 2.45,
        "v12_fold_pnls": [0.05, 4.20, None, None, None],  # min/max from table; full not in cache
        "v12_n_pos_folds": "5/5",
        "v12_deflated_sharpe": 10.29,
        "v12_deflated_prob": 1.00,
    }

    out = {
        "model": model,
        "feature_cols": list(FEATURE_COLS),
        "trained_on": {
            "n_rows": int(len(full_df)),
            "label_no_wins_rate": float(y.mean()),
            "train_ts": pd.Timestamp.now(tz="UTC").isoformat(),
            "ts_range": (
                str(full_df["signal_ts"].min()),
                str(full_df["signal_ts"].max()),
            ),
            "in_sample_log_loss": train_ll,
        },
        "v12_config": lgb_params,
        "production_strategy": production_strategy,
    }
    os.makedirs(os.path.dirname(model_out) or ".", exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(out, f)
    sz_mb = os.path.getsize(model_out) / (1024 * 1024)
    console.print(
        f"\n[bold green]OK Saved model to {model_out}[/]  ({sz_mb:.1f} MB)\n"
        f"  Use in paper trading: load this pickle, call model.predict_proba(X) where\n"
        f"  X is in the column order of `feature_cols`."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default="data/v12_cache",
                    help="Directory with v12 fold cache pkls.")
    ap.add_argument("--model-out", type=str, default="data/v12_model.pkl",
                    help="Where to save the trained production model.")
    ap.add_argument("--n-folds", type=int, default=5,
                    help="Number of fold caches to load.")
    args = ap.parse_args()
    main(cache_dir=args.cache_dir, model_out=args.model_out, n_folds=args.n_folds)
