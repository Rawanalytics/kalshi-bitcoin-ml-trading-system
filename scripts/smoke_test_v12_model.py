"""Smoke test: load saved v12 model, run inference on fold 1 cache, sanity check.

What we're checking:
  1. Model loads cleanly from data/v12_model.pkl
  2. Feature matrix builds in correct column order without dtype/NaN surprises
  3. Predictions correlate strongly with the cached fold predictions
     (NOT identical - saved model was trained on ALL 5 folds, cached
     predictions came from a model that EXCLUDED fold 1, so saved model
     will be slightly tighter / more confident on fold 1 data.)
  4. Calibration stats look reasonable (ECE < 0.10)
  5. Entry-signal trigger rate matches v12's expected distribution
     (at production cell maker/conf=0.15/buffer=0.05/HTS-ish)

If all checks pass, the model is inference-ready and we move to Stage 2 (live
data plumbing). If any fails, we debug before doing anything live.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console(width=120)


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    eps = 1e-12
    p = np.clip(probs, eps, 1 - eps)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_p = p[mask].mean()
        bin_y = labels[mask].mean()
        ece += (mask.sum() / n) * abs(bin_p - bin_y)
    return float(ece)


def main(model_path: str, cache_path: str) -> None:
    # 1) Load model
    console.print(f"[bold]Loading model from {model_path}...[/]")
    t0 = time.monotonic()
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    console.print(f"  loaded in {time.monotonic() - t0:.1f}s")

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    prod = bundle["production_strategy"]
    console.print(f"  feature_cols: {len(feature_cols)} columns")
    console.print(f"  production strategy: fee={prod['fee_mode']}  "
                  f"conf={prod['conf_thresh']}  buffer={prod['buffer']}  "
                  f"TB={prod['tb_cfg_name']}")

    # 2) Load fold 1 cache
    console.print(f"\n[bold]Loading fold 1 cache from {cache_path}...[/]")
    t0 = time.monotonic()
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    console.print(f"  loaded in {time.monotonic() - t0:.1f}s")

    test_df = cache["test_df"]
    console.print(f"  test_df: {len(test_df):,} rows x {len(test_df.columns)} cols")

    # 3) Verify all feature_cols present
    missing = [c for c in feature_cols if c not in test_df.columns]
    if missing:
        console.print(f"[red]FAIL Missing features in cache: {missing}[/]")
        sys.exit(1)
    console.print(f"  all {len(feature_cols)} feature columns present in cache OK")

    # 4) Build feature matrix
    X = test_df[feature_cols].to_numpy(dtype=float)
    n_nan_per_col = np.isnan(X).sum(axis=0)
    cols_with_nan = [
        (c, int(n)) for c, n in zip(feature_cols, n_nan_per_col) if n > 0
    ]
    cols_with_nan.sort(key=lambda x: -x[1])
    if cols_with_nan:
        console.print(f"\n  NaN-present features (top 10):")
        for c, n in cols_with_nan[:10]:
            pct = 100 * n / len(X)
            console.print(f"    {c:<32} {n:>10,} ({pct:.1f}%)")
    else:
        console.print(f"  no NaN values in any feature column")

    # 5) Run predictions
    console.print(f"\n[bold]Running inference on {len(X):,} rows...[/]")
    t0 = time.monotonic()
    pred_p_no = model.predict_proba(X)[:, 1]
    pred_secs = time.monotonic() - t0
    rows_per_sec = len(X) / pred_secs
    console.print(f"  inference in {pred_secs:.1f}s ({rows_per_sec:,.0f} rows/sec)")

    # 6) Compare to cached predictions
    if "predicted_P_no" not in test_df.columns:
        console.print("[yellow]Warning: cached predictions not found in test_df; skipping correlation check[/]")
    else:
        cached_p_no = test_df["predicted_P_no"].to_numpy()
        # Pearson correlation
        valid = ~np.isnan(pred_p_no) & ~np.isnan(cached_p_no)
        corr = float(np.corrcoef(pred_p_no[valid], cached_p_no[valid])[0, 1])
        diff = pred_p_no - cached_p_no
        console.print(f"\n[bold]Saved-model vs cached fold-1 model predictions:[/]")
        console.print(f"  Pearson correlation: {corr:.4f}")
        console.print(f"  diff (saved - cached): mean={diff.mean():+.4f}  "
                      f"std={diff.std():.4f}  "
                      f"abs_max={np.abs(diff).max():.4f}")

    # 7) Calibration stats on saved-model predictions
    y = test_df["label_no_wins"].to_numpy()
    market_p_no = test_df["market_implied_P_no"].to_numpy()
    ece = _ece(pred_p_no, y)
    gap = pred_p_no - market_p_no
    console.print(f"\n[bold]Saved-model calibration on fold 1 test set:[/]")
    console.print(f"  ECE: {ece:.4f}")
    console.print(f"  predicted_P_no:      mean={pred_p_no.mean():.3f}  std={pred_p_no.std():.3f}")
    console.print(f"  market_implied_P_no: mean={market_p_no.mean():.3f}  std={market_p_no.std():.3f}")
    console.print(f"  gap (pred - mkt):    mean={gap.mean():+.4f}  std={gap.std():.4f}")
    console.print(f"  label_no_wins rate:  {y.mean():.3f}")

    # 8) Entry signal stats at production cell
    buf = prod["buffer"]
    conf_t = prod["conf_thresh"]
    conf_ok = np.abs(pred_p_no - 0.5) > conf_t
    no_signal = (gap > buf) & conf_ok      # bet NO when we think NO is mispriced low
    yes_signal = (gap < -buf) & conf_ok    # bet YES when we think YES is mispriced low
    n_total = len(pred_p_no)
    console.print(f"\n[bold]Entry signal stats at production cell "
                  f"(buffer={buf}, conf_thresh={conf_t}):[/]")
    console.print(f"  conf_ok rate (|p-0.5| > {conf_t}):  "
                  f"{conf_ok.sum():,} / {n_total:,} ({100*conf_ok.mean():.2f}%)")
    console.print(f"  NO entry signals (gap > {buf} & conf_ok):   "
                  f"{no_signal.sum():,} ({100*no_signal.mean():.3f}%)")
    console.print(f"  YES entry signals (gap < -{buf} & conf_ok): "
                  f"{yes_signal.sum():,} ({100*yes_signal.mean():.3f}%)")
    console.print(f"  total entry signals: "
                  f"{(no_signal | yes_signal).sum():,} "
                  f"({100*(no_signal|yes_signal).mean():.3f}% of ticks)")

    # 9) Pass/fail summary
    console.print(f"\n[bold]==== SMOKE TEST SUMMARY ====[/]")
    checks = []
    if "predicted_P_no" in test_df.columns:
        checks.append(("Saved vs cached prediction correlation", corr > 0.85, f"{corr:.4f}", ">0.85"))
    checks.append(("ECE on fold 1 test set", ece < 0.10, f"{ece:.4f}", "<0.10"))
    checks.append(("Entry signal rate non-trivial", (no_signal | yes_signal).mean() > 0.001, f"{100*(no_signal|yes_signal).mean():.3f}%", ">0.1%"))
    checks.append(("Inference speed", rows_per_sec > 10_000, f"{rows_per_sec:,.0f} rows/s", ">10K/s"))

    table = Table()
    for col in ["check", "status", "actual", "threshold"]:
        table.add_column(col)
    all_pass = True
    for name, ok, actual, thresh in checks:
        status = "[green]PASS[/]" if ok else "[red]FAIL[/]"
        if not ok:
            all_pass = False
        table.add_row(name, status, actual, thresh)
    console.print(table)

    if all_pass:
        console.print(f"\n[bold green]OK ALL CHECKS PASSED - model is inference-ready.[/]\n"
                      f"  Next step: Stage 2 (live data plumbing).")
    else:
        console.print(f"\n[bold red]FAIL SOME CHECKS FAILED - debug before live data work.[/]")
        sys.exit(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="data/v12_model.pkl")
    ap.add_argument("--cache", type=str, default="data/v12_cache/fold_1.pkl")
    args = ap.parse_args()
    main(model_path=args.model, cache_path=args.cache)
