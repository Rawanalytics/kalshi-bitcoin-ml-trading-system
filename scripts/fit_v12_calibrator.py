"""Fit a Platt sigmoid calibrator for the v12 model.

WHAT THIS DOES:
  1. Loads the v12 production model (data/v12_model.pkl)
  2. Loads all 5 fold caches (data/v12_cache/fold_*.pkl) and concatenates
     their test_dfs to reconstruct the full training distribution
  3. Runs the production model on the full dataset to get raw pred_p_no
  4. Fits a Platt sigmoid mapping (raw_pred_p_no -> calibrated_p_no) against
     the actual NO-win labels
  5. Saves the fitted calibrator to data/v12_calibrator.pkl

WHY:
  The cloud paper trade revealed structural miscalibration in v12. Mean
  pred_p_no ~ 0.29 on filled trades vs an expected ~0.5-0.67 based on
  actual NO rates. The model is monotonically biased (under-predicts NO),
  which suppresses BUY NO signals in production and skews the strategy ~98%
  toward YES bets. Platt scaling corrects the monotonic miscalibration
  without retraining the underlying model.

CAVEAT (important):
  The v12 production model was trained on the union of fold test sets (no
  holdout - paper trading IS the holdout). So running it on those same fold
  test sets gives technically in-sample predictions, not out-of-sample.

  Why we accept this for calibration:
    - Calibration is a 1-D parametric fit (2 params for Platt), not a
      complex model fit. The risk of overfitting calibration is small.
    - The bias direction is "calibration looks slightly better than reality"
      (because in-sample predictions are usually slightly over-confident
      compared to OOS). If we still see miscalibration here, the true
      miscalibration is at least as bad. Conservative direction.
    - The alternative (cloud paper trade data) has n~627 which is far too
      small for reliable calibration fitting.
    - A truly rigorous approach would re-train per-fold models for OOS
      calibration data - that's a 30-60 min job to add later if Platt's
      results look unconvincing.

  For the paper trade this approach is acceptable.

USAGE:
    .venv/bin/python -m scripts.fit_v12_calibrator
    .venv/bin/python -m scripts.fit_v12_calibrator --out data/v12_calibrator_v2.pkl

Expected runtime: 2-5 minutes (mostly LGBM inference + loading fold caches).
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.calibrator import PlattCalibrator


def load_fold_test_sets(cache_dir: Path, n_folds: int = 5) -> pd.DataFrame:
    """Load and concatenate all fold cache test_dfs into one DataFrame.

    The fold test sets are disjoint (purged k-fold) and together cover the
    full v12 training data. This matches what save_v12_production_model.py
    does to reconstruct the training distribution.
    """
    dfs = []
    for k in range(1, n_folds + 1):
        path = cache_dir / f"fold_{k}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing fold cache: {path}")

        t0 = time.monotonic()
        with open(path, "rb") as f:
            data = pickle.load(f)
        td = data["test_df"]
        elapsed = time.monotonic() - t0

        print(
            f"  fold {k}: {len(td):,} rows  "
            f"label_no_wins rate={td['label_no_wins'].mean():.3f}  "
            f"loaded in {elapsed:.1f}s"
        )
        dfs.append(td)

    full = pd.concat(dfs, axis=0, ignore_index=True)
    if "signal_ts" in full.columns:
        full = full.sort_values("signal_ts").reset_index(drop=True)
    return full


def main(
    model_path: Path,
    cache_dir: Path,
    out_path: Path,
    n_folds: int = 5,
) -> None:
    print(f"# fit_v12_calibrator - {pd.Timestamp.now(tz='UTC').isoformat()}")
    print()

    # ----- Load production model -----
    print(f"Loading v12 production model from {model_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    with open(model_path, "rb") as f:
        prod = pickle.load(f)
    model = prod["model"]
    feature_cols = prod["feature_cols"]
    print(f"  model loaded ({len(feature_cols)} features)")
    print()

    # ----- Load fold test sets -----
    print(f"Loading {n_folds} fold caches from {cache_dir}")
    if not cache_dir.is_dir():
        raise NotADirectoryError(f"Cache dir not found: {cache_dir}")
    full_df = load_fold_test_sets(cache_dir, n_folds=n_folds)
    print(f"\nFull reconstructed dataset: {len(full_df):,} rows")

    missing = [c for c in feature_cols if c not in full_df.columns]
    if missing:
        raise RuntimeError(
            f"Feature columns missing from fold caches: {missing[:5]}..."
        )

    # ----- Predict -----
    print(f"\nRunning v12 inference on full dataset...")
    t0 = time.monotonic()
    X = full_df[feature_cols].to_numpy(dtype=float)
    # predict_proba returns [P(class=0), P(class=1)]. Class 1 = NO wins per
    # the v12 training (label_no_wins). So column 1 is P(NO).
    pred_p_no = model.predict_proba(X)[:, 1]
    print(f"  inference completed in {time.monotonic() - t0:.1f}s")
    print()

    # ----- Inspect raw vs actual -----
    y = full_df["label_no_wins"].to_numpy(dtype=int)
    raw_mean = float(pred_p_no.mean())
    actual_mean = float(y.mean())
    gap = raw_mean - actual_mean
    print(f"Raw predictions: mean={raw_mean:.4f} std={pred_p_no.std():.4f}")
    print(f"  range: [{pred_p_no.min():.4f}, {pred_p_no.max():.4f}]")
    print(f"Actual NO rate: {actual_mean:.4f}")
    print(f"Pre-calibration gap (pred - actual): {gap:+.4f}")
    if gap < 0:
        print(f"  -> Model UNDER-predicts NO by {-gap*100:.1f} percentage points")
    elif gap > 0:
        print(f"  -> Model OVER-predicts NO by {gap*100:.1f} percentage points")
    else:
        print(f"  -> Already calibrated (no fit needed in principle)")
    print()

    # ----- Fit Platt -----
    print("Fitting Platt sigmoid calibrator (logistic regression, C=1e10)...")
    cal = PlattCalibrator()
    cal.fit(pred_p_no, y)
    print(f"  {cal}")
    print()

    # ----- Calibration buckets pre vs post -----
    print("Calibration improvement by 10-percentile bucket:")
    print(
        f"  {'raw range':<14} {'n':>7} {'raw mean':>10} {'cal mean':>10} "
        f"{'actual':>10} {'raw gap':>9} {'cal gap':>9}"
    )
    cal_probs = cal.transform(pred_p_no)
    bins = np.linspace(0.0, 1.0, 11)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi >= 1.0:
            mask = (pred_p_no >= lo) & (pred_p_no <= hi)
        else:
            mask = (pred_p_no >= lo) & (pred_p_no < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        raw_m = float(pred_p_no[mask].mean())
        cal_m = float(cal_probs[mask].mean())
        act_m = float(y[mask].mean())
        print(
            f"  [{lo:.2f}, {hi:.2f}) {n:>7,} "
            f"{raw_m:>10.4f} {cal_m:>10.4f} {act_m:>10.4f} "
            f"{raw_m - act_m:>+9.4f} {cal_m - act_m:>+9.4f}"
        )
    print()

    # ----- Save -----
    print(f"Saving calibrator to {out_path}")
    cal.save(out_path)
    sz_kb = out_path.stat().st_size / 1024
    print(f"  saved ({sz_kb:.1f} KB)")
    print()

    # ----- Integration hint -----
    print("Integration with v12_model.py (when ready to deploy):")
    print(
        "  Load the calibrator at strategy init:\n"
        "      from src.models.calibrator import PlattCalibrator\n"
        '      cal_path = Path("data/v12_calibrator.pkl")\n'
        "      if cal_path.exists():\n"
        "          self._calibrator = PlattCalibrator.load(cal_path)\n"
        "      else:\n"
        "          self._calibrator = None\n"
        "  After model.predict_proba:\n"
        "      raw_p_no = self.model.predict_proba(x)[0, 1]\n"
        "      pred_p_no = (\n"
        "          self._calibrator.transform(np.array([raw_p_no]))[0]\n"
        "          if self._calibrator is not None\n"
        "          else raw_p_no\n"
        "      )"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path("data/v12_model.pkl"),
        help="Path to v12 production model pickle.",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/v12_cache"),
        help="Directory with v12 fold cache pkls.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/v12_calibrator.pkl"),
        help="Output path for the fitted calibrator pickle.",
    )
    ap.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of fold caches to load.",
    )
    args = ap.parse_args()
    main(args.model, args.cache_dir, args.out, n_folds=args.n_folds)
