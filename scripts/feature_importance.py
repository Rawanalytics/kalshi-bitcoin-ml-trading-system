#!/usr/bin/env python3
"""v12 feature importance - does the model already lean on recent-direction /
settlement / volatility features? Loads the production model and prints the
GAIN-based importance ranking (gain = how much each feature actually improved
predictions, more meaningful than raw split counts), plus family rollups, and
saves a top-25 bar chart.

Run from repo root with the venv:
    .venv/bin/python -m scripts.feature_importance
"""
import pickle
from pathlib import Path

import numpy as np

MODEL = Path("data/v12_model.pkl")

with open(MODEL, "rb") as f:
    prod = pickle.load(f)
model = prod["model"]
feats = list(prod["feature_cols"])

# Gain importance from the booster (falls back to split-based if needed).
try:
    imp = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    kind = "gain"
except Exception:
    imp = np.asarray(model.feature_importances_, dtype=float)
    kind = "split"

total = imp.sum() if imp.sum() > 0 else 1.0
ranked = sorted(zip(feats, imp), key=lambda x: x[1], reverse=True)

print(f"== v12 feature importance ({kind}) - {len(feats)} features ==")
print(f"{'rank':>4}  {'feature':<30}{'share':>8}")
for i, (f, v) in enumerate(ranked, 1):
    print(f"{i:>4}  {f:<30}{100*v/total:>7.2f}%")


def fam(prefixes):
    return 100 * sum(v for f, v in ranked if any(f.startswith(p) for p in prefixes)) / total


print("\n== family shares (answers 'does it already use recent direction/outcomes?') ==")
print(f"  returns / momentum  ret_*        : {fam(['ret_']):.1f}%")
print(f"  volatility          vol_*        : {fam(['vol_']):.1f}%")
print(f"  z-scores            z_*          : {fam(['z_']):.1f}%")
print(f"  recent outcomes     settlement*  : {fam(['settlement']):.1f}%")
print(f"  session/regime      is_*session,range_,*drift* : {fam(['is_', 'range_', 'btc_drift', 'drift']):.1f}%")
print(f"  order-flow/whale    signed_,whale_,ob_ : {fam(['signed_', 'whale_', 'ob_']):.1f}%")

# Where do the recent-direction/outcome features actually rank?
print("\n== rank of the 'recent direction / outcome' features ==")
for target in ("ret_1", "ret_3", "ret_5", "ret_10"):
    for i, (f, v) in enumerate(ranked, 1):
        if f == target:
            print(f"  {f:<14} rank {i}/{len(feats)}   ({100*v/total:.2f}%)")
            break
for i, (f, v) in enumerate(ranked, 1):
    if f.startswith("settlement"):
        print(f"  {f:<14} rank {i}/{len(feats)}   ({100*v/total:.2f}%)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = ranked[:25][::-1]
    plt.figure(figsize=(8, 9))
    plt.barh([f for f, _ in top], [100 * v / total for _, v in top], color="#3b7dd8")
    plt.xlabel(f"{kind} importance (%)")
    plt.title("v12 - top 25 features by importance")
    plt.tight_layout()
    out = Path("data/v12_feature_importance.png")
    plt.savefig(out, dpi=120)
    print(f"\nsaved chart -> {out}")
except Exception as e:
    print("\n(plot skipped:", e, " - the text ranking above is the answer)")
