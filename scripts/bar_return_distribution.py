#!/usr/bin/env python3
"""Distribution of BTC dollar-bar log returns.

Source: the `ret_1` column (1-bar log return) from the v12 fold caches - a large
sample of dollar-bar returns at the model's evaluation points. Prints shape stats
(mean, std, skew, excess kurtosis, quantiles, fat-tail frequencies vs Gaussian)
and saves a histogram with a Gaussian overlay.

CAVEAT: these are returns at evaluation points, so they're weighted by how often
each market was evaluated - the SHAPE (symmetry, fat tails) is robust, exact tail
frequencies are approximate.

Run from repo root with the venv:
    .venv/bin/python -m scripts.bar_return_distribution
"""
import pickle
from pathlib import Path

import numpy as np

CACHE = Path("data/v12_cache")
COL = "ret_1"

vals = []
for k in range(1, 6):
    p = CACHE / f"fold_{k}.pkl"
    if not p.is_file():
        continue
    with open(p, "rb") as f:
        td = pickle.load(f)["test_df"]
    if COL in td.columns:
        vals.append(td[COL].to_numpy(dtype=float))
    del td

if not vals:
    print(f"Column '{COL}' not found in fold caches. Columns differ - inspect a fold_*.pkl.")
    raise SystemExit(1)

r = np.concatenate(vals)
r = r[np.isfinite(r)]
n = len(r)
mu, sd = float(r.mean()), float(r.std())
z = (r - mu) / sd
skew = float(np.mean(z ** 3))
exkurt = float(np.mean(z ** 4) - 3.0)            # 0 = Gaussian; >0 = fat tails
bps = 1e4                                         # log-return -> basis points

print(f"== BTC dollar-bar 1-bar log-return distribution (n={n:,}) ==")
print(f"  mean      : {mu*bps:+.3f} bps   (~0 -> direction has ~no drift = hard to predict)")
print(f"  std       : {sd*bps:.2f} bps")
print(f"  skew      : {skew:+.3f}         (~0 -> roughly symmetric up/down)")
print(f"  exc. kurt : {exkurt:+.2f}        (>0 -> FAT TAILS vs a normal; this is the NO tail risk)")
qs = [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]
print("  quantiles (bps): " + "  ".join(f"{q}%={np.percentile(r, q)*bps:+.1f}" for q in qs))

print("\n== fat-tail check: P(|move| > k*sigma), empirical vs Gaussian ==")
for k, g in ((3, 0.270), (4, 0.0063), (5, 5.7e-5)):
    emp = 100.0 * np.mean(np.abs(z) > k)
    print(f"  beyond {k}sigma : empirical {emp:.3f}%   vs Gaussian {g:.3f}%"
          f"   ({emp/g:.1f}x)" if g > 0 else "")

print("\nNear-zero mean + ~symmetric => the DIRECTION of the next bar is close to a")
print("coin flip (why directional features add little). Fat tails (positive excess kurtosis)")
print("=> big moves happen far more than a normal predicts -> that's exactly the move the")
print("NO-harvest is short, and why VOLATILITY/regime is the predictable, useful axis.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lim = 5 * sd
    clipped = r[np.abs(r - mu) <= lim]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    # linear hist + gaussian
    xs = np.linspace(mu - lim, mu + lim, 400)
    gauss = (1.0 / (sd * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mu) / sd) ** 2)
    ax1.hist(clipped * bps, bins=200, density=True, color="#3b7dd8", alpha=0.7, label="BTC bar returns")
    ax1.plot(xs * bps, gauss / bps, "r-", lw=1.5, label="Gaussian (same mu,sigma)")
    ax1.set_xlabel("1-bar log return (bps)"); ax1.set_ylabel("density")
    ax1.set_title("Dollar-bar return distribution"); ax1.legend()
    # log-y to expose the tails
    ax2.hist(clipped * bps, bins=200, density=True, color="#3b7dd8", alpha=0.7)
    ax2.plot(xs * bps, gauss / bps, "r-", lw=1.5)
    ax2.set_yscale("log"); ax2.set_xlabel("1-bar log return (bps)")
    ax2.set_title("Same, log-y (fat tails = blue above red)")
    fig.tight_layout()
    out = Path("data/btc_bar_return_dist.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved chart -> {out}")
except Exception as e:
    print("\n(plot skipped:", e, " - the stats above are the answer)")
