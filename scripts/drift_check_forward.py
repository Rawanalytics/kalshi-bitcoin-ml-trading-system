#!/usr/bin/env python3
"""Forward drift check of v12 on the backed-up A prediction log (2026-07-02).

Question: has v12's skill rotted since training (~May data)?
Data: data/A_v12_predictions_final.sqlite (shadow_signals, 1 first-eval pred/market,
      logger writes BEFORE the gate -> complete dataset)
    + data/A_paper_trade_final.sqlite (settlements, the recorded outcomes).

Reference points:
  - May in-sample reconstruction, earliest-eval/market: AUC ~0.78
  - Known structural miscalibration at first eval: over-predicts NO (calibrator
    tuned to later-window preds) -> expect biased ECE; that's NOT drift.

Usage: python3 scripts/drift_check_forward.py [pred_db] [paper_db]
"""
import math, random, sqlite3, sys

PRED_DB = sys.argv[1] if len(sys.argv) > 1 else "data/A_v12_predictions_final.sqlite"
PAPER_DB = sys.argv[2] if len(sys.argv) > 2 else "data/A_paper_trade_final.sqlite"
random.seed(42)


def auc(scores, labels):
    """Mann-Whitney AUC with tie handling."""
    pairs = sorted(zip(scores, labels))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    npos = sum(1 for _, y in pairs if y == 1)
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    rpos = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    return (rpos - npos * (npos + 1) / 2.0) / (npos * nneg)


def boot_ci(fn, rows, B=2000):
    stats = []
    n = len(rows)
    for _ in range(B):
        s = [rows[random.randrange(n)] for _ in range(n)]
        v = fn(s)
        if not math.isnan(v):
            stats.append(v)
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats))]


def brier(scores, labels):
    return sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(scores)


def ece(scores, labels, bins=10):
    tot, n = 0.0, len(scores)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(s, y) for s, y in zip(scores, labels) if lo <= s < hi or (b == bins - 1 and s == 1.0)]
        if sel:
            mp = sum(s for s, _ in sel) / len(sel)
            fr = sum(y for _, y in sel) / len(sel)
            tot += len(sel) / n * abs(mp - fr)
    return tot


def taker_fee_c(price_c):
    p = price_c / 100.0
    return math.ceil(7.0 * p * (1.0 - p))  # Kalshi ~0.07*P*(1-P), ceil to cent


con = sqlite3.connect(PRED_DB)
con.execute(f"ATTACH '{PAPER_DB}' AS paper")
rows = con.execute(
    """
    SELECT s.market_ticker, MIN(s.ts_utc) ts, s.yes_bid, s.yes_ask,
           s.market_implied_P_no, s.predicted_P_no, s.would_signal, s.side,
           s.n_features_real, p.yes_won
    FROM shadow_signals s JOIN paper.settlements p USING (market_ticker)
    GROUP BY s.market_ticker
    ORDER BY ts
    """
).fetchall()

n_pred = con.execute("SELECT COUNT(DISTINCT market_ticker) FROM shadow_signals").fetchone()[0]
print(f"prediction markets: {n_pred}   joined to settlements: {len(rows)}")
print(f"date range: {rows[0][1]}  ->  {rows[-1][1]}")

data = [dict(tkr=r[0], ts=r[1], yes_bid=r[2], yes_ask=r[3], mkt=r[4], pred=r[5],
             sig=r[6], side=r[7], feat=r[8], no_won=1 - int(r[9])) for r in rows]

labels = [d["no_won"] for d in data]
preds = [d["pred"] for d in data]
mkts = [d["mkt"] for d in data]
base = sum(labels) / len(labels)
print(f"base rate P(NO wins) = {base:.3f}   mean predicted_P_no = {sum(preds)/len(preds):.3f}   "
      f"mean market_implied_P_no = {sum(mkts)/len(mkts):.3f}")
print(f"mean n_features_real = {sum(d['feat'] for d in data)/len(data):.1f}")

# --- headline: forward AUC, model vs market ---
pairs_m = list(zip(preds, labels))
pairs_k = list(zip(mkts, labels))
a_m = auc(preds, labels)
a_k = auc(mkts, labels)
lo, hi = boot_ci(lambda s: auc([p for p, _ in s], [y for _, y in s]), pairs_m)
lok, hik = boot_ci(lambda s: auc([p for p, _ in s], [y for _, y in s]), pairs_k)
print(f"\nFORWARD AUC (June, out-of-time):")
print(f"  model  predicted_P_no : {a_m:.3f}  [{lo:.3f},{hi:.3f}]   (May in-sample ref ~0.78)")
print(f"  market implied_P_no   : {a_k:.3f}  [{lok:.3f},{hik:.3f}]")
print(f"  Brier: model {brier(preds, labels):.4f}  market {brier(mkts, labels):.4f}")
print(f"  ECE(10): model {ece(preds, labels):.4f}  market {ece(mkts, labels):.4f}")

# --- split-half persistence ---
half = len(data) // 2
for name, chunk in [("early half", data[:half]), ("late half", data[half:])]:
    p = [d["pred"] for d in chunk]; y = [d["no_won"] for d in chunk]; m = [d["mkt"] for d in chunk]
    print(f"  {name}: n={len(chunk)}  ({chunk[0]['ts'][:10]}->{chunk[-1]['ts'][:10]})  "
          f"AUC model {auc(p, y):.3f}  market {auc(m, y):.3f}")

# --- reliability table (model) ---
print("\nreliability (model deciles): bin  n  mean_pred  frac_NO_won")
for b in range(10):
    lo_, hi_ = b / 10, (b + 1) / 10
    sel = [(d["pred"], d["no_won"]) for d in data if lo_ <= d["pred"] < hi_ or (b == 9 and d["pred"] == 1.0)]
    if sel:
        print(f"  {lo_:.1f}-{hi_:.1f}  {len(sel):4d}   {sum(s for s,_ in sel)/len(sel):.3f}     "
              f"{sum(y for _,y in sel)/len(sel):.3f}")

# --- forward NO-band read (the live config), priced at the REAL no_ask ---
def band_ev(sel):
    if not sel:
        return float("nan")
    return sum(s["ev"] for s in sel) / len(sel)

band = []
for d in data:
    if d["sig"] != 1 or d["side"] != "no" or d["yes_bid"] is None:
        continue
    no_ask = 100 - d["yes_bid"]          # taker buys NO at 100 - yes_bid
    if not (15 <= no_ask <= 40):
        continue
    fee = taker_fee_c(no_ask)
    ev = (100 - no_ask - fee) if d["no_won"] else (-no_ask - fee)
    band.append(dict(ev=ev, won=d["no_won"], ask=no_ask, ts=d["ts"]))

print(f"\nFORWARD NO-BAND 15-40c (would_signal=1, side=no, at real no_ask=100-yes_bid, taker fee):")
if band:
    evs = [b["ev"] for b in band]
    lo, hi = boot_ci(lambda s: sum(x["ev"] for x in s) / len(s), band)
    print(f"  n={len(band)}  win%={100*sum(b['won'] for b in band)/len(band):.0f}  "
          f"avg no_ask={sum(b['ask'] for b in band)/len(band):.1f}c")
    print(f"  EV = {sum(evs)/len(evs):+.2f} c/contract  95% CI [{lo:+.1f},{hi:+.1f}]  "
          f"({rows[0][1][:10]} -> {rows[-1][1][:10]})")
else:
    print("  no qualifying markets")

# signal mix for context
from collections import Counter
print(f"\nwould_signal/side mix: {Counter((d['sig'], d['side']) for d in data)}")
