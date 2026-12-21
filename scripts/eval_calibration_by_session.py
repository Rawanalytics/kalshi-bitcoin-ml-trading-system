#!/usr/bin/env python3
"""Session-stratified CALIBRATION of the v12 model - tests the "US data-quality"
hypothesis: is the model genuinely SKILLFUL (sharp + calibrated) during US hours
but noisy in Asia/EU? That's what you'd expect if the price features come from
US-centric data (Coinbase / BRTI-style) that is freshest during US volume.

DATA - joins the model's own shadow log (EVERY market it evaluated, one row per
market = the LAST eval) to settlements:
  - predictions: shadow_signals.predicted_P_no  (CALIBRATED P(NO))   [shadow DB]
  - outcomes:    settlements.yes_won  (NO won == yes_won==0)         [settle DB]
Sessions (engine buckets, UTC hour of the eval): asia=0-6, eu=7-13, us=14-23.

METRICS per session:
  base(NO%) : NO-win frequency = the climatology a skill-LESS forecaster nails
  mean_pred : average predicted P(NO)
  feat_real : avg # of REAL (non-NaN) model features  <-- DIRECT data-quality probe
  AUC [CI]  : rank discrimination - can the model separate NO-wins from NO-losses?
              0.5 = coin flip (no skill). Market-level bootstrap 95% CI.
  BSS       : Brier Skill Score = 1 - Brier/(base*(1-base)); > 0 beats the base rate
  ECE       : expected calibration error (lower = better calibrated)

If the hypothesis holds: US has AUC clearly > 0.5 (CI above 0.5) + positive BSS,
while Asia/EU sit near AUC 0.5 / BSS <= 0. feat_real may also be higher in US.

Bootstrap can take ~30s. Run on A:
  python3 scripts/eval_calibration_by_session.py [shadow_db] [settle_db]
"""
import sqlite3
import sys
import random
from datetime import datetime, timezone

SHADOW_DB = sys.argv[1] if len(sys.argv) > 1 else "data/v12_strategy_shadow.sqlite"
SETTLE_DB = sys.argv[2] if len(sys.argv) > 2 else "data/paper_trade.sqlite"
N_BOOT = 1000
SESS = (("asia", "0-6"), ("eu", "7-13"), ("us", "14-23"))


def session_of(hour):
    if hour <= 6:
        return "asia"
    if hour <= 13:
        return "eu"
    return "us"


# --- outcomes ---
scon = sqlite3.connect(SETTLE_DB)
settle = {r[0]: r[1] for r in scon.execute("select market_ticker, yes_won from settlements")}

# --- one prediction per market (LAST eval, via MAX(id) = last inserted) ---
hcon = sqlite3.connect(SHADOW_DB)
try:
    rows = hcon.execute("""
        SELECT s.market_ticker, s.ts_utc, s.predicted_P_no, s.n_features_real
        FROM shadow_signals s
        JOIN (SELECT market_ticker, MAX(id) mid
              FROM shadow_signals WHERE predicted_P_no IS NOT NULL
              GROUP BY market_ticker) m
          ON s.id = m.mid
    """).fetchall()
except sqlite3.OperationalError as e:
    print("Could not read shadow_signals from", SHADOW_DB, "->", e)
    sys.exit(1)

# (session, pred, outcome, feat_real)
data = []
for tk, ts, pred, nreal in rows:
    yw = settle.get(tk)
    if yw is None or pred is None:
        continue
    try:
        hr = datetime.fromisoformat(ts).astimezone(timezone.utc).hour
    except Exception:
        continue
    outcome = 1.0 if yw == 0 else 0.0   # NO won
    data.append((session_of(hr), float(pred), outcome, nreal))

if not data:
    print("No (prediction, settlement) pairs found.")
    print("shadow DB:", SHADOW_DB, "| settle DB:", SETTLE_DB)
    sys.exit(0)


def auc(pairs):
    """Mann-Whitney AUC with tie-correct mid-ranks. nan if a class is empty."""
    pos = [p for p, o in pairs if o == 1.0]
    neg = [p for p, o in pairs if o == 0.0]
    npos, nneg = len(pos), len(neg)
    if npos == 0 or nneg == 0:
        return float("nan")
    allp = sorted(p for p, _ in pairs)
    n = len(allp)
    rank = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allp[j + 1] == allp[i]:
            j += 1
        rank[allp[i]] = (i + j) / 2.0 + 1.0   # mid-rank (1-indexed)
        i = j + 1
    sum_pos = sum(rank[p] for p in pos)
    return (sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


def boot_auc_ci(pairs, n=N_BOOT, seed=0):
    N = len(pairs)
    if N < 8:
        return (float("nan"), float("nan"))
    random.seed(seed)
    vals = []
    for _ in range(n):
        s = [pairs[random.randrange(N)] for _ in range(N)]
        a = auc(s)
        if a == a:
            vals.append(a)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def metrics(pairs):
    N = len(pairs)
    outs = [o for _, o in pairs]
    preds = [p for p, _ in pairs]
    base = sum(outs) / N
    mean_pred = sum(preds) / N
    brier = sum((p - o) ** 2 for p, o in pairs) / N
    unc = base * (1 - base)
    bss = (1 - brier / unc) if unc > 0 else float("nan")
    K = 10
    bins = [[] for _ in range(K)]
    for p, o in pairs:
        bins[min(K - 1, int(p * K))].append((p, o))
    ece = 0.0
    for b in bins:
        if b:
            nb = len(b)
            ece += (nb / N) * abs(sum(x for x, _ in b) / nb - sum(y for _, y in b) / nb)
    return base, mean_pred, brier, bss, ece


def reliability(pairs, edges=(0.0, 0.4, 0.5, 0.6, 0.7, 1.01)):
    out = []
    for lo, hi in zip(edges, edges[1:]):
        sub = [(p, o) for p, o in pairs if lo <= p < hi]
        if sub:
            out.append((lo, min(hi, 1.0), len(sub), sum(o for _, o in sub) / len(sub)))
    return out


def pairs_for(sel):
    return [(p, o) for s, p, o, nr in data if sel is None or s == sel]


def featreal_for(sel):
    xs = [nr for s, p, o, nr in data if (sel is None or s == sel) and nr is not None]
    return sum(xs) / len(xs) if xs else float("nan")


print("== Session-stratified CALIBRATION (does model skill concentrate in US?) ==")
print(f"shadow={SHADOW_DB} | settle={SETTLE_DB} | one prediction per market (last eval)")
print(f"outcome = NO won (yes_won==0). Bootstrap N={N_BOOT} (may take ~30s).")
print()
print(f"{'bucket':<10}{'N':>6}{'base%':>7}{'mean_p':>8}{'feat_real':>10}{'AUC':>7}{'  AUC 95% CI':>16}{'BSS':>8}{'ECE':>7}")
print("-" * 80)

results = {}
for label, sel in (("OVERALL", None), ("asia 0-6", "asia"), ("eu 7-13", "eu"), ("us 14-23", "us")):
    pr = pairs_for(sel)
    if not pr:
        print(f"{label:<10}{0:>6}   (no markets)")
        continue
    base, mean_pred, brier, bss, ece = metrics(pr)
    a = auc(pr)
    lo, hi = boot_auc_ci(pr)
    fr = featreal_for(sel)
    results[label] = (a, lo, hi, bss)
    print(f"{label:<10}{len(pr):>6}{100*base:>6.0f}%{mean_pred:>8.3f}{fr:>10.1f}"
          f"{a:>7.3f}  [{lo:+.3f},{hi:+.3f}]{bss:>+8.3f}{ece:>7.3f}")

print()
print("Reliability (predicted P(NO) bin -> actual NO rate | n), per session:")
for label, sel in (("asia 0-6", "asia"), ("eu 7-13", "eu"), ("us 14-23", "us")):
    pr = pairs_for(sel)
    if not pr:
        continue
    cells = "  ".join(f"[{lo:.1f}-{hi:.1f}) {mo:.2f}|{nb}" for lo, hi, nb, mo in reliability(pr))
    print(f"  {label:<9}: {cells}")

# --- verdict ---
print()
us = results.get("us 14-23")
asia = results.get("asia 0-6")
eu = results.get("eu 7-13")
if us and asia and eu:
    us_a, us_lo, us_hi, _ = us
    others = max(asia[0], eu[0])
    if us_lo > 0.5 and (us_a - others) > 0.02:
        print("US shows REAL discrimination (AUC CI above 0.5) and beats Asia/EU -> SUPPORTS")
        print("the US data-quality hypothesis: the model is skillful where US-centric data is")
        print("freshest, and Asia/EU look closer to noise. Corroborates US-only as a real candidate.")
    elif us_lo > 0.5:
        print("US has real discrimination (AUC CI above 0.5) but Asia/EU aren't clearly worse")
        print("-> PARTIAL support; model skill exists but isn't cleanly US-specific.")
    else:
        print("US AUC CI includes 0.5 -> NO clear per-session skill separation here. The")
        print("calibration evidence does NOT support the data-quality story; lean on the demand-side")
        print("(retail-flow) explanation instead, and treat the US P&L edge with more caution.")
    if us_a > max(asia[0], eu[0]) and featreal_for("us") > max(featreal_for("asia"), featreal_for("eu")):
        print("NOTE: US also has the highest feat_real (most non-NaN features) -> direct data-quality corroboration.")

print()
print("One prediction per market = the LAST eval (most-informed). Re-run sensitivity with")
print("first-eval if desired. AUC is rank-based so calibration level doesn't affect it;")
print("BSS/ECE do. Hours/sessions still must prove out FORWARD before any live change.")
