#!/usr/bin/env python3
"""OOS persistence check for the favorite-gated finding.

A's paper fills are ALREADY out-of-sample vs the model's training (model was fit
on earlier data; A traded forward). The remaining risk is that the 4-bucket
split (NO/YES x favorite/longshot) was chosen POST-HOC - so 2 buckets looking
positive could be a data-snoop. This splits A's fills EARLY vs LATE by time and
recomputes the 4 buckets in each half. If the winning buckets (NO-longshot,
YES-favorite) hold POSITIVE in BOTH halves, the pattern is real; if they vanish
or flip in the late half, it was a fluke / has decayed.

NET/contract = payoff - price - fee. Run on A:
  python3 scripts/oos_favorite_gate.py [db_path]
"""
import sqlite3
import sys
import random

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

mk = {}
for ts, tk, side, c, pc, fc in con.execute(
        "select ts, market_ticker, side, contracts, price_cents, fee_cents "
        "from fills order by ts"):
    yw = settle.get(tk)
    if yw is None:
        continue
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    c = c or 0
    m = mk.get(tk)
    if m is None:
        m = mk[tk] = {"side": s, "ctr": 0, "cost": 0.0, "fee": 0.0, "yw": yw, "ts": ts}
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    m["fee"] += (fc or 0)

recs = []  # (ts, side, is_favorite, net_per_ct)
for m in mk.values():
    if m["ctr"] <= 0:
        continue
    avgp = m["cost"] / m["ctr"]
    won = (m["side"] == "no" and m["yw"] == 0) or (m["side"] == "yes" and m["yw"] == 1)
    payoff = 100 * m["ctr"] if won else 0
    net = (payoff - m["cost"] - m["fee"]) / m["ctr"]
    recs.append((m["ts"], m["side"], avgp > 50.0, net))

recs.sort()
half = len(recs) // 2
halves = [("EARLY half", recs[:half]), ("LATE half", recs[half:])]


def stat(data, side, fav):
    xs = [r[3] for r in data if r[1] == side and r[2] == fav]
    n = len(xs)
    if n == 0:
        return n, float("nan"), (float("nan"), float("nan"))
    mean = sum(xs) / n
    if n >= 2:
        random.seed(0)
        bs = sorted(sum(random.choice(xs) for _ in range(n)) / n for _ in range(2000))
        ci = (bs[50], bs[1949])
    else:
        ci = (float("nan"), float("nan"))
    return n, mean, ci


buckets = [
    ("NO / favorite",  "no", True),
    ("NO / LONGSHOT",  "no", False),
    ("YES / FAVORITE", "yes", True),
    ("YES / longshot", "yes", False),
]

print(f"== OOS persistence of the favorite-gate (split-half by time) - {DB} ==")
print(f"{len(recs)} markets | early={half} late={len(recs)-half} "
      f"({recs[0][0][:16]} .. {recs[-1][0][:16]})\n")
print(f"{'bucket':<16}{'early net':>11}{'early CI':>18}{'late net':>11}{'late CI':>18}")
print("-" * 74)
res = {}
for label, side, fav in buckets:
    ne, me, cie = stat(halves[0][1], side, fav)
    nl, ml, cil = stat(halves[1][1], side, fav)
    res[(side, fav)] = (me, cie, ml, cil)
    es = f"{me:+.1f}" if ne else "-"
    eci = f"[{cie[0]:+.0f},{cie[1]:+.0f}]" if ne >= 2 else ""
    ls = f"{ml:+.1f}" if nl else "-"
    lci = f"[{cil[0]:+.0f},{cil[1]:+.0f}]" if nl >= 2 else ""
    print(f"{label:<16}{es:>11}{eci:>18}{ls:>11}{lci:>18}")

print("\nREAD - the two money buckets must hold POSITIVE in BOTH halves to trust the gate:")
for label, side, fav in [("NO-LONGSHOT", "no", False), ("YES-FAVORITE", "yes", True)]:
    me, cie, ml, cil = res[(side, fav)]
    early_pos = me > 0
    late_pos = ml > 0
    late_clear = cil[0] > 0
    if early_pos and late_clear:
        verdict = "PERSISTS (late CI clear of 0) - robust"
    elif early_pos and late_pos:
        verdict = "holds (both halves positive, late CI not clear) - promising"
    else:
        verdict = "FAILS (late half not positive) - was a fluke / decayed"
    print(f"  {label:<13}: early {me:+.1f}c, late {ml:+.1f}c  ->  {verdict}")
print("\nNote: A fills are OOS vs training, but this is still A's own data. The pre-registered")
print("gold standard = run the favorite-gate forward on data/v12_predictions.sqlite (logs")
print("would_signal + market price for BOTH sides) once it has ~1-2 weeks of post-2026-06-19 data.")
