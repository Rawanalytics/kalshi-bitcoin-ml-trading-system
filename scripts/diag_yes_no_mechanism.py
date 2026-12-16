#!/usr/bin/env python3
"""WHY is the edge on NO but not YES? - favorite-driven vs directional test.

Splits the model's OWN bets (paper fills, both sides) into 4 buckets by the side
it bet (NO/YES) and whether that side was the FAVORITE (price > 50c = market
thought it >50% likely) or the LONGSHOT (price < 50c), and measures net edge per
bucket, market-level with bootstrap CIs. The buckets discriminate:

  H1/H3 FAVORITE-driven (favorite-longshot bias / overpay-for-the-move):
        edge on the FAVORITE side regardless of NO/YES -> NO-fav AND YES-fav
        both POSITIVE, longshots negative. => YES IS harvestable on fav-YES.
  H2 DIRECTIONAL (crowd overpays for UP): NO profits in BOTH buckets, YES loses
        in BOTH (even as favorite). => YES unharvestable; stay NO-only.
  H0 NOISE/decay: all ~0.

KEY READOUT = the YES-FAVORITE bucket. CI>0 -> latent YES edge we're skipping.
CI<0 -> directional, YES not worth chasing.

NET/contract = payoff - price - fee (per contract). Run on A
(needs a DB where the model traded BOTH sides):
  python3 scripts/diag_yes_no_mechanism.py [db_path]
"""
import sqlite3
import sys
import random

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

# One row per market (the model bets a single side per market); avg fill price
# of that side = its market price = how favorite/longshot it was.
mk = {}
for tk, side, c, pc, fc in con.execute(
        "select market_ticker, side, contracts, price_cents, fee_cents from fills"):
    yw = settle.get(tk)
    if yw is None:
        continue
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    c = c or 0
    m = mk.get(tk)
    if m is None:
        m = mk[tk] = {"side": s, "ctr": 0, "cost": 0.0, "fee": 0.0, "yw": yw}
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    m["fee"] += (fc or 0)

rows = []  # (side, is_favorite, net_per_ct, won)
for tk, m in mk.items():
    if m["ctr"] <= 0:
        continue
    avg_price = m["cost"] / m["ctr"]
    won = (m["side"] == "no" and m["yw"] == 0) or (m["side"] == "yes" and m["yw"] == 1)
    payoff = 100 * m["ctr"] if won else 0
    net_ct = (payoff - m["cost"] - m["fee"]) / m["ctr"]
    rows.append((m["side"], avg_price > 50.0, net_ct, won))


def stat(sel):
    sub = [r for r in rows if sel(r)]
    xs = [r[2] for r in sub]
    n = len(xs)
    if n == 0:
        return n, float("nan"), (float("nan"), float("nan")), float("nan")
    mean = sum(xs) / n
    wr = sum(1 for r in sub if r[3]) / n
    if n >= 2:
        random.seed(0)
        bs = sorted(sum(random.choice(xs) for _ in range(n)) / n for _ in range(2000))
        ci = (bs[50], bs[1949])
    else:
        ci = (float("nan"), float("nan"))
    return n, mean, ci, wr


print(f"== WHY NO-edge but not YES? - favorite vs directional ({DB}) ==")
print(f"{len(mk)} markets with model fills; favorite = bet side priced >50c\n")
print(f"{'bucket':<22}{'n':>5}{'net c/ct':>10}{'95% CI':>21}{'win%':>7}")
print("-" * 65)
buckets = [
    ("NO bet / FAVORITE",  lambda r: r[0] == "no" and r[1]),
    ("NO bet / longshot",  lambda r: r[0] == "no" and not r[1]),
    ("YES bet / FAVORITE", lambda r: r[0] == "yes" and r[1]),
    ("YES bet / longshot", lambda r: r[0] == "yes" and not r[1]),
]
for label, sel in buckets:
    n, mean, ci, wr = stat(sel)
    if n == 0:
        print(f"{label:<22}{0:>5}{'(none)':>10}")
        continue
    print(f"{label:<22}{n:>5}{mean:>+9.2f}{f'[{ci[0]:+.1f},{ci[1]:+.1f}]':>21}{100*wr:>6.0f}%")
print("-" * 65)
for label, sel in [("ALL NO bets", lambda r: r[0] == "no"),
                   ("ALL YES bets", lambda r: r[0] == "yes")]:
    n, mean, ci, wr = stat(sel)
    if n:
        print(f"{label:<22}{n:>5}{mean:>+9.2f}{f'[{ci[0]:+.1f},{ci[1]:+.1f}]':>21}{100*wr:>6.0f}%")

yf = stat(lambda r: r[0] == "yes" and r[1])      # YES favorite - the decider
print("\nREAD (the YES-FAVORITE bucket decides it):")
if yf[0] < 8:
    print(f"  Only {yf[0]} YES-favorite markets - too few to conclude. Is the model even")
    print("  trading YES here? If not, re-run later on data/v12_predictions.sqlite (the")
    print("  always-on logger records would_signal for BOTH sides) once it has accumulated.")
elif yf[2][0] > 0:
    print(f"  YES-FAVORITE net {yf[1]:+.1f}c, CI ABOVE 0 -> FAVORITE-DRIVEN (longshot bias).")
    print("  => YES is harvestable on favorite-YES markets; NO-only leaves money on the table.")
    print("     v13 should trade the FAVORITE side (NO *or* YES), gated to favorites.")
elif yf[2][1] < 0:
    print(f"  YES-FAVORITE net {yf[1]:+.1f}c, CI BELOW 0 even as the favorite -> DIRECTIONAL")
    print("  bias (crowd overpays for UP). => YES genuinely unharvestable; stay NO-only.")
else:
    print(f"  YES-FAVORITE net {yf[1]:+.1f}c, CI straddles 0 -> inconclusive; gather more data,")
    print("  lean stay-NO-only for now.")
