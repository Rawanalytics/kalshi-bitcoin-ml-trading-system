#!/usr/bin/env python3
"""Hour-by-hour NO-only net on the paper canary - DIAGNOSTIC ONLY.

PURPOSE: SEE whether the NO edge concentrates in particular UTC hours, with
market-level statistics (CIs across markets, not per-fill) AND a split-half PERSISTENCE
test. This is for understanding - NOT a trigger to change live trading hours.

WHY THE PERSISTENCE TEST MATTERS: with ~24 hours and a limited number of
markets, per-hour P&L is noisy, and the "best" hours on any single sample are
mostly luck. Selecting live hours on past per-hour P&L is the exact
multiple-comparisons overfit that already cost this project (the entry-cap
lever). The only real question is: does the hour ranking PERSIST out of
sample? If the strong hours in the EARLY half of the data are NOT the strong
hours in the LATE half, the hour effect is noise -> leave hours alone. Any real
hours change needs a MECHANISM + out-of-sample persistence, shipped as the next
iteration, and never mid-test.

NET per contract = payoff - price - fee (canonical; matches eval_no_harvest.py).
Market-level: each market's fills are averaged (flat) before aggregating, so one
busy market can't dominate an hour. Run on A:
  python3 scripts/eval_no_by_hour.py [db_path]
"""
import sqlite3
import sys
import random
import statistics
from datetime import datetime, timezone
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
CUR_HOURS = {1, 3, 4, 6, 8, 12, 13, 14, 16, 17, 18, 21, 22, 23}  # current live set
MIN_MKTS_HALF = 3   # min markets per hour in a half-window to enter the persistence test
N_BOOT = 4000

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}


def load_no_fills():
    """Return list of (hour, market_ticker, net, ts) for settled NO fills."""
    out = []
    for ts, tk, side, contracts, price_c, fee_c in con.execute(
            "select ts, market_ticker, side, contracts, price_cents, fee_cents from fills"):
        if (side or "").lower() != "no":
            continue
        yw = settle.get(tk)
        if yw is None:
            continue
        try:
            t = datetime.fromisoformat(ts).astimezone(timezone.utc)
        except Exception:
            continue
        net = (100 if yw == 0 else 0) - (price_c or 0) - (fee_c or 0)
        out.append((t.hour, tk, net, ts))
    return out


def market_means(fills):
    """fills: list of (mkt, net) -> list of per-market mean nets (flat weighting)."""
    mk = defaultdict(list)
    for tk, net in fills:
        mk[tk].append(net)
    return [sum(v) / len(v) for v in mk.values()]


def boot_ci(pm, n=N_BOOT, seed=0):
    if len(pm) < 2:
        return (float("nan"), float("nan"))
    random.seed(seed)
    boot = sorted(sum(random.choice(pm) for _ in range(len(pm))) / len(pm) for _ in range(n))
    return boot[int(0.025 * n)], boot[min(n - 1, int(0.975 * n))]


def spearman(xs, ys):
    """Rank correlation (stdlib, average ranks for ties). nan if < 3 points."""
    n = len(xs)
    if n < 3:
        return float("nan")

    def ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    return num / (dx * dy) if dx > 0 and dy > 0 else float("nan")


rows = load_no_fills()
if not rows:
    print("No settled NO fills found in", DB)
    sys.exit(0)

# --- overall reference ---
overall_pm = market_means([(tk, net) for _, tk, net, _ in rows])
o_lo, o_hi = boot_ci(overall_pm)
print(f"== NO-only net by UTC hour (market-level) - DB={DB} ==")
print(f"OVERALL: {len(overall_pm)} mkts, {len(rows)} fills, "
      f"net {sum(overall_pm)/len(overall_pm):+.2f} c/ct  CI [{o_lo:+.2f},{o_hi:+.2f}]")
print()
print(f"{'hr':>3} {'live?':>5} | {'mkts':>4} | {'fills':>5} | {'net c/ct':>8} | {'95% CI':>16}")
print("-" * 56)

by_hour = defaultdict(list)
for hr, tk, net, ts in rows:
    by_hour[hr].append((tk, net))

for hr in range(24):
    fl = by_hour.get(hr)
    if not fl:
        continue
    pm = market_means(fl)
    lo, hi = boot_ci(pm)
    flag = "live" if hr in CUR_HOURS else " -"
    ci = f"[{lo:+.2f},{hi:+.2f}]" if len(pm) >= 2 else "(n<2)"
    print(f"{hr:>3} {flag:>5} | {len(pm):>4} | {len(fl):>5} | {sum(pm)/len(pm):>+7.2f} | {ci:>16}")

# --- split-half persistence (does the hour ranking hold out-of-sample in time?) ---
mkt_ts = {}
for hr, tk, net, ts in rows:
    if tk not in mkt_ts or ts < mkt_ts[tk]:
        mkt_ts[tk] = ts
ordered = sorted(mkt_ts, key=lambda tk: mkt_ts[tk])
half = len(ordered) // 2
early, late = set(ordered[:half]), set(ordered[half:])


def hour_means_for(mkts):
    h = defaultdict(list)
    for hr, tk, net, ts in rows:
        if tk in mkts:
            h[hr].append((tk, net))
    out = {}
    for hr, fl in h.items():
        pm = market_means(fl)
        if len(pm) >= MIN_MKTS_HALF:
            out[hr] = sum(pm) / len(pm)
    return out


em, lm = hour_means_for(early), hour_means_for(late)
common = sorted(set(em) & set(lm))
print()
print("== Split-half PERSISTENCE (does the hour ranking hold out-of-sample?) ==")
print(f"early markets: {len(early)} | late markets: {len(late)} | "
      f"hours with >= {MIN_MKTS_HALF} mkts in BOTH halves: {len(common)}")
if len(common) >= 4:
    xs, ys = [em[h] for h in common], [lm[h] for h in common]
    rho = spearman(xs, ys)
    med_e, med_l = statistics.median(xs), statistics.median(ys)
    hits = sum(1 for h in common if (em[h] >= med_e) == (lm[h] >= med_l))
    print(f"Spearman rank corr (early vs late per-hour net): {rho:+.2f}")
    print(f"above/below-median agreement: {hits}/{len(common)} hours (~half = chance)")
    print()
    if rho >= 0.5:
        print("Some PERSISTENT hour structure. Worth investigating a MECHANISM")
        print("(session / vol regime). STILL validate OOS before any hours change; never mid-test.")
    elif rho <= 0.2:
        print("NO persistence - hour P&L is essentially noise. Do NOT select live hours")
        print("on it. Leave hours as-is.")
    else:
        print("Weak / ambiguous persistence. Treat as noise until a mechanism + stronger")
        print("OOS evidence say otherwise. Do NOT change live hours on this.")
    print("\nper-hour early vs late (c/ct):")
    for h in common:
        print(f"  hr {h:>2}: early {em[h]:+6.2f}  late {lm[h]:+6.2f}")
else:
    print("Insufficient overlap for a meaningful persistence estimate (need >= 4 hours with")
    print(f">= {MIN_MKTS_HALF} markets in BOTH halves). Accumulate more data first. Until then,")
    print("treat any single-sample hour ranking as noise and leave live hours unchanged.")
