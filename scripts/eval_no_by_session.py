#!/usr/bin/env python3
"""NO-only P&L - OVERALL and BY SESSION (Asia / EU / US) - for either droplet.

Sessions use the ENGINE'S OWN mutually-exclusive UTC buckets (see
src/strategies/v12_model.py "Sessions are bucketed by UTC hour"):
    asia = 0-6,   eu = 7-13,   us = 14-23
A market is assigned to the session of its FIRST NO fill's UTC hour (all fills
in a 15-min market share a session except at a rare hour boundary).

Two numbers, two questions:
  * TOTAL $   = realized dollars, contracts-weighted = actual money won/lost.
                (On Droplet A this is PAPER dollars.)
  * net c/ct  = market-level FLAT mean net per contract (one busy market can't
                dominate) + market-level bootstrap 95% CI. This is computed the
                SAME way as scripts/eval_no_by_hour.py, so the OVERALL line here
                matches the decay-watch number.

Reads ONLY the engine's own fills -> manual Kalshi trades are excluded by
construction. Run on A or B:
    python3 scripts/eval_no_by_session.py [db_path]
"""
import sqlite3
import sys
import random
from datetime import datetime, timezone

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
SINCE = sys.argv[2] if len(sys.argv) > 2 else None  # ISO ts; adds a FORWARD cohort (markets at/after this) = clean out-of-sample line
N_BOOT = 4000
SESS = (("asia", "0-6"), ("eu", "7-13"), ("us", "14-23"))


def session_of(hour):
    if hour <= 6:
        return "asia"
    if hour <= 13:
        return "eu"
    return "us"


con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

# Aggregate settled engine NO fills to the market level.
#   fills   = list of per-fill net cents  (matches eval_no_by_hour.py -> for c/ct + CI)
#   dollars = true contracts-weighted realized $  (for the money figure)
mk = {}
for ts, tk, side, c, pc, fc in con.execute(
        "select ts, market_ticker, side, contracts, price_cents, fee_cents from fills order by ts"):
    if (side or "").lower() != "no":
        continue
    yw = settle.get(tk)
    if yw is None:
        continue  # unsettled -> can't score yet
    try:
        hr = datetime.fromisoformat(ts).astimezone(timezone.utc).hour
    except Exception:
        continue
    won = (yw == 0)                      # NO wins when yes_won == 0
    c = c or 0
    net_fill = (100 if won else 0) - (pc or 0) - (fc or 0)
    dollars = ((100 * c if won else 0) - (pc or 0) * c - (fc or 0)) / 100.0
    m = mk.get(tk)
    if m is None:
        m = mk[tk] = {"fills": [], "dollars": 0.0, "hour": hr, "ts": ts}
    m["fills"].append(net_fill)
    m["dollars"] += dollars
    if ts < m["ts"]:
        m["ts"] = ts


def boot_ci(per_ct, n=N_BOOT, seed=0):
    if len(per_ct) < 2:
        return (float("nan"), float("nan"))
    random.seed(seed)
    boot = sorted(sum(random.choice(per_ct) for _ in range(len(per_ct))) / len(per_ct)
                  for _ in range(n))
    return boot[int(0.025 * n)], boot[min(n - 1, int(0.975 * n))]


def summarize(label, markets):
    """markets: list of mk-dicts."""
    if not markets:
        print(f"{label:<12}{0:>6}{' - ':>11}{' - ':>11}{'(no markets)':>20}")
        return
    per_ct = [sum(m["fills"]) / len(m["fills"]) for m in markets]  # per-market flat mean
    dollars = sum(m["dollars"] for m in markets)
    n = len(per_ct)
    mean_ct = sum(per_ct) / n
    lo, hi = boot_ci(per_ct)
    ci = f"[{lo:+.2f},{hi:+.2f}]" if n >= 2 else "(n<2)"
    print(f"{label:<12}{n:>6}{dollars:>+11.2f}{mean_ct:>+11.2f}{ci:>20}")


all_markets = list(mk.values())
print(f"== NO-only P&L - OVERALL + BY SESSION - DB={DB} ==")
print("total $ = realized dollars (contracts-weighted) | net c/ct = market-level flat mean + 95% CI")
print()
print(f"{'bucket':<12}{'mkts':>6}{'total $':>11}{'net c/ct':>11}{'95% CI':>20}")
print("-" * 60)
summarize("OVERALL", all_markets)
print("-" * 60)
for name, hrs in SESS:
    rows = [m for m in all_markets if session_of(m["hour"]) == name]
    summarize(f"{name} {hrs}", rows)

# --- split-half PERSISTENCE by session: is the US edge real or just this sample? ---
ordered = sorted(all_markets, key=lambda m: m["ts"])
half = len(ordered) // 2
early, late = ordered[:half], ordered[half:]


def sess_stats(markets, name):
    rows = [m for m in markets if session_of(m["hour"]) == name]
    if not rows:
        return (0, float("nan"))
    per_ct = [sum(m["fills"]) / len(m["fills"]) for m in rows]
    return (len(per_ct), sum(per_ct) / len(per_ct))


print()
print("== Split-half PERSISTENCE by session (does each session's edge hold across halves?) ==")
print(f"early markets: {len(early)} | late markets: {len(late)}  (split at median market time)")
print(f"{'bucket':<12}{'early n':>8}{'early c/ct':>12}{'late n':>8}{'late c/ct':>12}")
print("-" * 52)
for lbl, sel in (("OVERALL", None), ("asia 0-6", "asia"), ("eu 7-13", "eu"), ("us 14-23", "us")):
    if sel is None:
        e_pc = [sum(m["fills"]) / len(m["fills"]) for m in early]
        l_pc = [sum(m["fills"]) / len(m["fills"]) for m in late]
        en, em_ = len(e_pc), (sum(e_pc) / len(e_pc) if e_pc else float("nan"))
        ln, lm_ = len(l_pc), (sum(l_pc) / len(l_pc) if l_pc else float("nan"))
    else:
        en, em_ = sess_stats(early, sel)
        ln, lm_ = sess_stats(late, sel)
    print(f"{lbl:<12}{en:>8}{em_:>+12.2f}{ln:>8}{lm_:>+12.2f}")

us_e = sess_stats(early, "us")[1]
us_l = sess_stats(late, "us")[1]
best_e = max(("asia", "eu", "us"), key=lambda s: sess_stats(early, s)[1])
best_l = max(("asia", "eu", "us"), key=lambda s: sess_stats(late, s)[1])
print()
us_pos_both = (us_e > 0) and (us_l > 0)
us_best_both = (best_e == "us") and (best_l == "us")
if us_pos_both and us_best_both:
    print("US edge PERSISTS - positive AND the best session in BOTH halves. This is a")
    print("real candidate (not noise). BUT: validate as the NEXT iteration (paper, OOS) before")
    print("any live change, and NEVER switch B mid-test. Decay-watch on the OVERALL edge first.")
elif us_pos_both:
    print("US stays positive in both halves but isn't cleanly the best - weak/ambiguous.")
    print("Treat as not-yet-proven. Keep watching; do not change live sessions on this.")
else:
    print("US edge does NOT persist (flips sign across halves) - it's this-sample noise or")
    print("a decay artifact, the same story as the hours. Leave sessions alone.")
print(f"(best session early: {best_e} | best session late: {best_l})")

# --- FORWARD cohort: only markets at/after SINCE = a clean out-of-sample line ---
# None of these markets were used to form the "US is the surviving session"
# hypothesis, so this is the real forward confirmation: as it grows, does US
# stay CI-clear-of-zero while overall / Asia / EU do not?
if SINCE:
    fwd = [m for m in all_markets if m["ts"] >= SINCE]
    print()
    print(f"== FORWARD COHORT - markets since {SINCE} (clean out-of-sample) ==")
    print(f"{'bucket':<12}{'mkts':>6}{'total $':>11}{'net c/ct':>11}{'95% CI':>20}")
    print("-" * 60)
    summarize("OVERALL", fwd)
    print("-" * 60)
    for name, hrs in SESS:
        summarize(f"{name} {hrs}", [m for m in fwd if session_of(m["hour"]) == name])
    print("CONFIRMATION: US stays CI>0 here while overall/Asia/EU don't -> real. Few markets = wait.")

print()
print("Reads ONLY engine fills (manual trades excluded). On A these are paper $.")
print("Sessions partition the day cleanly; a market is bucketed by its first-fill UTC hour.")
print("Run the persistence section on A (B is far too sparse). The hour-level split-half test")
print("(eval_no_by_hour.py) said hours are noise; this asks the same question at session grain.")
