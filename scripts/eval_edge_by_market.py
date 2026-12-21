#!/usr/bin/env python3
"""Clustering-aware edge on NET PnL (CIs at the MARKET level, not per-fill).

Two corrections vs a naive read of eval_paper_trade:
  1. NET PnL: pnl_per_contract = payoff - price_cents - fee_cents
     (matches eval_by_hour.py line ~151 exactly - fees are real and large here).
  2. Independence: fills cluster by market (all fills on one 15-min market share
     ONE outcome), so the independent unit is the MARKET. Bootstrap across markets.

Traded hours only (the live LIVE_TRADING_HOURS set).
Run on Droplet A (paper) or B (live ledger):
    cd /root/kalshi-btc && python3 scripts/eval_edge_by_market.py
"""
import sqlite3
import sys
import random
from datetime import datetime, timezone
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
SINCE = sys.argv[2] if len(sys.argv) > 2 else "2026-06-09T16:49:17Z"
TRADED_HOURS = {1, 3, 4, 6, 8, 12, 13, 14, 16, 17, 18, 21, 22, 23}

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

mk = defaultdict(lambda: [0.0, 0])   # market -> [net_pnl_cents (contract-weighted), contracts]
sum_fill_net = 0.0
sum_fill_gross = 0.0
sum_fee = 0.0
n_fills = 0
for ts, tk, side, contracts, price_c, fee_c in con.execute(
        "select ts, market_ticker, side, contracts, price_cents, fee_cents "
        "from fills where ts >= ?", (SINCE,)):
    yw = settle.get(tk)
    if yw is None:
        continue
    try:
        hr = datetime.fromisoformat(ts).astimezone(timezone.utc).hour
    except Exception:
        continue
    if hr not in TRADED_HOURS:
        continue
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    payoff = 100 if ((s == "no" and yw == 0) or (s == "yes" and yw == 1)) else 0
    price = price_c or 0
    fee = fee_c or 0
    pnl_pc = payoff - price - fee          # NET, matches canonical eval
    c = contracts or 0
    mk[tk][0] += pnl_pc * c
    mk[tk][1] += c
    sum_fill_net += pnl_pc
    sum_fill_gross += (payoff - price)
    sum_fee += fee
    n_fills += 1

per_market = [v[0] / v[1] for v in mk.values() if v[1] > 0]   # NET contract-wtd edge per market
n_mkts = len(per_market)
if n_mkts == 0:
    print("no settled traded-hour fills found"); sys.exit(0)

mean_mkt = sum(per_market) / n_mkts
mean_fill_net = sum_fill_net / n_fills
mean_fill_gross = sum_fill_gross / n_fills
net_dollars = sum(v[0] for v in mk.values()) / 100.0

random.seed(0)
boot = sorted(sum(random.choice(per_market) for _ in range(n_mkts)) / n_mkts for _ in range(5000))
lo, hi = boot[125], boot[4874]   # 2.5% / 97.5%

print("== Clustering-aware NET edge (traded hours, since %s) ==" % SINCE)
print(f"markets = {n_mkts}   fills = {n_fills}   (~{n_fills/n_mkts:.1f} fills per market)")
print(f"per-fill GROSS (no fee) = {mean_fill_gross:+.2f} c/contract")
print(f"per-fill NET   (w/ fee)  = {mean_fill_net:+.2f} c/contract   <- fee drag = {mean_fill_gross-mean_fill_net:.2f} c/contract")
print(f"PER-MARKET NET mean = {mean_mkt:+.2f} c/contract   95% CI across markets [{lo:+.2f}, {hi:+.2f}]   <- use this one")
print(f"NET realized dollars (traded hours) = ${net_dollars:+.2f}")
print()
print("Gate: market-level NET CI lower bound vs +5c. Below +5 = positive but not a")
print("clean gate-clear once fees AND clustering are both honored.")
print("Note: ~%.1f fills/market means fees are paid ~%.1f times per economic position." % (n_fills/n_mkts, n_fills/n_mkts))
