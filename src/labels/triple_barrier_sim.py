"""Triple-barrier execution simulator for Kalshi NO bets given tick-level Kalshi trades.

For each entry event (bear-flow signal at time T, market closing at T_close):
  - Entry: BUY NO at the last observed yes_ask price (= 100 - yes_ask cents to enter)
    OR at midpoint if you specify --use-midpoint (favorable assumption for backtest)
  - Then for each subsequent Kalshi trade in that market until T_close:
      * Compute current "implied YES price" from the trade's yes_price
      * Track our position's mark-to-market value
      * If P/L on our NO position hits +TP_pct -> exit at that price (TAKE PROFIT)
      * If P/L hits -SL_pct -> exit at that price (STOP LOSS)
      * Else continue
  - If neither barrier hit by close, hold to settlement (yes_won -> 0; not yes_won -> 100)

Returns a label per entry event:
   "tp" | "sl" | "settle_win" | "settle_loss"
plus realized PnL per contract (cents, after specified fee).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TripleBarrierConfig:
    tp_cents: float = 25.0       # exit on +25c gain
    sl_cents: float = 20.0       # exit on -20c loss
    fee_cents: float = 3.0       # taker fee per contract
    use_midpoint_entry: bool = True  # if True, enter at YES midpoint; else at yes_ask (worse fill)


@dataclass(frozen=True)
class TripleBarrierResult:
    outcome: str          # "tp" | "sl" | "settle_win" | "settle_loss"
    entry_price: float    # YES price (cents) at entry - what we paid for NO = 100 - this
    exit_price: float     # YES price (cents) at exit - what we sold NO for = 100 - this
    pnl_gross: float      # cents per contract before fees
    pnl_net: float        # cents per contract after fees
    holding_minutes: float


def load_market_trades(base: Path, market_ticker: str) -> pd.DataFrame | None:
    """Read tick-level trades parquet for one market. Returns sorted-by-ts DF or None."""
    files = list(base.glob(f"*/{market_ticker}.parquet"))
    if not files:
        return None
    df = pd.read_parquet(files[0])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def simulate_one_entry(
    market_trades: pd.DataFrame,
    entry_ts: pd.Timestamp,
    market_close_ts: pd.Timestamp,
    yes_won_at_settlement: bool,
    config: TripleBarrierConfig,
    *,
    entry_yes_quote_at_signal: int | None = None,
) -> TripleBarrierResult | None:
    """Simulate triple-barrier execution for a single NO bet entry.

    entry_yes_quote_at_signal: the YES price (cents) we pay for NO = 100 - this.
        If None, find the first trade at or after entry_ts and use its yes_price.
    """
    if market_trades is None or market_trades.empty:
        return None

    # Find entry price
    if entry_yes_quote_at_signal is not None:
        entry_yes = float(entry_yes_quote_at_signal)
    else:
        future = market_trades[market_trades["ts"] >= entry_ts]
        if future.empty:
            return None
        entry_yes = float(future.iloc[0]["yes_price"])

    # NO entry cost = 100 - YES price (we pay this; we're long NO)
    no_entry_cost = 100.0 - entry_yes

    # Walk forward through subsequent trades
    after = market_trades[market_trades["ts"] > entry_ts]
    after = after[after["ts"] <= market_close_ts]

    for _, t in after.iterrows():
        yes_now = float(t["yes_price"])
        # Our NO position's mark = 100 - YES (what someone would pay us to take it)
        no_mark = 100.0 - yes_now
        pnl_per_contract = no_mark - no_entry_cost  # gross, no fees yet

        if pnl_per_contract >= config.tp_cents:
            holding_min = (t["ts"] - entry_ts).total_seconds() / 60.0
            return TripleBarrierResult(
                outcome="tp",
                entry_price=entry_yes,
                exit_price=yes_now,
                pnl_gross=pnl_per_contract,
                pnl_net=pnl_per_contract - 2 * config.fee_cents,  # entry + exit fee
                holding_minutes=holding_min,
            )
        if pnl_per_contract <= -config.sl_cents:
            holding_min = (t["ts"] - entry_ts).total_seconds() / 60.0
            return TripleBarrierResult(
                outcome="sl",
                entry_price=entry_yes,
                exit_price=yes_now,
                pnl_gross=pnl_per_contract,
                pnl_net=pnl_per_contract - 2 * config.fee_cents,
                holding_minutes=holding_min,
            )

    # Time barrier - held to settlement
    if yes_won_at_settlement:
        # YES won -> NO settles to 0, we lose entry cost
        no_settlement_value = 0.0
    else:
        # NO won -> NO settles to 100, we get full payout
        no_settlement_value = 100.0
    pnl_gross = no_settlement_value - no_entry_cost
    holding_min = (market_close_ts - entry_ts).total_seconds() / 60.0
    return TripleBarrierResult(
        outcome="settle_win" if not yes_won_at_settlement else "settle_loss",
        entry_price=entry_yes,
        exit_price=100 - no_settlement_value,
        pnl_gross=pnl_gross,
        pnl_net=pnl_gross - config.fee_cents,  # only entry fee - settlement is free
        holding_minutes=holding_min,
    )
