"""Run the paper-trading engine.

Usage:
    python -m scripts.run_paper_trade --strategy noop

Discovers the active KXBTC15M market, subscribes to its Kalshi orderbook,
streams BTC trades from Coinbase, and runs the chosen strategy. Logs every
fill. Stop with Ctrl-C - flushes state cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from src.paper_trade.engine import (
    EngineConfig,
    PaperTradeEngine,
    find_active_kxbtc15m_market,
)
from src.strategies.mean_reversion import MeanReversion
from src.strategies.momentum_cusum import MomentumCusum
from src.strategies.noop import noop_strategy
from src.strategies.random_50_50 import Random5050
from src.strategies.v12_model import V12Config, V12Model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("paper_trade")


def _build_strategy(
    name: str,
    *,
    bankroll_usd: float,
    shadow_mode: bool = True,
    allowed_sessions: tuple[str, ...] = ("asia", "eu", "us"),
):
    if name == "noop":
        return noop_strategy
    if name == "random_50_50":
        return Random5050(seed=42, contracts_per_bet=1)
    if name == "momentum_cusum":
        return MomentumCusum(bankroll_usd=bankroll_usd)
    if name == "mean_reversion":
        return MeanReversion(bankroll_usd=bankroll_usd)
    if name == "v12_model":
        return V12Model(V12Config(
            shadow_mode=shadow_mode,
            bankroll_usd=bankroll_usd,
            allowed_sessions=allowed_sessions,
        ))
    raise ValueError(f"Unknown strategy: {name}")


STRATEGY_NAMES = [
    "noop", "random_50_50", "momentum_cusum", "mean_reversion", "v12_model",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strategy", default="noop", choices=STRATEGY_NAMES)
    p.add_argument("--market", default=None,
                   help="KXBTC15M ticker. If omitted, picks the soonest-expiring open market.")
    p.add_argument("--bankroll-usd", type=float, default=100.0,
                   help="Notional bankroll for bet sizing (default: $100).")
    p.add_argument("--dollar-threshold", type=float, default=50_000.0)
    p.add_argument("--tick-store-path", type=Path, default=Path("data"))
    p.add_argument("--trade-log-path", type=Path, default=Path("data/paper_trade.sqlite"))
    p.add_argument("--shadow-mode", action="store_true", default=True,
                   help="(v12_model only) Log signals but emit no orders. Default ON for safety.")
    p.add_argument("--no-shadow", dest="shadow_mode", action="store_false",
                   help="(v12_model only) Disable shadow mode and emit real OrderIntents.")
    p.add_argument(
        "--sessions",
        default="asia,eu,us",
        help=(
            "(v12_model only) Comma-separated UTC session windows to trade in. "
            "Default: 'asia,eu,us' (all). "
            "Bucketing: asia=00-06 UTC, eu=07-13, us=14-23."
        ),
    )
    return p.parse_args()


async def main() -> None:
    args = parse_args()

    # IMPORTANT: build the strategy ONCE outside the per-market loop.
    # The V12Model strategy carries heavy state (model load + 30h disk preload
    # of BTC bars + settlement history load - total ~3 min). With the outer
    # loop creating a fresh strategy each market, we'd lose 3 min per 15-min
    # market = 20% trading-time overhead. By building the strategy once and
    # reusing across markets, the bar buffer continuously accumulates live
    # ticks via the Coinbase WS, and the model stays in RAM. Per-market state
    # (Kalshi trade buffer, market_state dict) is naturally keyed by ticker
    # so it transitions cleanly when the market changes.
    # Parse the session filter.
    allowed_sessions = tuple(
        s.strip().lower() for s in args.sessions.split(",") if s.strip()
    )
    valid_sessions = {"asia", "eu", "us"}
    bad = set(allowed_sessions) - valid_sessions
    if bad:
        raise SystemExit(
            f"--sessions got unknown values {bad}. Valid: asia, eu, us."
        )
    if not allowed_sessions:
        raise SystemExit("--sessions cannot be empty.")
    log.info(
        "Trading sessions enabled: %s (UTC hours: asia=0-6, eu=7-13, us=14-23)",
        ",".join(allowed_sessions),
    )

    strategy = _build_strategy(
        args.strategy,
        bankroll_usd=args.bankroll_usd,
        shadow_mode=args.shadow_mode,
        allowed_sessions=allowed_sessions,
    )

    # Outer loop: pick active market, run engine until its watchdog fires
    # (market close), then repeat with the next market. Replaces the shell
    # `while true` loop entirely - no preload overhead between markets.
    outer_stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    def _signal_outer_stop():
        log.info("Caught signal; setting outer_stop")
        outer_stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _signal_outer_stop)

    cycle = 0
    while not outer_stop.is_set():
        cycle += 1
        try:
            market = args.market if (args.market and cycle == 1) else await find_active_kxbtc15m_market()
        except RuntimeError as e:
            # No suitable market right now (we're inside the 3-min picker buffer
            # or between buckets). Wait briefly and retry.
            log.warning("find_active_kxbtc15m_market: %s; sleeping 20s and retrying", e)
            try:
                await asyncio.wait_for(outer_stop.wait(), timeout=20.0)
            except asyncio.TimeoutError:
                pass
            continue

        cfg = EngineConfig(
            market_ticker=market,
            dollar_bar_threshold=args.dollar_threshold,
            tick_store_path=args.tick_store_path,
            trade_log_path=args.trade_log_path,
            strategy_name=args.strategy,
        )
        engine = PaperTradeEngine(cfg, strategy=strategy)
        log.info("=== Cycle %d: starting engine on %s ===", cycle, market)
        try:
            await engine.run()
        except Exception as exc:
            log.exception("Engine run raised: %s", exc)
            # Pause briefly before retrying to avoid tight loop on persistent errors
            try:
                await asyncio.wait_for(outer_stop.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass
        log.info("=== Cycle %d complete ===", cycle)
        # Brief inter-market pause (1s) so logs settle. The watchdog already
        # added 5s past close in its sleep, so by now the previous market is
        # truly settled and the next bucket is likely available.
        try:
            await asyncio.wait_for(outer_stop.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            pass

    log.info("Outer loop stopped after %d cycles", cycle)


if __name__ == "__main__":
    asyncio.run(main())
