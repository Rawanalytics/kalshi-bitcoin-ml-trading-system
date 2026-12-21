"""L3: LiveExecutor integration test against Kalshi demo API.

Goal: resolve the four open questions baked into src/execution/live.py
by hitting the real demo API with a tiny order, then verifying our
LiveExecutor wrapping parses the response correctly.

Run from project root:
    python3 scripts/l3_live_executor_demo.py

Uses kalshi_demo_private_key.pem (no real money risk). Places ONE 1-contract
test order, waits for fill, then flattens. Demo funds replenish monthly per
Kalshi - should have ample balance.

What we resolve:
    Q1: Fee units - cents or dollars-decimal?
    Q2: Maker/taker field name - is_taker, is_maker, or both?
    Q3: trade_id presence - is it always in the fills response?
    Q4: Fill latency - how long after create_order returns is fill visible?

Then runs Phase B: instantiate LiveExecutor, execute an OrderIntent,
verify the resulting Fill object matches what we'd want.

Phase A prints the raw responses, so a field that differs from what live.py
assumes shows in the output.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

# Force demo env before importing config - protects against accidentally
# using prod credentials if KALSHI_ENV was set to "prod" in shell.
os.environ["KALSHI_ENV"] = "demo"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.execution.live import LiveExecutor, make_client_order_id
from src.kalshi_client.config import load_config
from src.kalshi_client.rest import KalshiREST
from src.paper_trade.events import OrderIntent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("l3")


def banner(title: str) -> None:
    print()
    print("=" * 68)
    print(f" {title}")
    print("=" * 68)


async def find_liquid_market(
    rest: KalshiREST, *, max_wait_s: float = 60.0, top_n_per_pass: int = 15,
) -> tuple[dict | None, dict | None]:
    """Scan ALL open demo markets sorted by 24h volume, probe orderbooks,
    return the first with actual resting bids. Retries up to max_wait_s
    because demo books can flicker between active and empty.

    Returns (market_summary_dict, orderbook_dict) or (None, None) on timeout.

    Why not just KXBTC15M: demo BTC markets are thin (often 0-1 contract
    of liquidity). To resolve the four open questions in live.py we need
    ANY fill we can observe, regardless of underlying market - the field
    shape from /portfolio/fills is the same across series.
    """
    deadline = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=max_wait_s)
    attempt = 0
    while pd.Timestamp.now(tz="UTC") < deadline:
        attempt += 1
        try:
            resp = await rest.get_markets(status="open", limit=200)
        except Exception as e:
            log.warning("get_markets failed (attempt %d): %s; sleeping 3s", attempt, e)
            await asyncio.sleep(3.0)
            continue
        markets = resp.get("markets", []) or []

        def _vol(m: dict) -> float:
            v = m.get("volume_24h_fp") or m.get("volume") or 0
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0

        markets.sort(key=lambda m: -_vol(m))
        log.info(
            "attempt %d: scanning top %d of %d open markets...",
            attempt, min(top_n_per_pass, len(markets)), len(markets),
        )
        for m in markets[:top_n_per_pass]:
            ticker = m["ticker"]
            try:
                ob = await rest.get_orderbook(ticker, depth=5)
            except Exception as e:
                log.debug("orderbook fetch failed for %s: %s", ticker, e)
                continue
            yes_bids = (ob.get("orderbook_fp", {}) or {}).get("yes_dollars") or []
            no_bids = (ob.get("orderbook_fp", {}) or {}).get("no_dollars") or []
            if yes_bids or no_bids:
                log.info(
                    "FOUND liquid market: %s | vol_24h=%.2f | yes_bid_levels=%d | no_bid_levels=%d",
                    ticker, _vol(m), len(yes_bids), len(no_bids),
                )
                return m, ob
        log.info("attempt %d: no liquidity in top %d markets; sleeping 5s", attempt, top_n_per_pass)
        await asyncio.sleep(5.0)
    log.error("No liquid demo market found within %.0fs", max_wait_s)
    return None, None


async def phase_a_raw_exploration(rest: KalshiREST) -> dict | None:
    """Place a 1-contract IOC test order, capture raw responses, answer
    the four open questions. Returns the matching fill dict for Phase B."""

    banner("PHASE A: raw REST exploration")

    # Balance
    log.info("Checking demo balance...")
    balance = await rest.get_balance()
    print("balance response:")
    print(json.dumps(balance, indent=2))
    bal = balance.get("balance") or balance.get("balance_cents") or 0
    try:
        bal_int = int(bal)
    except (TypeError, ValueError):
        bal_int = 0
    if bal_int < 100:
        log.error(
            "Demo balance looks low (%s). Top up via Kalshi demo UI or wait "
            "for monthly auto-refill, then re-run.", bal_int,
        )
        return None

    # Market discovery with orderbook probe - actually checks liquidity
    # rather than trusting market-summary bid/ask fields. Retries up to 60s.
    log.info("Finding a liquid demo market (probing orderbooks)...")
    market, ob = await find_liquid_market(rest, max_wait_s=60.0, top_n_per_pass=15)
    if market is None or ob is None:
        log.error(
            "No liquid demo markets found across all open markets within 60s. "
            "Demo activity may be dead. Try again later or top up demo funds "
            "and seed liquidity by hand in the Kalshi demo UI."
        )
        return None
    ticker = market["ticker"]
    log.info("Picked market: %s | title=%r", ticker, market.get("title"))
    print("market summary:")
    print(json.dumps(market, indent=2))
    print("orderbook response:")
    print(json.dumps(ob, indent=2))

    # Parse the orderbook to pick a side with liquidity. Kalshi returns
    # bids on BOTH sides ("yes_dollars" = YES bids; "no_dollars" = NO bids).
    # A NO bid at price p implies a YES ASK at (1 - p). To buy YES as a
    # taker, we lift the implicit YES ASK derived from the NO bids.
    yes_bids = (ob.get("orderbook_fp", {}) or {}).get("yes_dollars") or []
    no_bids = (ob.get("orderbook_fp", {}) or {}).get("no_dollars") or []
    log.info("Orderbook: yes_bids=%d levels, no_bids=%d levels", len(yes_bids), len(no_bids))

    if no_bids:
        # Best NO bid -> implied YES ask
        no_bid_price = float(no_bids[0][0])
        implied_yes_ask_cents = int(round((1.0 - no_bid_price) * 100))
        side, action = "yes", "buy"
        # Cross the spread: limit at implied_yes_ask so it lifts the NO bid.
        limit_cents = implied_yes_ask_cents
        log.info(
            "Strategy: YES BUY LIMIT at %d cents (lifts NO bid at $%.2f)",
            limit_cents, no_bid_price,
        )
    elif yes_bids:
        # No NO-side liquidity but YES bids exist -> sell YES (take the bid)
        yes_bid_price = float(yes_bids[0][0])
        side, action = "yes", "sell"
        limit_cents = int(round(yes_bid_price * 100))
        log.info(
            "Strategy: YES SELL LIMIT at %d cents (hits YES bid at $%.2f)",
            limit_cents, yes_bid_price,
        )
    else:
        log.error("No liquidity on either side of this market. Skipping.")
        return None

    ts = pd.Timestamp.now(tz="UTC")
    coid = f"l3a-{int(ts.timestamp() * 1000)}"
    log.info(
        "Placing 1-contract %s %s LIMIT @ %dc, coid=%s",
        action.upper(), side.upper(), limit_cents, coid,
    )
    try:
        # No time_in_force - Kalshi rejects "IOC"/"GTC"/"FOK" strings.
        # Platform default (GTC) applies. We'll cancel any unfilled remainder.
        order_resp = await rest.create_order(
            ticker=ticker,
            side=side,
            action=action,
            type_="limit",
            count=1,
            client_order_id=coid,
            yes_price=limit_cents if side == "yes" else None,
            no_price=limit_cents if side == "no" else None,
        )
    except Exception as e:
        log.error("create_order failed: %s", e)
        return None
    print("create_order response:")
    print(json.dumps(order_resp, indent=2))
    placed_order_id = (order_resp or {}).get("order", {}).get("order_id")

    # Poll fills with timing. Filter by order_id (NOT client_order_id -
    # Kalshi /portfolio/fills response does not include client_order_id;
    # verified in the first demo fill on 2026-06-11).
    log.info("Polling /portfolio/fills (every 0.25s, up to 5s)...")
    matching: list[dict] = []
    poll_start = pd.Timestamp.now(tz="UTC")
    for attempt in range(20):
        fills_resp = await rest.get_fills(ticker=ticker, limit=20)
        fills = fills_resp.get("fills") or []
        matching = [f for f in fills if f.get("order_id") == placed_order_id]
        if matching:
            elapsed_s = (pd.Timestamp.now(tz="UTC") - poll_start).total_seconds()
            log.info(
                "Got %d matching fill(s) after %d poll(s) (~%.2fs)",
                len(matching), attempt + 1, elapsed_s,
            )
            break
        await asyncio.sleep(0.25)
    else:
        log.warning("No matching fills after 5s. Order may not have filled.")
        print("Final fills response:")
        print(json.dumps(fills_resp, indent=2))
        # Cancel the resting order so we don't leave a stale demo order behind
        if placed_order_id:
            try:
                await rest.cancel_order(placed_order_id)
                log.info("Cancelled resting order_id=%s", placed_order_id)
            except Exception as e:
                log.warning("Cancel failed: %s - clean up manually in demo UI", e)
        return None

    print("matched fill(s):")
    print(json.dumps(matching, indent=2))

    # Q1-Q4 analysis. Kalshi uses string-encoded dollar prices in the field
    # `yes_price_dollars`, not the integer `yes_price` we initially assumed.
    fill = matching[0]
    try:
        yes_price = int(round(float(fill.get("yes_price_dollars", "0")) * 100))
    except (TypeError, ValueError):
        yes_price = 0

    banner("Q1: Fee units")
    fee_field = (
        "fee_cost" if "fee_cost" in fill
        else "fees" if "fees" in fill
        else "fee" if "fee" in fill
        else None
    )
    if fee_field is None:
        print("    NO fee field found in fill. Keys present:", list(fill.keys()))
    else:
        fee_raw = fill[fee_field]
        # Kalshi taker formula: ceil(0.07 * 100 * p * (1-p)) in cents per contract
        # At yes_price=p_cents, expected taker fee in cents:
        p = yes_price / 100.0
        expected_cents = 0.07 * 100 * p * (1 - p)
        print(f"    field name: {fee_field!r}")
        print(f"    value: {fee_raw!r} (type {type(fee_raw).__name__})")
        try:
            f = float(fee_raw)
            print(f"    if cents:           {f:.4f} c per contract")
            print(f"    if dollars-decimal: {f * 100:.4f} c per contract")
            print(f"    expected for taker at yes_price={yes_price}: {expected_cents:.4f} c per contract")
            # Determine which interpretation matches
            if abs(f - expected_cents) < abs(f * 100 - expected_cents):
                print(f"    => VERDICT: fee appears to be in CENTS")
            else:
                print(f"    => VERDICT: fee appears to be in DOLLARS-DECIMAL")
        except (TypeError, ValueError):
            print(f"    could not convert to float for analysis")

    banner("Q2: Maker/taker field")
    print(f"    is_taker: {fill.get('is_taker')!r}")
    print(f"    is_maker: {fill.get('is_maker')!r}")
    print(f"    taker_side: {fill.get('taker_side')!r}")
    print(f"    (we placed a MARKET order, expect this to indicate taker)")

    banner("Q3: trade_id presence")
    candidates = ["trade_id", "fill_id", "id", "execution_id"]
    for key in candidates:
        print(f"    {key}: {fill.get(key)!r}")
    print(f"    all keys in fill: {sorted(fill.keys())}")

    banner("Q4: Fill latency")
    visible_after_polls = attempt + 1
    print(f"    fill visible after ~{visible_after_polls * 0.25:.2f}s ({visible_after_polls} polls of 0.25s)")
    print(f"    current fill_poll_timeout_s in live.py default: 2.0s")
    if visible_after_polls * 0.25 > 1.5:
        print(f"    => CAUTION: cutting it close to the 2s default - consider raising to 3s")

    return fill


async def _safe_flatten(rest: KalshiREST, ticker: str, contracts: int, side: str) -> None:
    """Best-effort flatten of a position. Doesn't raise."""
    if contracts <= 0:
        return
    coid = f"l3-flatten-{int(pd.Timestamp.now(tz='UTC').timestamp() * 1000)}"
    try:
        action = "sell"
        log.info("Flattening: %s %s %d on %s, coid=%s", action, side, contracts, ticker, coid)
        # No time_in_force; market order executes immediately. If somehow
        # it doesn't fill we'll need manual cleanup, but for binary markets
        # a market sell at the current bid should always fill.
        resp = await rest.create_order(
            ticker=ticker,
            side=side,
            action=action,
            type_="market",
            count=contracts,
            client_order_id=coid,
        )
        log.info("Flatten resp status: %s", (resp or {}).get("order", {}).get("status"))
    except Exception as e:
        log.warning(
            "Flatten failed (%s) - go manually flatten %d %s on %s in Kalshi demo UI",
            e, contracts, side, ticker,
        )


async def phase_b_live_executor(rest: KalshiREST, ticker: str) -> None:
    """Instantiate LiveExecutor and run a 1-contract intent through it.
    Verifies our wrapping parses the real Kalshi response correctly."""

    banner("PHASE B: LiveExecutor end-to-end")

    executor = LiveExecutor(
        rest, market_ticker=ticker,
        fill_poll_timeout_s=3.0, fill_poll_interval_s=0.25,
    )
    # Phase B uses a LIMIT order at the crossing price (same as Phase A) so
    # we test both the order-placement and fill-parsing code paths against
    # the same conditions Phase A succeeded under. Market-order translation
    # is unit-tested via tests/test_live_executor.py - no need to also burn
    # a real demo fill on it.
    intent = OrderIntent(
        market_ticker=ticker,
        side="yes",
        action="buy",
        type_="limit",
        contracts=1,
        limit_price_cents=99,  # crosses the implied YES ask
        reason="l3-phase-b-verification",
    )
    ts = pd.Timestamp.now(tz="UTC")
    log.info("Running LiveExecutor.execute() on intent: %s", intent)

    result = await executor.execute(intent, latest_ob=None, ts=ts)

    print("ExecutionResult:")
    print(f"  fills: {len(result.fills)}")
    for i, f in enumerate(result.fills):
        print(f"  fill[{i}]: contracts={f.contracts}  price_cents={f.price_cents}  "
              f"fee_cents={f.fee_cents:.4f}  is_maker={f.is_maker}  side={f.side}  action={f.action}")
    print(f"  unfilled_contracts: {result.unfilled_contracts}")
    print(f"  rejection_reason: {result.rejection_reason}")

    if result.fills:
        f = result.fills[0]
        # Sanity checks
        ok = True
        if f.contracts != 1:
            print(f"  WARN: expected 1 contract, got {f.contracts}")
            ok = False
        if not (1 <= f.price_cents <= 99):
            print(f"  WARN: price_cents={f.price_cents} outside [1,99] - suspicious")
            ok = False
        if f.fee_cents < 0:
            print(f"  WARN: negative fee_cents={f.fee_cents}")
            ok = False
        # taker fee at p in [0.05, 0.95] ranges from 0.33 to 1.75 cents
        # if fee_cents is way outside that, fee-unit assumption is wrong
        if f.fee_cents > 5.0:
            print(f"  WARN: fee_cents={f.fee_cents} unusually high - fee unit may be wrong (should be dollars-decimal x 100)")
        if f.fee_cents < 0.01 and f.price_cents not in (0, 100):
            print(f"  WARN: fee_cents={f.fee_cents} unusually low - fee unit may be wrong")
        if ok and 0.01 < f.fee_cents < 5.0:
            print("  OK: Fill shape passes sanity checks. LiveExecutor parsing is correct under current assumptions.")
    else:
        print("  No fills - could be IOC race condition. Inspect log above.")

    # Flatten
    await _safe_flatten(rest, ticker, 1 if result.fills else 0, "yes")
    if not result.fills:
        log.info("Nothing to flatten (no fills).")


async def main() -> int:
    cfg = load_config(env="demo")
    log.info(
        "demo config: env=%s base_url=%s api_key=%s... key=%s",
        cfg.env, cfg.rest_base_url, cfg.api_key_id[:8], cfg.private_key_path,
    )
    if cfg.env != "demo":
        log.error("Refusing to run against env=%s - this script is demo-only", cfg.env)
        return 1

    async with KalshiREST(cfg) as rest:
        fill = await phase_a_raw_exploration(rest)
        if fill is None:
            log.warning("Phase A could not produce a fill - skipping Phase B.")
            return 1
        ticker = fill["ticker"]
        await phase_b_live_executor(rest, ticker)

    banner("DONE")
    print("The Q1-Q4 sections above show the field names and units. If one differs")
    print("from src/execution/live.py, change it there and re-run")
    print("the unit tests:")
    print("    python3 tests/test_live_executor.py")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
