"""L4b probe: dump /portfolio/positions response shape against Kalshi demo.

Before writing reconciliation code that filters/parses position dicts, capture
the actual response shape. The fills response had surprises of this kind
(client_order_id absent, fee_cost vs fees, count_fp string-encoding etc.).

Strategy:
    1. Connect to demo as `KALSHI_ENV=demo`.
    2. List positions filtered to whatever ticker we know we just held
       (use a recent fill's ticker).
    3. Also list all positions (no ticker filter).
    4. Dump raw JSON for both responses + identify the field names we'll
       need for reconciliation:
            - per-position net contracts (YES vs NO)
            - market ticker
            - is the position closed/expired?
            - any "pending order" info?
    5. Also fetch current open orders (/portfolio/orders) to understand
       what an unfilled limit looks like server-side.

Run inside Docker on Droplet B:
    docker compose run --rm v12-engine python scripts/l4b_probe_positions.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# Force demo before importing config
os.environ["KALSHI_ENV"] = "demo"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kalshi_client.config import load_config
from src.kalshi_client.rest import KalshiREST

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("l4b")


def banner(title: str) -> None:
    print()
    print("=" * 68)
    print(f" {title}")
    print("=" * 68)


async def main() -> int:
    cfg = load_config(env="demo")
    log.info("demo config loaded: env=%s api_key=%s...", cfg.env, cfg.api_key_id[:8])

    async with KalshiREST(cfg) as rest:
        # --- positions, no ticker filter ---
        banner("GET /portfolio/positions (no filter)")
        try:
            resp = await rest.get_positions()
            print(json.dumps(resp, indent=2))
        except Exception as e:
            log.error("get_positions() failed: %s", e)
            return 1

        # Pull out a recent ticker from the response if any positions exist
        recent_ticker = None
        market_positions = (resp or {}).get("market_positions") or []
        if market_positions:
            recent_ticker = market_positions[0].get("ticker")

        # --- positions, filtered to one ticker ---
        if recent_ticker:
            banner(f"GET /portfolio/positions?ticker={recent_ticker}")
            try:
                resp = await rest.get_positions(ticker=recent_ticker)
                print(json.dumps(resp, indent=2))
            except Exception as e:
                log.error("get_positions(ticker=%s) failed: %s", recent_ticker, e)

        # --- balance for context ---
        banner("GET /portfolio/balance")
        try:
            bal = await rest.get_balance()
            print(json.dumps(bal, indent=2))
        except Exception as e:
            log.error("get_balance() failed: %s", e)

        # --- recent fills for context (limit 5) ---
        banner("GET /portfolio/fills (limit=5, recent ones for context)")
        try:
            fills = await rest.get_fills(limit=5)
            print(json.dumps(fills, indent=2))
        except Exception as e:
            log.error("get_fills() failed: %s", e)

    banner("ANALYSIS")
    print()
    print("Field-shape questions for the reconciliation:")
    print("  Q1: Per-position net contracts field name (position, position_fp, etc.)")
    print("  Q2: How is YES vs NO distinguished? Separate rows? Sign of position?")
    print("  Q3: Is there an outstanding orders count / resting orders field?")
    print("  Q4: Position 'cost basis' representation - string $? int cents?")
    print("  Q5: Settled / closed positions - are they returned with position=0?")
    print()
    print("With these answered, the reconciliation logic in LiveExecutor")
    print("can correctly diff Kalshi's view against internal PositionBook.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
