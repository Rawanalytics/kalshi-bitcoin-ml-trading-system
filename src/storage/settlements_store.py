"""Settlement tracking + realized PnL for v12 strategy.

Single source of truth for "did this market settle YES or NO?"

The settlements table in SQLite is populated lazily from:
- data/kalshi/candles/ parquet files (preferred)
- Kalshi public REST API (fallback)

Once a market is in the settlements table, no re-lookup is needed.

Used by:
- BankrollManager (current bankroll = starting + realized PnL)
- CircuitBreaker Tier 5 (daily realized loss limit)
- CircuitBreaker Tier 6 (rolling 7-day realized loss limit)
"""
from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
KALSHI_PROD_BASE = "https://api.elections.kalshi.com/trade-api/v2"


@dataclass
class SettlementsStoreConfig:
    paper_trade_db: Path = field(default_factory=lambda: Path("data/paper_trade.sqlite"))
    candles_root: Path = field(default_factory=lambda: Path("data/kalshi/candles"))
    use_api_fallback: bool = True
    resolve_throttle_seconds: float = 300.0  # max once per 5 min for resolve scan
    pnl_cache_ttl_seconds: float = 60.0      # cache realized_pnl_cents results


class SettlementsStore:
    """Lazy-resolution settlement tracker with cached PnL queries."""

    def __init__(self, cfg: Optional[SettlementsStoreConfig] = None):
        self.cfg = cfg or SettlementsStoreConfig()
        self._last_resolve_ts: float = 0.0
        self._pnl_cache: dict = {}
        self._init_table()

    # --- schema --------------------------------------------------------------

    def _init_table(self) -> None:
        try:
            with sqlite3.connect(str(self.cfg.paper_trade_db)) as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS settlements (
                        market_ticker TEXT PRIMARY KEY,
                        settled_at    TEXT NOT NULL,
                        yes_won       INTEGER NOT NULL,
                        source        TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_settlements_at ON settlements(settled_at);
                """)
                conn.commit()
        except Exception as exc:
            log.warning("SettlementsStore: init failed: %s", exc)

    # --- ticker / parquet / api helpers --------------------------------------

    def _parse_close_ts_from_ticker(self, ticker: str) -> Optional[datetime]:
        try:
            body = ticker.split("-")[1]
            yy = "20" + body[:2]
            mmm = body[2:5]
            dd = body[5:7]
            hh = body[7:9]
            mm = body[9:11]
            et_dt = datetime.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
            return et_dt.replace(tzinfo=ET).astimezone(timezone.utc)
        except Exception:
            return None

    def _yes_won_from_parquet(self, ticker: str) -> Optional[bool]:
        if not self.cfg.candles_root.is_dir():
            return None
        try:
            import pandas as pd
            for p in self.cfg.candles_root.glob(f"*/{ticker}.parquet"):
                try:
                    df = pd.read_parquet(p)
                    if df.empty:
                        continue
                    last = df.iloc[-1]
                    last_yes = last.get("yes_close")
                    if pd.isna(last_yes):
                        last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
                    if pd.isna(last_yes):
                        continue
                    return bool(last_yes >= 50)
                except Exception:
                    continue
        except Exception:
            return None
        return None

    def _yes_won_from_api(self, ticker: str) -> Optional[bool]:
        close_ts = self._parse_close_ts_from_ticker(ticker)
        if close_ts is None:
            return None
        start_ts = int(close_ts.timestamp()) - 16 * 60
        end_ts = int(close_ts.timestamp()) + 60
        url = f"{KALSHI_PROD_BASE}/series/KXBTC15M/markets/{ticker}/candlesticks"
        try:
            import httpx
            with httpx.Client() as client:
                resp = client.get(
                    url,
                    params={"start_ts": start_ts, "end_ts": end_ts, "period_interval": 1},
                    timeout=10.0,
                )
            if resp.status_code != 200:
                return None
            candles = resp.json().get("candlesticks", []) or []
            for c in reversed(candles):
                price = c.get("price") or {}
                close_str = price.get("close_dollars") or price.get("previous_dollars")
                if close_str is None:
                    continue
                try:
                    close_cents = int(round(float(close_str) * 100))
                    return bool(close_cents >= 50)
                except (ValueError, TypeError):
                    continue
        except Exception:
            return None
        return None

    def _record_settlement(self, ticker: str, yes_won: bool, source: str) -> None:
        try:
            with sqlite3.connect(str(self.cfg.paper_trade_db)) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO settlements "
                    "(market_ticker, settled_at, yes_won, source) VALUES (?, ?, ?, ?)",
                    (ticker, datetime.now(timezone.utc).isoformat(), int(yes_won), source),
                )
                conn.commit()
        except Exception as exc:
            log.warning("SettlementsStore: record failed for %s: %s", ticker, exc)

    # --- public API ----------------------------------------------------------

    def resolve_unsettled(self, *, strategy_name: str = "v12_model", limit: int = 500) -> int:
        """Find markets in fills without settlements; resolve via parquet/API."""
        now = time.time()
        if now - self._last_resolve_ts < self.cfg.resolve_throttle_seconds:
            return 0
        self._last_resolve_ts = now

        try:
            with sqlite3.connect(str(self.cfg.paper_trade_db)) as conn:
                rows = conn.execute(
                    """SELECT DISTINCT f.market_ticker
                       FROM fills f
                       LEFT JOIN settlements s ON f.market_ticker = s.market_ticker
                       WHERE f.strategy = ? AND s.market_ticker IS NULL
                       ORDER BY f.ts DESC
                       LIMIT ?""",
                    (strategy_name, limit),
                ).fetchall()
                tickers = [r[0] for r in rows]
        except Exception as exc:
            log.warning("SettlementsStore: resolve query failed: %s", exc)
            return 0

        now_utc = datetime.now(timezone.utc)
        resolved = 0
        api_calls = 0
        for ticker in tickers:
            close_ts = self._parse_close_ts_from_ticker(ticker)
            if close_ts is None or close_ts > now_utc:
                continue  # future or unparseable - skip
            yes_won = self._yes_won_from_parquet(ticker)
            source = "parquet"
            if yes_won is None and self.cfg.use_api_fallback:
                yes_won = self._yes_won_from_api(ticker)
                source = "api"
                api_calls += 1
            if yes_won is None:
                continue
            self._record_settlement(ticker, yes_won, source)
            resolved += 1
        if resolved > 0:
            log.info(
                "SettlementsStore: resolved %d new settlements (api_calls=%d)",
                resolved, api_calls,
            )
        self._pnl_cache.clear()
        return resolved

    def realized_pnl_cents(
        self,
        *,
        since_iso: Optional[str] = None,
        strategy_name: str = "v12_model",
    ) -> int:
        """Realized PnL (cents) for SETTLED fills since the timestamp.

        Formula per fill:
            payoff_per_contract = 100 if won_my_side else 0
            pnl = (payoff_per_contract - price_cents) * contracts - fee_cents

        Note: fee_cents is the TOTAL fee for the fill, not per-contract.
        scripts/eval_paper_trade.py multiplies it by the contracts, so its
        results are slightly lower than the ones here.
        """
        self.resolve_unsettled(strategy_name=strategy_name)
        cache_key = (since_iso, strategy_name)
        now = time.time()
        if cache_key in self._pnl_cache:
            value, expiry = self._pnl_cache[cache_key]
            if now < expiry:
                return int(value)

        try:
            with sqlite3.connect(str(self.cfg.paper_trade_db)) as conn:
                params: list = [strategy_name]
                since_clause = ""
                if since_iso:
                    since_clause = "AND f.ts >= ?"
                    params.append(since_iso)
                query = f"""
                    SELECT COALESCE(SUM(
                        (CASE
                            WHEN (f.side='yes' AND s.yes_won=1) OR (f.side='no' AND s.yes_won=0)
                                THEN 100.0
                            ELSE 0.0
                         END - f.price_cents) * f.contracts - f.fee_cents
                    ), 0)
                    FROM fills f
                    JOIN settlements s ON f.market_ticker = s.market_ticker
                    WHERE f.strategy = ? {since_clause}
                """
                row = conn.execute(query, params).fetchone()
                pnl = float(row[0]) if row and row[0] is not None else 0.0
        except Exception as exc:
            log.warning("SettlementsStore: realized_pnl_cents failed: %s", exc)
            pnl = 0.0

        self._pnl_cache[cache_key] = (pnl, now + self.cfg.pnl_cache_ttl_seconds)
        return int(pnl)

    def invalidate_cache(self) -> None:
        self._pnl_cache.clear()
        self._last_resolve_ts = 0.0
