"""SQLite trade log: durable record of every paper fill.

Schema:
    fills(
        id INTEGER PRIMARY KEY,
        ts TEXT,                  -- ISO8601 UTC
        market_ticker TEXT,
        side TEXT,                -- 'yes' | 'no'
        action TEXT,              -- 'buy' | 'sell'
        contracts INTEGER,
        price_cents INTEGER,
        fee_cents INTEGER,
        is_maker INTEGER,         -- 0 | 1
        reason TEXT,
        strategy TEXT
    )

We keep this as raw sqlite (no ORM) because it's append-only and tiny.
Reading back into pandas later is a one-liner: pd.read_sql_query.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.paper_trade.events import Fill


SCHEMA = """
CREATE TABLE IF NOT EXISTS fills (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,
    market_ticker TEXT    NOT NULL,
    side          TEXT    NOT NULL,
    action        TEXT    NOT NULL,
    contracts     INTEGER NOT NULL,
    price_cents   INTEGER NOT NULL,
    fee_cents     REAL    NOT NULL,    -- float for sub-cent fee precision
    is_maker      INTEGER NOT NULL,
    reason        TEXT,
    strategy      TEXT
);

CREATE INDEX IF NOT EXISTS idx_fills_ts ON fills(ts);
CREATE INDEX IF NOT EXISTS idx_fills_market ON fills(market_ticker);
CREATE INDEX IF NOT EXISTS idx_fills_strategy ON fills(strategy);
"""


class TradeLog:
    def __init__(self, db_path: Path):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def record(self, fill: Fill, strategy: str) -> None:
        self._conn.execute(
            """INSERT INTO fills (ts, market_ticker, side, action, contracts,
                                  price_cents, fee_cents, is_maker, reason, strategy)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                fill.ts.isoformat(),
                fill.market_ticker,
                fill.side,
                fill.action,
                fill.contracts,
                fill.price_cents,
                fill.fee_cents,
                int(fill.is_maker),
                fill.intent_reason,
                strategy,
            ),
        )
        self._conn.commit()

    def read_fills_for_market(
        self,
        market_ticker: str,
        *,
        strategy: str | None = None,
    ) -> list[Fill]:
        """Read all persisted fills for a market, oldest first.

        Used at engine startup to rebuild in-memory PositionBook state after
        a restart. Without this, a restarted engine starts with positions=0
        even though Kalshi has the contracts -> RECONCILE-DIVERGE -> HALT loop.

        Filters:
        - market_ticker (always): only fills for this market
        - strategy (optional): if given, only fills tagged with this strategy

        Returns Fill objects with the same shape as the live fill_model
        emits, so PositionBook.apply_fill works on them unchanged.
        """
        import pandas as pd

        if strategy is None:
            sql = """
                SELECT ts, market_ticker, side, action, contracts,
                       price_cents, fee_cents, is_maker, reason
                FROM fills
                WHERE market_ticker = ?
                ORDER BY ts ASC, id ASC
            """
            params: tuple = (market_ticker,)
        else:
            sql = """
                SELECT ts, market_ticker, side, action, contracts,
                       price_cents, fee_cents, is_maker, reason
                FROM fills
                WHERE market_ticker = ? AND strategy = ?
                ORDER BY ts ASC, id ASC
            """
            params = (market_ticker, strategy)

        cur = self._conn.execute(sql, params)
        out: list[Fill] = []
        for row in cur.fetchall():
            out.append(Fill(
                ts=pd.Timestamp(row[0]),
                market_ticker=row[1],
                side=row[2],
                action=row[3],
                contracts=int(row[4]),
                price_cents=int(row[5]),
                fee_cents=float(row[6]),
                is_maker=bool(row[7]),
                intent_reason=row[8] or "",
            ))
        return out

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def cursor(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        try:
            yield cur
        finally:
            cur.close()
