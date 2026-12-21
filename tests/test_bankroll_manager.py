"""Tests for src.risk.bankroll_manager."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from src.risk.bankroll_manager import (
    BankrollManager,
    BankrollManagerConfig,
)


# ===== Fixtures =====

@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """Create a fresh paper_trade.sqlite with no cycle_summary table."""
    db_path = tmp_path / "test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS fills (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def tmp_db_with_cycles(tmp_path: Path) -> Path:
    """Create a paper_trade.sqlite WITH cycle_summary table."""
    db_path = tmp_path / "test_with_cycles.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS cycle_summary (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            ts                  TEXT    NOT NULL,
            market_ticker       TEXT    NOT NULL,
            realized_pnl_cents  REAL    NOT NULL,
            strategy            TEXT
        );
    """)
    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def base_cfg(tmp_db: Path) -> BankrollManagerConfig:
    return BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db,
        cache_ttl_seconds=0.0,  # disable cache for tests
        hard_halt_pct=0.70,
        strategy_name="v12_model",
    )


def _insert_cycle_pnl(
    db_path: Path,
    pnl_cents: float,
    strategy: str = "v12_model",
) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """INSERT INTO cycle_summary (ts, market_ticker, realized_pnl_cents, strategy)
           VALUES (?, 'TEST', ?, ?)""",
        ("2026-05-22T12:00:00Z", pnl_cents, strategy),
    )
    conn.commit()
    conn.close()


# ===== current() - fallback paths =====

def test_no_cycle_summary_table_returns_starting(base_cfg):
    bm = BankrollManager(base_cfg)
    assert bm.current() == 100.0


def test_missing_db_returns_starting(tmp_path):
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_path / "nonexistent.sqlite",
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    assert bm.current() == 100.0


def test_empty_cycle_summary_returns_starting(tmp_db_with_cycles):
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    assert bm.current() == 100.0


# ===== current() - with realized PnL =====

def test_positive_pnl_increases_bankroll(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, 1500.0)  # +$15
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    assert bm.current() == pytest.approx(115.0)


def test_negative_pnl_decreases_bankroll(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, -2500.0)  # -$25
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    assert bm.current() == pytest.approx(75.0)


def test_multiple_cycles_sum(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, 1000.0)   # +$10
    _insert_cycle_pnl(tmp_db_with_cycles, -300.0)   # -$3
    _insert_cycle_pnl(tmp_db_with_cycles, 500.0)    # +$5
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    # 100 + (1000 - 300 + 500)/100 = 100 + 12 = 112
    assert bm.current() == pytest.approx(112.0)


def test_other_strategy_pnl_not_counted(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, 5000.0, strategy="other_strategy")
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    assert bm.current() == 100.0


# ===== effective_kelly_multiplier =====

def test_kelly_multiplier_at_starting(base_cfg):
    bm = BankrollManager(base_cfg)
    assert bm.effective_kelly_multiplier() == 1.0


def test_kelly_multiplier_after_losses(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, -3000.0)  # -$30, bankroll = $70
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    # 70/100 = 0.70
    assert bm.effective_kelly_multiplier() == pytest.approx(0.70)


def test_kelly_multiplier_capped_at_one_after_gains(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, 5000.0)  # +$50, bankroll = $150
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    # 150/100 = 1.5, capped to 1.0
    assert bm.effective_kelly_multiplier() == 1.0


# ===== is_below_hard_halt =====

def test_hard_halt_above_threshold(base_cfg):
    bm = BankrollManager(base_cfg)
    # At starting bankroll, well above 70%
    assert bm.is_below_hard_halt() is False


def test_hard_halt_below_threshold(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, -3500.0)  # -$35, bankroll = $65 (< $70)
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
        hard_halt_pct=0.70,
    )
    bm = BankrollManager(cfg)
    assert bm.is_below_hard_halt() is True


def test_hard_halt_at_threshold_not_triggered(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, -3000.0)  # -$30, bankroll = $70 (exactly threshold)
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=0.0,
        hard_halt_pct=0.70,
    )
    bm = BankrollManager(cfg)
    # current ($70) is NOT < starting x 0.70 ($70), so should be False
    assert bm.is_below_hard_halt() is False


# ===== Caching =====

def test_cache_returns_same_value(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, 1000.0)  # +$10
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=10.0,  # cache active
    )
    bm = BankrollManager(cfg)
    first = bm.current()
    # Add more PnL - cache should NOT pick it up within TTL
    _insert_cycle_pnl(tmp_db_with_cycles, 5000.0)
    second = bm.current()
    assert first == second == pytest.approx(110.0)


def test_cache_invalidation_forces_requery(tmp_db_with_cycles):
    _insert_cycle_pnl(tmp_db_with_cycles, 1000.0)
    cfg = BankrollManagerConfig(
        starting_usd=100.0,
        paper_trade_db=tmp_db_with_cycles,
        cache_ttl_seconds=10.0,
    )
    bm = BankrollManager(cfg)
    first = bm.current()
    _insert_cycle_pnl(tmp_db_with_cycles, 5000.0)
    bm.invalidate_cache()
    second = bm.current()
    assert first == pytest.approx(110.0)
    assert second == pytest.approx(160.0)


# ===== Defensive =====

def test_starting_zero_doesnt_divide_by_zero(tmp_db):
    cfg = BankrollManagerConfig(
        starting_usd=0.0,
        paper_trade_db=tmp_db,
        cache_ttl_seconds=0.0,
    )
    bm = BankrollManager(cfg)
    # Shouldn't raise even with starting=0
    multiplier = bm.effective_kelly_multiplier()
    assert multiplier == 1.0
