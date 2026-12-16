"""V12 mispricing strategy - runs the saved v12 LightGBM model in real time.

Plugs into the paper trade engine's event loop via the standard strategy
callable interface. Receives BTCBarClosed and KalshiOrderbookUpdate events.
At each Kalshi orderbook update bearing a new trade, computes the v12 feature
stack, runs model.predict_proba, and (if not in shadow mode) emits OrderIntent
objects when the thresholds below are met.

Thresholds (selected in the v12 backtest):
    fee_mode    = maker
    conf_thresh = 0.15  (only trade when |predicted_P_no - 0.5| > 0.15)
    buffer      = 0.05  (only trade when |gap| > 0.05)
    exit        = hold to settlement (no TP/SL, limit orders only)
The backtest behind these values showed +2.45c per fill. It did not hold at
real prices (docs/simulator_audit.md).

Features: the 8 ob_* features were NaN in training and are not computed here.
The others are computed in _compute_features. LightGBM handles NaN natively.

Shadow mode: the strategy returns [] for all events and logs the would-be
signals to data/v12_strategy_shadow.sqlite. --no-shadow turns it off.
"""

from __future__ import annotations

import logging
import math
import os
import pickle
import sqlite3
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Silence noisy benign warnings that flood the log without affecting behavior:
# - sklearn: "X does not have valid feature names" (we pass numpy array on purpose)
# - pandas/regime: "no explicit representation of timezones" (numpy datetime64 strips tz)
import warnings as _warnings
_warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
_warnings.filterwarnings("ignore", message=".*no explicit representation of timezones.*")

import numpy as np
import pandas as pd

from src.paper_trade.events import (
    BTCBarClosed,
    KalshiOrderbookUpdate,
    KalshiTrade,
    OrderIntent,
)
from src.paper_trade.positions import PositionBook

log = logging.getLogger("strategy.v12_model")


# --- Tunables (default = production cell from v12) -------------------------

@dataclass
class V12Config:
    model_path: Path = Path("data/v12_model.pkl")
    shadow_log_path: Path = Path("data/v12_strategy_shadow.sqlite")
    shadow_mode: bool = True               # log signals, emit no orders
    # Always-on prediction log (independent of shadow_mode): persists ONE row
    # per market (first real eval) for forward calibration / per-session skill
    # monitoring while the engine TRADES. Fully fail-safe - never breaks trading.
    predictions_log_path: Path = Path("data/v12_predictions.sqlite")
    predictions_log_enabled: bool = True
    bar_buffer_size: int = 1500            # ~24h of dollar bars at typical regime
    kalshi_candles_path: Path = Path("data/kalshi/candles")  # for settlement history
    settlement_max_parquets: int = 200                       # only read the most recent N (avoid iCloud lag)
    kalshi_trades_path: Path = Path("data/kalshi/trades")    # for whale + signed_vol + gap features
    kalshi_trades_reload_secs: float = 30.0                  # re-read parquets every N sec
    whale_lookback_n: int = 1000                             # trailing trades for whale threshold
    binance_klines_path: Path = Path("data/binance/BTCUSDT_klines_1s")  # for cross-venue features (despite name, these are 1-min klines)
    binance_reload_secs: float = 300.0                       # re-read every 5 min (klines are 1-min)
    # Warmup: minimum bars before strategy runs inference. Set 60 for accurate
    # rolling features (vol_30, z_60, btc_drift_4h). With disk-preload working
    # (preload_hours > 0), this is satisfied at startup so 60 is the prod value.
    warmup_bars: int = 60
    # Disk-preload: at strategy init, read last `preload_hours` of BTC ticks
    # from TickStore and rebuild dollar bars. This eliminates the cold-start
    # warmup wait - predictions begin from second 1 of each engine launch.
    # Set to 0 to disable preload (e.g. for tests or if no historical data).
    preload_hours: float = 30.0   # 24h+ to satisfy range_pct_24h, dist_from_24h_high/low, btc_drift_4h
    tick_store_path: Path = Path("data")    # base path for TickStore
    dollar_bar_threshold: float = 50_000.0  # must match training (StreamingDollarBarBuilder default)
    bankroll_usd: float = 100.0
    kelly_fraction: float = 0.10
    min_edge: float = 0.03
    max_fraction: float = 0.05
    # Production cell parameters (override only if the saved bundle is missing them)
    fee_mode_default: str = "maker"
    conf_thresh_default: float = 0.15
    buffer_default: float = 0.05
    # Restrict trading to UTC session windows. Default = all 3 sessions.
    # Sessions are bucketed by UTC hour: asia=0-6, eu=7-13, us=14-23.
    allowed_sessions: tuple[str, ...] = ("asia", "eu", "us")
    # Feature-warmup gate: suppress REAL emission until at least this many of
    # the model's features are non-NaN. 0 = disabled.
    # Env override: LIVE_MIN_FEATURES_REAL. Validate on paper before live use.
    # See _feature_gate_blocks() and _on_kalshi_update().
    min_features_real: int = 0


# --- Helpers ---------------------------------------------------------------

def _feature_gate_blocks(min_features_real: int, n_real: int) -> bool:
    """True if real order emission should be suppressed because too few of the
    v12 model's features are non-NaN.

    Cold, NaN-heavy feature vectors occur in the first minutes after each
    ~15-min market relaunch, before warmup-dependent features (whale,
    cross-venue, rolling) fill in - inputs the model was not trained on, since
    training used full-history values. ``min_features_real <= 0`` disables the
    gate.
    """
    return min_features_real > 0 and n_real < min_features_real


def _favorite_gate_blocks(favorite_gate: bool, market_p_no: float) -> bool:
    """True if emission should be suppressed because the favorite gate is on and
    the market does not favor YES.

    With the gate on, the strategy trades only markets where NO is priced under
    50c (``market_p_no < 0.50``). The rule came from paper results
    (scripts/oos_favorite_gate.py), which the audit later found too optimistic.
    ``favorite_gate`` False disables the gate.
    """
    return favorite_gate and market_p_no >= 0.50


def _no_band_blocks(side, market_p_no, floor_c, ceil_c) -> bool:
    """True if a NO bet should be suppressed because the NO price is OUTSIDE the
    [floor_c, ceil_c] cents band. Realistic backtest (2026-06-21): the NO edge
    lives only in ~15-40c - below ~15c loses (model overconfident at the tail),
    >=40c is break-even (favorites fairly priced). Only gates NO bets; YES is
    handled by the YES-cut. None bound = unbounded. NO price ~ market_p_no*100."""
    if side != "no":
        return False
    no_price_c = market_p_no * 100.0
    if floor_c is not None and no_price_c < floor_c:
        return True
    if ceil_c is not None and no_price_c >= ceil_c:
        return True
    return False


def _adaptive_position_cap_usd(pct, balance_provider, fallback_usd: float) -> float:
    """Per-market exposure cap in USD. When a pct (LIVE_MAX_POSITION_PCT) and a
    live-balance provider are both available and the balance is positive, return
    pct x live_balance so the cap scales with the bankroll every session;
    otherwise the static fallback_usd. Provider errors never propagate."""
    if pct and balance_provider is not None:
        try:
            b = balance_provider()
        except Exception:
            b = None
        if b is not None and b > 0:
            return float(pct) * float(b)
    return fallback_usd


def _hour_cyclical(ts_utc: datetime) -> tuple[float, float]:
    """Return (sin, cos) of hour-of-day as cyclical features (matches v12)."""
    h = ts_utc.hour + ts_utc.minute / 60.0 + ts_utc.second / 3600.0
    rad = (h / 24.0) * 2.0 * math.pi
    return math.sin(rad), math.cos(rad)


def _ensure_shadow_log(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS shadow_signals (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_utc          TEXT    NOT NULL,
            market_ticker   TEXT    NOT NULL,
            yes_ask         INTEGER,
            yes_bid         INTEGER,
            market_implied_P_no   REAL,
            predicted_P_no  REAL,
            gap             REAL,
            conf            REAL,
            would_signal    INTEGER,
            side            TEXT,
            n_features_real INTEGER,
            n_features_nan  INTEGER
        )"""
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_shadow_ts ON shadow_signals(ts_utc)"
    )
    conn.commit()
    return conn


# --- Strategy --------------------------------------------------------------

class V12Model:
    """v12 mispricing strategy - see module docstring for details."""

    name = "v12_model"

    def __init__(
        self,
        cfg: V12Config | None = None,
        *,
        # Allow overrides for tests
        bankroll_usd: float | None = None,
        shadow_mode: bool | None = None,
    ):
        self.cfg = cfg or V12Config()
        if bankroll_usd is not None:
            self.cfg.bankroll_usd = bankroll_usd
        if shadow_mode is not None:
            self.cfg.shadow_mode = shadow_mode

        # --- Load saved v12 bundle ---
        log.info("Loading v12 model bundle from %s", self.cfg.model_path)
        with open(self.cfg.model_path, "rb") as f:
            bundle = pickle.load(f)
        self.model = bundle["model"]
        self.feature_cols: list[str] = list(bundle["feature_cols"])
        prod = bundle.get("production_strategy", {})
        self.fee_mode: str = prod.get("fee_mode", self.cfg.fee_mode_default)
        self.conf_thresh: float = float(prod.get("conf_thresh", self.cfg.conf_thresh_default))
        self.buffer: float = float(prod.get("buffer", self.cfg.buffer_default))
        log.info(
            "Loaded v12 model: %d features. Production cell: fee=%s conf=%.2f buffer=%.2f",
            len(self.feature_cols), self.fee_mode, self.conf_thresh, self.buffer,
        )

        # --- Load calibrator (Platt scaling) if available ---
        self._calibrator = None
        cal_path = Path("data/v12_calibrator.pkl")
        if cal_path.exists():
            try:
                from src.models.calibrator import PlattCalibrator
                self._calibrator = PlattCalibrator.load(cal_path)
                log.info(
                    "Loaded Platt calibrator (A=%.4f, B=%.4f)",
                    self._calibrator.A, self._calibrator.B,
                )
            except Exception as exc:
                log.warning(
                    "Failed to load calibrator from %s: %s -- using raw predictions",
                    cal_path, exc,
                )
                self._calibrator = None
        else:
            log.info("No calibrator found at %s -- using raw predictions", cal_path)

        # --- Circuit breaker (kill switches Tier 2/3/4) ---
        try:
            from src.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
            self._circuit_breaker = CircuitBreaker(
                cfg=CircuitBreakerConfig(starting_bankroll_usd=self.cfg.bankroll_usd)
            )
            log.info(
                "Circuit breaker initialized (Tier 2/3/4 active, starting_bankroll=$%.2f)",
                self.cfg.bankroll_usd,
            )
        except Exception as exc:
            log.warning(
                "Failed to init circuit breaker: %s -- continuing without it",
                exc,
            )
            self._circuit_breaker = None

        # --- Bankroll manager (dynamic sizing based on realized PnL) ---
        try:
            from src.risk.bankroll_manager import (
                BankrollManager, BankrollManagerConfig,
            )
            bm_cfg = BankrollManagerConfig(
                starting_usd=self.cfg.bankroll_usd,
                strategy_name="v12_model",
            )
            self._bankroll_manager = BankrollManager(bm_cfg)
            log.info(
                "Bankroll manager initialized (starting=$%.2f, "
                "cycle_summary-based PnL tracking)",
                self.cfg.bankroll_usd,
            )
        except Exception as exc:
            log.warning(
                "Failed to init bankroll manager: %s -- using static bankroll",
                exc,
            )
            self._bankroll_manager = None

        # --- Shadow log ---
        if self.cfg.shadow_mode:
            self._shadow_conn = _ensure_shadow_log(self.cfg.shadow_log_path)
            log.info("Shadow mode ON - signals logged to %s, NO orders emitted.",
                     self.cfg.shadow_log_path)
        else:
            self._shadow_conn = None
            log.info("Shadow mode OFF - strategy will emit OrderIntents.")

        # --- Always-on prediction log (independent of shadow_mode) ---
        # Persists ONE prediction per market (first real eval) so we can monitor
        # calibration / per-session skill on LIVE data while still trading. Any
        # error here is swallowed - it must NEVER break the trading path.
        self._pred_conn = None
        self._pred_logged: set[str] = set()
        if self.cfg.predictions_log_enabled:
            try:
                self._pred_conn = _ensure_shadow_log(self.cfg.predictions_log_path)
                log.info("Prediction log ON (always-on) -> %s", self.cfg.predictions_log_path)
            except Exception as exc:
                log.warning("Prediction log init failed (continuing without it): %s", exc)
                self._pred_conn = None

        # --- Streaming state ---
        # Rolling buffer of (ts_utc, close, volume) tuples for recent dollar bars
        self._bars: deque[tuple[datetime, float, float]] = deque(
            maxlen=self.cfg.bar_buffer_size
        )
        # Per-market state: dict[ticker] -> { open_ts, close_ts, btc_at_open, last_yes_ask, ... }
        self._market_state: dict[str, dict[str, Any]] = {}
        # Track the last seen Kalshi orderbook update by ticker
        self._latest_ob_by_ticker: dict[str, KalshiOrderbookUpdate] = {}
        # Counters for periodic warmup-progress logging
        self._n_kalshi_seen = 0
        self._n_bars_seen = 0
        # CUSUM event tracker: most recent BTC CUSUM event timestamp (datetime)
        self._last_cusum_ts: datetime | None = None
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._cusum_h = 0.00030  # threshold matching v12 training
        # Per-market Kalshi trade caches for whale + signed_vol + kalshi-gap features
        # ticker -> { "df": pd.DataFrame, "loaded_at": datetime, "whale_threshold": float }
        self._kalshi_trade_cache: dict[str, dict[str, Any]] = {}
        # Live in-memory trade buffer per market - populated from KalshiTrade
        # events delivered by the engine in real time. Max 5000 trades per market
        # (covers ~hours of history; whale threshold uses trailing 1000 trades).
        # Each entry: dict with ts_ns, yes_price, count, signed_count.
        self._live_trades_by_market: dict[str, deque[dict[str, Any]]] = {}
        self._n_kalshi_trades_seen = 0
        # Intent-level dedup. v12 fires on every
        # KalshiOrderbookUpdate (~25/sec). If prediction is unchanged (because
        # no new bar closed), strategy generates the same intent repeatedly.
        # On 2026-06-12 this caused 398 fills in 18 min on two markets (352 and 46).
        # Map: market_ticker -> (reason_text, last_emit_ts_unix_seconds)
        self._last_intent_by_market: dict[str, tuple[str, float]] = {}
        # Cooldown: don't re-fire identical intent within this window.
        # Even if prediction is unchanged, allow re-fire after 30s in case
        # the market state has materially shifted.
        self._intent_dedup_cooldown_s = 30.0
        # Stats: count of suppressed intents (visible in periodic stats log).
        self._n_intent_suppressed_dedup = 0
        # Feature-warmup gate (2026-06-13). The v12 model was trained on
        # full-history feature values; after each ~15-min market relaunch the
        # warmup-dependent features (whale, cross-venue, rolling) are NaN until
        # buffers refill. When LIVE_MIN_FEATURES_REAL > 0, suppress REAL emission
        # until at least that many model features are non-NaN. 0 = disabled.
        self._min_features_real = int(
            os.environ.get("LIVE_MIN_FEATURES_REAL", self.cfg.min_features_real)
        )
        self._n_intent_suppressed_coldfeat = 0
        # YES cut (2026-06-14), optional: LIVE_DROP_YES=1 suppresses all YES
        # emissions. On paper the YES side lost money (-$758 on the window
        # 2026-05-21 to 2026-06-09). Off by default.
        self._drop_yes = os.environ.get("LIVE_DROP_YES", "0").strip().lower() not in ("0", "", "false", "no")
        self._n_intent_suppressed_yes = 0
        # Favorite gate (2026-06-20), optional: trade only when the market
        # favors YES (NO priced under 50c). In that case bet the model's side,
        # and LIVE_DROP_YES is ignored. Off by default. The numbers behind it
        # came from the paper engine, which the audit found too optimistic
        # (docs/simulator_audit.md). See scripts/oos_favorite_gate.py.
        self._favorite_gate = os.environ.get("LIVE_FAVORITE_GATE", "0").strip().lower() not in ("0", "", "false", "no")
        self._n_intent_suppressed_favgate = 0
        if self._favorite_gate:
            log.info(
                "[STRATEGY MODE] LIVE_FAVORITE_GATE=ON -> trading ONLY NO<50c markets "
                "(NO-longshot + YES-favorite); LIVE_DROP_YES overridden in-regime."
            )
        elif self._drop_yes:
            log.info("[STRATEGY MODE] NO-only (LIVE_DROP_YES=ON); favorite-gate OFF.")
        else:
            log.info("[STRATEGY MODE] both sides / all markets (favorite-gate OFF, YES enabled).")
        # NO-price band (2026-06-21): the realistic backtest found the NO edge
        # lives only in ~15-40c. LIVE_NO_PRICE_FLOOR_C / LIVE_NO_PRICE_CEIL_C
        # (cents) gate NO bets to that band; unset = unbounded.
        _nf = os.environ.get("LIVE_NO_PRICE_FLOOR_C", "").strip()
        _nc = os.environ.get("LIVE_NO_PRICE_CEIL_C", "").strip()
        try:
            self._no_floor_c = float(_nf) if _nf else None
        except ValueError:
            self._no_floor_c = None
        try:
            self._no_ceil_c = float(_nc) if _nc else None
        except ValueError:
            self._no_ceil_c = None
        self._n_intent_suppressed_noband = 0
        if self._no_floor_c is not None or self._no_ceil_c is not None:
            log.info("[NO-BAND] NO bets gated to price band [%s, %s]c",
                     self._no_floor_c, self._no_ceil_c)

        # Adaptive per-market position cap (2026-06-20): LIVE_MAX_POSITION_PCT
        # makes the per-market exposure cap a fraction of the LIVE balance (via
        # the engine's bankroll provider) instead of the static $10. Unset =
        # keep the $10 fallback. See _adaptive_position_cap_usd.
        _mpp = os.environ.get("LIVE_MAX_POSITION_PCT", "").strip()
        try:
            self._max_position_pct = float(_mpp) if _mpp else None
        except ValueError:
            self._max_position_pct = None
            log.warning("LIVE_MAX_POSITION_PCT=%r not a number; using static $10/market", _mpp)
        if self._max_position_pct:
            log.info("[SIZING] per-market cap adaptive: %.1f%% of live balance (fallback $10)",
                     self._max_position_pct * 100)
        self._bankroll_provider = None  # set by engine via set_bankroll_provider
        # Binance.US klines cache (DataFrame with ts, close, etc.)
        self._binance_klines: pd.DataFrame | None = None
        self._binance_loaded_at: datetime | None = None

        # Fill-model handle (set by engine via set_fill_model). Required for the
        # position cap to account for *resting* orders, not just filled ones.
        # Without it, the helper sees PositionBook.contracts=0 between fills and
        # authorizes another $10 of orders on every tick. See helpers.py for
        # the cap math.
        self._fill_model = None  # type: ignore[assignment]

        # --- Disk-preload bar buffer ---
        if self.cfg.preload_hours > 0:
            self._preload_bars_from_disk()

        # --- Settlement history (for settlement_bias_50, current_streak) ---
        self._load_settlement_history()

    # ------------------------------------------------------------------
    # Engine plumbing: receive the fill_model handle so the cap check can
    # see resting orders (not just filled ones).
    # ------------------------------------------------------------------
    def set_fill_model(self, fill_model) -> None:
        self._fill_model = fill_model

    def set_bankroll_provider(self, provider) -> None:
        """Engine wires a callable returning the CURRENT live balance (USD).
        Passed to the circuit breaker (adaptive loss/exposure tiers) AND kept
        here for the adaptive per-market position cap. Fail-safe: never raises."""
        self._bankroll_provider = provider
        cb = getattr(self, "_circuit_breaker", None)
        if cb is None:
            return
        try:
            cb.set_bankroll_provider(provider)
            log.info("CB bankroll provider wired -> adaptive thresholds ON "
                     "(loss/exposure limits track live balance).")
        except Exception as exc:
            log.warning("CB set_bankroll_provider failed (%s); thresholds stay static", exc)

    # ------------------------------------------------------------------
    # Strategy callable interface
    # ------------------------------------------------------------------
    def __call__(
        self,
        event: object,
        positions: PositionBook,
        latest_ob: KalshiOrderbookUpdate | None,
    ) -> list[OrderIntent]:
        if isinstance(event, BTCBarClosed):
            self._on_btc_bar(event)
            return []
        if isinstance(event, KalshiTrade):
            self._on_kalshi_trade(event)
            return []
        if isinstance(event, KalshiOrderbookUpdate):
            return self._on_kalshi_update(event, positions, latest_ob)
        return []

    # ------------------------------------------------------------------
    # BTC bar handler - maintain the rolling dollar-bar buffer
    # ------------------------------------------------------------------
    def _on_btc_bar(self, event: BTCBarClosed) -> None:
        if getattr(event, "bar_kind", None) != "dollar":
            return
        ts = getattr(event, "close_ts", None) or getattr(event, "ts", None)
        if ts is None:
            return
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        close = float(event.close)
        volume = float(getattr(event, "volume", 0.0) or 0.0)
        self._bars.append((ts, close, volume))
        self._n_bars_seen += 1
        # Log every 10th bar so we can see warmup progress
        if self._n_bars_seen % 10 == 0 or len(self._bars) == self.cfg.warmup_bars:
            log.info(
                "BTC bar: total_seen=%d  buffer=%d/%d  last_close=%.2f  %s",
                self._n_bars_seen, len(self._bars), self._bars.maxlen,
                close, "(warmup complete)" if len(self._bars) >= self.cfg.warmup_bars else "(warmup)",
            )

    # ------------------------------------------------------------------
    # Kalshi trade handler - buffer live prints for whale + signed_vol features
    # ------------------------------------------------------------------
    def _on_kalshi_trade(self, event: KalshiTrade) -> None:
        """Append a live trade to this market's rolling buffer."""
        ticker = event.market_ticker
        buf = self._live_trades_by_market.get(ticker)
        if buf is None:
            buf = deque(maxlen=5000)
            self._live_trades_by_market[ticker] = buf
        buf.append({
            "ts_ns": int(pd.Timestamp(event.ts).value),
            "yes_price": int(event.yes_price),
            "count": int(event.count),
            "signed_count": int(event.signed_count),
        })
        self._n_kalshi_trades_seen += 1
        # Periodic visibility log
        if self._n_kalshi_trades_seen == 1 or self._n_kalshi_trades_seen % 100 == 0:
            log.info(
                "Kalshi trade #%d  ticker=%s  yes_price=%d  count=%d  signed=%+d  buf=%d",
                self._n_kalshi_trades_seen, ticker, event.yes_price,
                event.count, event.signed_count, len(buf),
            )

    # ------------------------------------------------------------------
    # Kalshi orderbook handler - compute features, predict, emit
    # ------------------------------------------------------------------
    def _on_kalshi_update(
        self,
        event: KalshiOrderbookUpdate,
        positions: PositionBook,
        latest_ob: KalshiOrderbookUpdate | None,
    ) -> list[OrderIntent]:
        # Session filter: skip events outside the allowed UTC session windows.
        # The default is all sessions. An earlier paper run looked profitable
        # only for EU taker fills, so V12Config.allowed_sessions can restrict
        # trading to a subset, e.g. ("eu",).
        ts_event = self._event_ts(event)
        if ts_event is not None:
            hour_utc = ts_event.hour
            if 0 <= hour_utc < 7:
                session = "asia"
            elif 7 <= hour_utc < 14:
                session = "eu"
            else:
                session = "us"
            if session not in self.cfg.allowed_sessions:
                return []

        ticker = event.market_ticker
        self._latest_ob_by_ticker[ticker] = event
        self._n_kalshi_seen += 1
        # Periodic warmup-progress log so the operator sees activity
        if self._n_kalshi_seen == 1 or self._n_kalshi_seen % 50 == 0:
            log.info(
                "Kalshi update #%d  ticker=%s  bar_buffer=%d/%d  bars_seen=%d",
                self._n_kalshi_seen, ticker, len(self._bars), self.cfg.warmup_bars, self._n_bars_seen,
            )

        # Need enough bars to compute features
        if len(self._bars) < self.cfg.warmup_bars:
            # Heartbeat shadow row so we can see plumbing health during warmup
            if self._shadow_conn is not None and self._n_kalshi_seen % 50 == 0:
                yes_bid_w, yes_ask_w = self._derive_bid_ask(event)
                self._shadow_conn.execute(
                    """INSERT INTO shadow_signals
                       (ts_utc, market_ticker, yes_ask, yes_bid, market_implied_P_no,
                        predicted_P_no, gap, conf, would_signal, side,
                        n_features_real, n_features_nan)
                       VALUES (?, ?, ?, ?, NULL, NULL, NULL, NULL, 0, NULL, ?, ?)""",
                    (
                        datetime.now(timezone.utc).isoformat(),
                        ticker,
                        int(yes_ask_w) if yes_ask_w is not None else None,
                        int(yes_bid_w) if yes_bid_w is not None else None,
                        0,                              # n_features_real (warmup = 0)
                        len(self.feature_cols),         # n_features_nan = all
                    ),
                )
                self._shadow_conn.commit()
            return []

        # --- Pull market timing ---
        close_ts = self._market_close_ts(event)
        if close_ts is None:
            return []
        open_ts = close_ts - timedelta(minutes=15)
        now = self._event_ts(event)
        if now is None:
            return []

        # Cache per-market state on first sight
        st = self._market_state.setdefault(ticker, {
            "open_ts": open_ts,
            "close_ts": close_ts,
            "btc_at_open": None,
        })
        # If we have bars before open_ts, snap btc_at_open
        if st["btc_at_open"] is None:
            st["btc_at_open"] = self._btc_at(open_ts)

        # --- Build feature vector ---
        feats = self._compute_features(event, now, st)

        # Build vector in the right column order (NaN for missing)
        x = np.array(
            [feats.get(c, float("nan")) for c in self.feature_cols], dtype=float
        ).reshape(1, -1)
        # Count REAL vs NaN against the full 64-column model input (the source
        # of truth for what the model actually sees), not the internal feats dict.
        n_real = int(np.sum(~np.isnan(x[0])))
        n_nan = len(self.feature_cols) - n_real

        # --- Inference (with optional calibration) ---
        try:
            raw_p_no = float(self.model.predict_proba(x)[0, 1])
            if self._calibrator is not None:
                pred_p_no = float(self._calibrator.transform(np.array([raw_p_no]))[0])
            else:
                pred_p_no = raw_p_no
        except Exception as exc:
            log.warning("predict_proba/calibrate failed: %s", exc)
            return []

        # Derive yes_bid / yes_ask from the orderbook level lists.
        # KalshiOrderbookUpdate has:
        #   yes_levels: list[(price_cents, size)] - bids for YES side
        #   no_levels:  list[(price_cents, size)] - bids for NO side
        # Best YES ask = 100 - best NO bid (since selling YES @ X is equivalent
        # to buying NO @ 100 - X).
        yes_bid, yes_ask = self._derive_bid_ask(event)
        if yes_bid is None and yes_ask is None:
            return []
        # Mid price
        if yes_ask is not None and yes_bid is not None and yes_ask > 0 and yes_bid > 0:
            yes_mid = (int(yes_ask) + int(yes_bid)) / 2.0
        elif yes_ask is not None:
            yes_mid = float(yes_ask)
        else:
            yes_mid = float(yes_bid)
        market_p_no = (100.0 - yes_mid) / 100.0
        gap = pred_p_no - market_p_no
        conf = abs(pred_p_no - 0.5)

        # --- Decide ---
        would_signal = (abs(gap) > self.buffer) and (conf > self.conf_thresh)
        side: str | None = None
        if would_signal:
            side = "no" if gap > 0 else "yes"

        # --- Shadow log ---
        if self._shadow_conn is not None:
            self._shadow_conn.execute(
                """INSERT INTO shadow_signals
                   (ts_utc, market_ticker, yes_ask, yes_bid, market_implied_P_no,
                    predicted_P_no, gap, conf, would_signal, side,
                    n_features_real, n_features_nan)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    now.isoformat(),
                    ticker,
                    int(yes_ask) if yes_ask is not None else None,
                    int(yes_bid) if yes_bid is not None else None,
                    market_p_no,
                    pred_p_no,
                    gap,
                    conf,
                    int(would_signal),
                    side,
                    n_real,
                    n_nan,
                ),
            )
            # Commit periodically (cheap on small writes)
            self._shadow_conn.commit()

        # --- Always-on prediction log: ONE row per market (first real eval) ---
        # Runs whether or not shadow_mode is on, so LIVE trading still produces a
        # forward calibration dataset. Wrapped so it can NEVER break trading.
        if self._pred_conn is not None and ticker not in self._pred_logged:
            try:
                self._pred_conn.execute(
                    """INSERT INTO shadow_signals
                       (ts_utc, market_ticker, yes_ask, yes_bid, market_implied_P_no,
                        predicted_P_no, gap, conf, would_signal, side,
                        n_features_real, n_features_nan)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (now.isoformat(), ticker,
                     int(yes_ask) if yes_ask is not None else None,
                     int(yes_bid) if yes_bid is not None else None,
                     market_p_no, pred_p_no, gap, conf, int(would_signal), side,
                     n_real, n_nan),
                )
                self._pred_conn.commit()
                self._pred_logged.add(ticker)
            except Exception:
                pass  # logging must NEVER break trading

        # --- Emit (only if not shadow) ---
        if self.cfg.shadow_mode or not would_signal:
            return []

        # --- Feature-warmup gate (LIVE_MIN_FEATURES_REAL) ---
        # Suppress real emission on cold, NaN-heavy vectors so the model does
        # not trade on inputs it was not trained for (early-in-market warmup
        # before whale/cross-venue/rolling buffers fill). n_real counts non-NaN
        # model inputs (computed above). 0 threshold = disabled. Shadow logging
        # above still records the would-be signal for analysis.
        if _feature_gate_blocks(self._min_features_real, n_real):
            self._n_intent_suppressed_coldfeat += 1
            if self._n_intent_suppressed_coldfeat % 50 == 1:
                log.info(
                    "[FEATURE-GATE] suppressed %d cold-vector intents so far; "
                    "latest n_real=%d < min=%d on %s",
                    self._n_intent_suppressed_coldfeat, n_real,
                    self._min_features_real, ticker,
                )
            return []

        # --- Side / market gating ---
        # Favorite-gate (LIVE_FAVORITE_GATE, added 2026-06-20) takes precedence
        # over the older YES-cut. When on: trade only when the market favors YES
        # (market_p_no < 0.50, i.e. NO priced below 50c), and in that regime bet
        # the model's side, NO-longshot or YES-favorite. This drops the
        # NO-favorite and YES-longshot buckets, and it overrides LIVE_DROP_YES
        # in that regime. When off: NO-only if LIVE_DROP_YES is set.
        # `market_p_no` (mid-based) computed above; `side` = "no" if gap>0 else "yes".
        # NOTE: gate uses the mid (market_p_no); near the 50c boundary the actual
        # fill side-price can differ by the half-spread (refinement candidate).
        if _favorite_gate_blocks(self._favorite_gate, market_p_no):
            self._n_intent_suppressed_favgate += 1
            if self._n_intent_suppressed_favgate % 50 == 1:
                log.info(
                    "[FAV-GATE] suppressed %d emissions in NO>=50c markets "
                    "(favorite-gate on; latest mkt_p_no=%.3f side=%s on %s)",
                    self._n_intent_suppressed_favgate, market_p_no, side, ticker,
                )
            return []
        # Legacy YES-cut applies ONLY when the favorite-gate is off (the gate
        # already keeps the right YES bets and drops the rest in-regime).
        if (not self._favorite_gate) and self._drop_yes and side == "yes":
            self._n_intent_suppressed_yes += 1
            if self._n_intent_suppressed_yes % 50 == 1:
                log.info("[YES-CUT] suppressed %d YES intents (LIVE_DROP_YES on)",
                         self._n_intent_suppressed_yes)
            return []
        # NO-price band: keep NO bets in the only band with realistic edge
        # (~15-40c). LIVE_NO_PRICE_FLOOR_C / CEIL_C.
        if _no_band_blocks(side, market_p_no, self._no_floor_c, self._no_ceil_c):
            self._n_intent_suppressed_noband += 1
            if self._n_intent_suppressed_noband % 50 == 1:
                log.info("[NO-BAND] suppressed %d NO intents outside [%s,%s]c "
                         "(latest mkt_p_no=%.3f on %s)",
                         self._n_intent_suppressed_noband,
                         self._no_floor_c, self._no_ceil_c, market_p_no, ticker)
            return []

        from src.strategies.helpers import make_intent_from_probability
        # The helper expects P(YES), so pass 1 - pred_p_no. Until 2026-05-12
        # P(NO) was passed here and the paper engine bet the wrong side.
        p_yes_model = 1.0 - pred_p_no

        intent = make_intent_from_probability(
            market_ticker=ticker,
            p_model=p_yes_model,
            ob=event,
            bankroll_usd=(
                self._bankroll_manager.current()
                if getattr(self, "_bankroll_manager", None) is not None
                else self.cfg.bankroll_usd
            ),
            kelly_fraction=self.cfg.kelly_fraction,
            min_edge=self.cfg.min_edge,
            max_fraction=self.cfg.max_fraction,
            reason=f"v12 gap={gap:+.3f} pred_p_no={pred_p_no:.3f} p_yes_model={p_yes_model:.3f} mkt={market_p_no:.3f} conf={conf:.3f}",
            use_market_orders=False,    # v12 backtest assumed maker fees -> use limit orders
            positions=positions,        # enforce per-market position cap (filled)
            max_position_per_market_usd=_adaptive_position_cap_usd(
                self._max_position_pct, self._bankroll_provider, 10.0),  # 4% of live balance if LIVE_MAX_POSITION_PCT set, else $10
            fill_model=self._fill_model,        # also count resting orders toward the cap
            maker_offset_cents=0,                # post at the bid: rests in wide spreads, crosses as taker in tight ones
        )
        if intent is None:
            return []
        # Circuit breaker check before emitting intent (Tier 2/3/4 kill switches)
        if getattr(self, "_circuit_breaker", None) is not None:
            cb_result = self._circuit_breaker.check()
            if cb_result.is_halt:
                log.warning(
                    "CB Tier %d HALT (intent suppressed): %s",
                    cb_result.tier,
                    cb_result.reason,
                )
                return []

        # Intent-level dedup. Suppress identical re-fires
        # within cooldown window. Reason text encodes the full strategy view:
        # gap, pred_p_no, p_yes_model, mkt, conf. If unchanged, the strategy
        # would be placing a duplicate order based on the same prediction.
        # Without this dedup: 2026-06-12 hour 21 cluster had 398 fills in 18m
        # on two consecutive markets (352 and 46), over-trading the same edge.
        dedup_key = (intent.side, intent.action, intent.reason)
        now_ts = pd.Timestamp.now(tz="UTC").timestamp()
        last = self._last_intent_by_market.get(intent.market_ticker)
        if last is not None:
            last_key, last_ts = last
            if last_key == dedup_key and (now_ts - last_ts) < self._intent_dedup_cooldown_s:
                self._n_intent_suppressed_dedup += 1
                # Periodic visibility log so over-firing is visible but not spammy
                if self._n_intent_suppressed_dedup % 50 == 1:
                    log.info(
                        "[INTENT-DEDUP] suppressed %d identical intents so far; "
                        "latest: %s - last fired %.1fs ago",
                        self._n_intent_suppressed_dedup,
                        intent.market_ticker, now_ts - last_ts,
                    )
                return []
        self._last_intent_by_market[intent.market_ticker] = (dedup_key, now_ts)
        return [intent]

    # ------------------------------------------------------------------
    # Feature computation
    # ------------------------------------------------------------------
    def _compute_features(
        self,
        event: KalshiOrderbookUpdate,
        now: datetime,
        market_state: dict,
    ) -> dict[str, float]:
        feats: dict[str, float] = {}

        # --- Trivial time features ---
        sin_h, cos_h = _hour_cyclical(now)
        feats["hour_sin"] = sin_h
        feats["hour_cos"] = cos_h

        secs_remaining = max(1.0, (market_state["close_ts"] - now).total_seconds())
        feats["minutes_to_settlement"] = secs_remaining / 60.0
        feats["secs_remaining"] = secs_remaining

        # --- BTC bar features (require at least 60 bars in buffer; main loop guarded above) ---
        bars_arr = np.array([b[1] for b in self._bars], dtype=float)
        rets = np.diff(np.log(bars_arr))
        if len(rets) >= 11:
            feats["ret_1"] = float(rets[-1])
            feats["ret_3"] = float(rets[-3:].sum()) if len(rets) >= 3 else float("nan")
            feats["ret_5"] = float(rets[-5:].sum()) if len(rets) >= 5 else float("nan")
            feats["ret_10"] = float(rets[-10:].sum()) if len(rets) >= 10 else float("nan")
        if len(rets) >= 30:
            feats["vol_10"] = float(np.std(rets[-10:], ddof=1))
            feats["vol_30"] = float(np.std(rets[-30:], ddof=1))
        # z-scores: current price vs mean+std of last N CLOSE PRICES (not returns).
        # Matches canonical extract_features() in src/features/engineering.py.
        # Old version used returns and compared a window's mean to itself -> always 0.
        if len(bars_arr) >= 10:
            cur_close = float(bars_arr[-1])
            for window in (10, 30, 60):
                if len(bars_arr) < window:
                    continue
                slice_ = bars_arr[-window:]
                sd = float(np.std(slice_, ddof=1))
                if sd > 0:
                    feats[f"z_{window}"] = float((cur_close - np.mean(slice_)) / sd)
                else:
                    feats[f"z_{window}"] = 0.0

        # --- Regime features (training-time canonical formulas) ---
        # Replaces hand-rolled btc_drift_*, range_pct_24h, dist_from_24h_*,
        # vol_regime with the EXACT formulas from src/features/regime.py used
        # at training time. Hand-rolled versions had subtly different formulas
        # (linear vs log-return, bucketed vs ratio) which caused prediction bias.
        # Also adds is_us_session, is_asia_session, is_eu_session (3 new).
        if len(self._bars) >= 30:
            try:
                from src.features.regime import compute_regime_features
                bars_df = pd.DataFrame(
                    [(ts, c, v) for (ts, c, v) in self._bars],
                    columns=["close_ts", "close", "volume"],
                )
                regime_df = compute_regime_features(bars_df)
                # Pull features at the most recent bar
                last_regime = regime_df.iloc[-1]
                for col in [
                    "btc_drift_1h", "btc_drift_4h",
                    "is_us_session", "is_asia_session", "is_eu_session",
                    "range_pct_24h", "dist_from_24h_high", "dist_from_24h_low",
                    "vol_regime",
                ]:
                    val = last_regime.get(col)
                    if val is not None and not (isinstance(val, float) and math.isnan(val)):
                        feats[col] = float(val)
            except Exception as exc:
                log.warning("regime: compute failed (%s); features stay NaN", exc)

        # --- Structural: bs_d1, pct_move_since_open ---
        btc_now = float(bars_arr[-1])
        btc_open = market_state.get("btc_at_open")
        if btc_open is not None and btc_open > 0:
            log_dist = math.log(btc_now / btc_open)
            feats["pct_move_since_open"] = (btc_now / btc_open) - 1.0
            sigma_per_bar = feats.get("vol_30")
            if sigma_per_bar is not None and not math.isnan(sigma_per_bar) and sigma_per_bar > 0:
                # Same scaling as v12: bar approx 60s; sigma_total = sigma * sqrt(secs_remaining/60)
                sigma_total = sigma_per_bar * math.sqrt(secs_remaining / 60.0)
                if sigma_total > 0:
                    bs_d1 = log_dist / sigma_total
                    feats["bs_d1"] = bs_d1
                    feats["bs_d1_abs"] = abs(bs_d1)

        # --- Volume ratio (last bar volume / median of last 10) ---
        if len(self._bars) >= 11:
            vols = np.array([v for (_t, _c, v) in list(self._bars)[-11:]], dtype=float)
            med = float(np.median(vols[:-1]))
            if med > 0:
                feats["volume_ratio_10"] = float(vols[-1] / med)

        # --- Multi-window BTC log-returns ---
        # btc_ret_30s/60s/120s/300s - log-return over a real-time window, NOT
        # bar count. Walk back through the bar buffer until cumulative time gap
        # >= window seconds, then compute log(close_now / close_then).
        if len(self._bars) >= 2:
            cur_close = float(self._bars[-1][1])
            cur_ts = self._bars[-1][0]
            for window_secs in (30, 60, 120, 300):
                target_ts = cur_ts - timedelta(seconds=window_secs)
                anchor_close = None
                for ts, c, _v in reversed(self._bars):
                    if ts <= target_ts:
                        anchor_close = float(c)
                        break
                if anchor_close is not None and anchor_close > 0 and cur_close > 0:
                    feats[f"btc_ret_{window_secs}s"] = math.log(cur_close / anchor_close)

        # --- Fractional differentiation feature ---
        # btc_fd_d04 - fractional diff at d=0.4 over BTC bar close history.
        # Reuses existing FFD weights+threshold approach from training.
        if len(self._bars) >= 100:
            try:
                from src.features.fractional_diff import fractional_diff_weights_threshold
                weights = fractional_diff_weights_threshold(d=0.4, threshold=1e-5)
                width = len(weights)
                if len(self._bars) >= width:
                    closes = np.array([c for (_t, c, _v) in self._bars][-width:], dtype=float)
                    if np.all(np.isfinite(closes)):
                        feats["btc_fd_d04"] = float(np.dot(weights, closes[::-1]))
            except Exception:
                pass

        # --- CUSUM event proximity ---
        # secs_since_btc_cusum - seconds since the most recent CUSUM event in
        # BTC bar log-returns. Maintained as instance state across calls.
        secs_since = self._update_cusum(now)
        if secs_since is not None:
            feats["secs_since_btc_cusum"] = secs_since

        # vol_regime is now computed canonically by compute_regime_features
        # above (training-time formula: 30-bar vol / 24h avg vol, continuous).
        # The old hand-rolled bucketing version was wrong.

        # --- Cross-venue features (Binance.US) ---
        cb_price_now = None
        if len(self._bars) >= 1:
            cb_price_now = float(self._bars[-1][1])
        cv_feats = self._compute_cross_venue_features(
            now=now,
            cb_price_now=cb_price_now,
            cb_ret_60s=feats.get("btc_ret_60s"),
            cb_ret_120s=feats.get("btc_ret_120s"),
            cb_ret_300s=feats.get("btc_ret_300s"),
        )
        feats.update(cv_feats)

        # --- Kalshi-trade-derived features: whale, signed_vol, kalshi_gap ---
        # Reads the active market's trade parquet; cached for kalshi_trades_reload_secs.
        kalshi_feats = self._compute_kalshi_features(
            ticker=event.market_ticker,
            now=now,
            btc_ret_30s=feats.get("btc_ret_30s"),
            btc_ret_60s=feats.get("btc_ret_60s"),
        )
        feats.update(kalshi_feats)

        # --- Settlement bias / streak features ---
        # Look up past 50 KXBTC15M settlements that closed BEFORE `now`.
        # Strict less-than to avoid leakage from contemporaneous markets.
        if len(self._settlement_ts_ns) > 0:
            sig_ns = pd.Timestamp(now).value
            pos = int(np.searchsorted(self._settlement_ts_ns, sig_ns, side="left"))
            if pos >= 50:
                recent = self._settlement_won[pos - 50:pos]
                feats["settlement_bias_50"] = float(np.mean(recent))
                # Current streak: signed length of trailing same-direction run
                last_val = bool(recent[-1])
                streak = 1
                for v in recent[-2::-1]:
                    if bool(v) == last_val:
                        streak += 1
                    else:
                        break
                feats["current_streak_signed"] = float(streak if last_val else -streak)

        return feats

    # ------------------------------------------------------------------
    # Disk-preload: rebuild bar buffer from TickStore at startup
    # ------------------------------------------------------------------
    def _preload_bars_from_disk(self) -> None:
        """Read last `preload_hours` of BTC ticks from TickStore, build dollar
        bars, append to self._bars. Eliminates the cold-start warmup wait.

        Failure-tolerant: if TickStore is missing or empty, log a warning and
        continue with an empty bar buffer (engine will still warm up live).
        """
        try:
            from src.data.tick_store import TickStore
        except Exception as exc:
            log.warning("preload: TickStore import failed (%s); skipping", exc)
            return

        try:
            end_ts = pd.Timestamp.now(tz="UTC")
            start_ts = end_ts - pd.Timedelta(hours=self.cfg.preload_hours)
            store = TickStore(
                self.cfg.tick_store_path, exchange="coinbase", product="BTC-USD"
            )
            ticks = store.read_range(start_ts, end_ts)
        except Exception as exc:
            log.warning("preload: read_range failed (%s); skipping", exc)
            return

        if ticks is None or ticks.empty:
            log.warning(
                "preload: no ticks found in last %.1fh of TickStore; warmup will be live",
                self.cfg.preload_hours,
            )
            return

        # Sort by ts to be safe
        ticks = ticks.sort_values("ts").reset_index(drop=True)

        # Build dollar bars from the tick stream
        threshold = self.cfg.dollar_bar_threshold
        cum_dollar = 0.0
        bar_volume = 0.0
        bar_close = float("nan")
        bar_close_ts = None
        n_built = 0

        # Use numpy iteration for speed on large preload windows
        prices = ticks["price"].to_numpy(dtype=float)
        sizes = ticks["size"].to_numpy(dtype=float)
        ts_arr = ticks["ts"].to_numpy()

        for i in range(len(ticks)):
            price = prices[i]
            size = sizes[i]
            cum_dollar += price * size
            bar_volume += size
            bar_close = price
            bar_close_ts = ts_arr[i]
            if cum_dollar >= threshold:
                # Convert ts_arr[i] (numpy datetime64 or pd.Timestamp) to py datetime
                ts_py = pd.Timestamp(bar_close_ts).to_pydatetime()
                if ts_py.tzinfo is None:
                    ts_py = ts_py.replace(tzinfo=timezone.utc)
                self._bars.append((ts_py, float(bar_close), float(bar_volume)))
                self._n_bars_seen += 1
                n_built += 1
                cum_dollar = 0.0
                bar_volume = 0.0

        log.info(
            "preload: read %d ticks from last %.1fh, built %d dollar bars (threshold=$%.0f). "
            "buffer=%d/%d  warmup_bars=%d %s",
            len(ticks), self.cfg.preload_hours, n_built, threshold,
            len(self._bars), self._bars.maxlen, self.cfg.warmup_bars,
            "(warmup complete)" if len(self._bars) >= self.cfg.warmup_bars else "(insufficient)",
        )

    # ------------------------------------------------------------------
    # Streaming CUSUM detector for secs_since_btc_cusum
    # ------------------------------------------------------------------
    def _update_cusum(self, now: datetime) -> float | None:
        """Symmetric two-sided CUSUM filter on BTC bar log-returns.

        Maintains running positive + negative cumulators. When either crosses
        the threshold h, mark a CUSUM event at the current bar timestamp and
        reset both cumulators.  Returns seconds since the most recent event.
        """
        if len(self._bars) < 2:
            return None
        # Last bar's log-return
        try:
            c1 = float(self._bars[-1][1])
            c0 = float(self._bars[-2][1])
            if c0 <= 0 or c1 <= 0:
                return None
            r = math.log(c1 / c0)
        except Exception:
            return None
        # Update cumulators
        self._cusum_pos = max(0.0, self._cusum_pos + r)
        self._cusum_neg = min(0.0, self._cusum_neg + r)
        if self._cusum_pos > self._cusum_h or self._cusum_neg < -self._cusum_h:
            # Event!
            self._last_cusum_ts = self._bars[-1][0]
            self._cusum_pos = 0.0
            self._cusum_neg = 0.0
        if self._last_cusum_ts is None:
            return None
        return float((now - self._last_cusum_ts).total_seconds())

    # ------------------------------------------------------------------
    # Settlement history - required for settlement_bias_50 + current_streak
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_close_ts_from_ticker(ticker: str) -> pd.Timestamp | None:
        """Reverse of construct_ticker - extract UTC close_ts from a KXBTC15M
        ticker (e.g. KXBTC15M-26MAY091745-45). Duplicated from train script
        to avoid heavy import chain.
        """
        try:
            ET = ZoneInfo("America/New_York")
            body = ticker.split("-")[1]   # e.g. 26MAY091745
            yy = "20" + body[:2]
            mmm = body[2:5]
            dd = body[5:7]
            hh = body[7:9]
            mm = body[9:11]
            from datetime import datetime as _dt
            et_dt = _dt.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
            et_aware = et_dt.replace(tzinfo=ET)
            ts = pd.Timestamp(et_aware).tz_convert("UTC")
            if hasattr(ts, "as_unit"):
                ts = ts.as_unit("ns")
            return ts
        except Exception:
            return None

    def _load_settlement_history(self) -> None:
        """Load past KXBTC15M settlement outcomes from candles parquets.

        Builds two parallel arrays sorted by close_ts:
            self._settlement_ts_ns : int64[N] - close_ts in ns since UTC epoch
            self._settlement_won   : bool[N] - True if YES side won (yes_close >= 50)

        Used at runtime by feature computation: searchsorted into ts_ns array
        gives the position of the current signal_ts; the trailing 50 settlements
        before that position give settlement_bias_50 + current_streak.
        """
        self._settlement_ts_ns = np.array([], dtype=np.int64)
        self._settlement_won = np.array([], dtype=bool)

        candles_base = self.cfg.kalshi_candles_path
        if not Path(candles_base).is_dir():
            log.warning("settlement: candles dir not found at %s; skipping", candles_base)
            return

        pairs: list[tuple[int, bool]] = []
        try:
            all_files = list(Path(candles_base).glob("*/*.parquet"))
        except Exception as exc:
            log.warning("settlement: glob failed (%s); skipping", exc)
            return

        # Limit to the most-recent N parquets (sort by path which encodes date).
        # Reading 2000+ iCloud-evicted parquets sequentially can take 30+ min.
        # We only need 50 prior markets for the rolling-50 window, so 200 is
        # plenty of margin.
        all_files.sort()
        files = all_files[-self.cfg.settlement_max_parquets:]
        log.info(
            "settlement: scanning %d most-recent parquets (of %d total)",
            len(files), len(all_files),
        )

        for path in files:
            try:
                ticker = path.stem
                close_ts = self._parse_close_ts_from_ticker(ticker)
                if close_ts is None:
                    continue
                # Read only what we need
                df = pd.read_parquet(path)
                if df.empty:
                    continue
                last = df.iloc[-1]
                last_yes = last.get("yes_close")
                if pd.isna(last_yes):
                    last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
                if pd.isna(last_yes):
                    continue
                yes_won = bool(last_yes >= 50)
                pairs.append((int(pd.Timestamp(close_ts).value), yes_won))
            except Exception:
                continue

        pairs.sort(key=lambda x: x[0])
        self._settlement_ts_ns = np.array([p[0] for p in pairs], dtype=np.int64)
        self._settlement_won = np.array([p[1] for p in pairs], dtype=bool)
        log.info(
            "settlement: loaded %d past KXBTC15M settlements (oldest=%s, newest=%s)",
            len(pairs),
            pd.Timestamp(self._settlement_ts_ns[0], tz="UTC") if len(pairs) > 0 else "-",
            pd.Timestamp(self._settlement_ts_ns[-1], tz="UTC") if len(pairs) > 0 else "-",
        )

    # ------------------------------------------------------------------
    # Per-market Kalshi trade cache (whale, signed_vol, kalshi_gap features)
    # ------------------------------------------------------------------
    def _get_market_trades(self, ticker: str, now: datetime) -> pd.DataFrame | None:
        """Return a DataFrame of trades for `ticker`.

        Prefers the LIVE buffer (populated by KalshiTrade WS events). Falls
        back to disk parquet if no live buffer exists or it's too thin to
        compute a whale threshold (< 30 trades).

        Returns columns: ts (Timestamp UTC), yes_price (int), count (int),
        signed_count (int).  Sorted ascending by ts.
        """
        # Live buffer takes priority - that's the whole point of the engine
        # changes for KalshiTrade events.
        live = self._live_trades_by_market.get(ticker)
        if live is not None and len(live) >= 30:
            df = pd.DataFrame(list(live))
            df["ts"] = pd.to_datetime(df["ts_ns"], utc=True)
            # Compute whale threshold from the trailing N trades
            whale_threshold = float("nan")
            if len(df) >= 30:
                tail = df["count"].tail(self.cfg.whale_lookback_n).to_numpy(dtype=float)
                if len(tail) > 0:
                    whale_threshold = float(np.percentile(tail, 95))
            self._kalshi_trade_cache[ticker] = {
                "df": df,
                "loaded_at": now,
                "whale_threshold": whale_threshold,
                "source": "live",
            }
            return df

        # Disk fallback (works for past markets that have a settled parquet)
        cache = self._kalshi_trade_cache.get(ticker)
        if cache is not None and cache.get("source") != "live":
            age = (now - cache["loaded_at"]).total_seconds()
            if age < self.cfg.kalshi_trades_reload_secs:
                return cache["df"]
        try:
            from glob import glob
            paths = glob(str(self.cfg.kalshi_trades_path / "*/" / f"{ticker}.parquet"))
            if not paths:
                return None
            frames = []
            for p in paths:
                try:
                    df = pd.read_parquet(p)
                    frames.append(df)
                except Exception:
                    continue
            if not frames:
                return None
            df = pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)
            whale_threshold = float("nan")
            if "count" in df.columns and len(df) >= 30:
                tail = df["count"].tail(self.cfg.whale_lookback_n).to_numpy(dtype=float)
                if len(tail) > 0:
                    whale_threshold = float(np.percentile(tail, 95))
            self._kalshi_trade_cache[ticker] = {
                "df": df,
                "loaded_at": now,
                "whale_threshold": whale_threshold,
                "source": "disk",
            }
            return df
        except Exception as exc:
            log.warning("kalshi_trades: load failed for %s (%s)", ticker, exc)
            return None

    def _compute_kalshi_features(
        self, ticker: str, now: datetime, btc_ret_30s: float | None,
        btc_ret_60s: float | None,
    ) -> dict[str, float]:
        """Compute whale_*, signed_vol_*, btc_kalshi_gap_* from the per-market
        trade parquet. Returns dict of feature_name -> value (NaN where
        insufficient data).
        """
        out: dict[str, float] = {}
        df = self._get_market_trades(ticker, now)
        if df is None or df.empty:
            return out
        cache = self._kalshi_trade_cache.get(ticker, {})
        whale_thresh = cache.get("whale_threshold", float("nan"))

        sig_ns = pd.Timestamp(now).value
        ts_ns = pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True)).asi8

        # Time-windowed slices via searchsorted
        win60_start = sig_ns - 60_000_000_000
        win300_start = sig_ns - 300_000_000_000
        baseline_start = sig_ns - 1_800_000_000_000   # 30 min baseline for z-scores
        win30_start = sig_ns - 30_000_000_000

        idx_now = int(np.searchsorted(ts_ns, sig_ns, side="right"))
        idx_60 = int(np.searchsorted(ts_ns, win60_start, side="left"))
        idx_300 = int(np.searchsorted(ts_ns, win300_start, side="left"))
        idx_baseline = int(np.searchsorted(ts_ns, baseline_start, side="left"))
        idx_30 = int(np.searchsorted(ts_ns, win30_start, side="left"))

        last60 = df.iloc[idx_60:idx_now]
        last300 = df.iloc[idx_300:idx_now]
        baseline = df.iloc[idx_baseline:idx_now]
        last30 = df.iloc[idx_30:idx_now]

        # ---- signed_vol features ----
        if "signed_count" in df.columns:
            sc60 = last60["signed_count"].to_numpy(dtype=float) if not last60.empty else np.array([])
            sc_baseline = baseline["signed_count"].to_numpy(dtype=float) if not baseline.empty else np.array([])
            out["signed_vol_60s_raw"] = float(sc60.sum()) if len(sc60) > 0 else float("nan")
            if len(sc_baseline) >= 60 and len(sc60) >= 5:
                mu = float(np.mean(sc_baseline))
                sd = float(np.std(sc_baseline, ddof=1))
                if sd > 0:
                    n = len(sc60)
                    out["signed_vol_z_60s"] = (sc60.sum() - mu * n) / (sd * float(np.sqrt(n)))

        # ---- whale features ----
        if "count" in df.columns and not math.isnan(whale_thresh) and whale_thresh > 0:
            counts60 = last60["count"].to_numpy(dtype=float) if not last60.empty else np.array([])
            counts300 = last300["count"].to_numpy(dtype=float) if not last300.empty else np.array([])
            sc60_full = last60["signed_count"].to_numpy(dtype=float) if "signed_count" in last60.columns and not last60.empty else None
            sc300_full = last300["signed_count"].to_numpy(dtype=float) if "signed_count" in last300.columns and not last300.empty else None

            mask60 = counts60 >= whale_thresh
            mask300 = counts300 >= whale_thresh

            out["whale_count_60s"] = float(int(mask60.sum()))
            out["whale_count_300s"] = float(int(mask300.sum()))

            if sc60_full is not None:
                out["whale_signed_flow_60s"] = float(sc60_full[mask60].sum()) if mask60.any() else 0.0
            if sc300_full is not None:
                out["whale_signed_flow_300s"] = float(sc300_full[mask300].sum()) if mask300.any() else 0.0

            if sc60_full is not None and mask60.any():
                whale_yes_count = int((sc60_full[mask60] > 0).sum())
                whale_no_count = int((sc60_full[mask60] < 0).sum())
                out["whale_yes_minus_no_60s"] = float(whale_yes_count - whale_no_count)
            else:
                out["whale_yes_minus_no_60s"] = 0.0

            out["largest_recent_60s"] = float(counts60.max()) if len(counts60) > 0 else 0.0

            # whale_intensity: z-score of recent trade sizes vs trailing baseline
            if len(baseline) >= 30:
                base_counts = baseline["count"].to_numpy(dtype=float)
                base_mu = float(np.mean(base_counts))
                base_sd = float(np.std(base_counts, ddof=1))
                if base_sd > 0 and len(counts60) > 0:
                    cur_mean = float(np.mean(counts60))
                    out["whale_intensity"] = (cur_mean - base_mu) / base_sd

            # time_since_last_whale (across the full dataframe, not just 60s)
            try:
                if "count" in df.columns:
                    full_mask = df["count"].to_numpy(dtype=float) >= whale_thresh
                    if full_mask.any():
                        last_idx = int(np.where(full_mask)[0][-1])
                        last_whale_ts_ns = int(ts_ns[last_idx])
                        out["time_since_last_whale"] = float((sig_ns - last_whale_ts_ns) / 1e9)
            except Exception:
                pass

        # ---- btc_kalshi_gap_30s, _60s ----
        # gap = (BTC's move expressed as cents-equivalent) - (Kalshi yes_price change)
        # BTC's move in cents-equivalent: btc_ret * 100
        # Kalshi change: yes_price_now - yes_price_at_signal_minus_window
        if "yes_price" in df.columns and idx_now > 0:
            yp_now = float(df["yes_price"].iloc[idx_now - 1])
            for window_secs, btc_ret in (("30s", btc_ret_30s), ("60s", btc_ret_60s)):
                if btc_ret is None or math.isnan(btc_ret):
                    continue
                window_ns = int(float(window_secs.rstrip("s")) * 1e9)
                idx_anchor = int(np.searchsorted(ts_ns, sig_ns - window_ns, side="left"))
                if idx_anchor < idx_now and idx_anchor > 0:
                    yp_then = float(df["yes_price"].iloc[idx_anchor])
                    kalshi_chg = yp_now - yp_then  # in cents
                    out[f"btc_kalshi_gap_{window_secs}"] = btc_ret * 100.0 - kalshi_chg

        return out

    # ------------------------------------------------------------------
    # Binance.US klines cache (cross-venue features)
    # ------------------------------------------------------------------
    def _get_binance_klines(self, now: datetime) -> pd.DataFrame | None:
        if (
            self._binance_klines is not None
            and self._binance_loaded_at is not None
            and (now - self._binance_loaded_at).total_seconds() < self.cfg.binance_reload_secs
        ):
            return self._binance_klines
        try:
            base = Path(self.cfg.binance_klines_path)
            if not base.is_dir():
                return None
            # Files are in date subdirs: <base>/<YYYY-MM-DD>/<NNNNN>.parquet
            files = sorted(base.glob("*/*.parquet"))
            if not files:
                # Fallback: flat layout
                files = sorted(base.glob("*.parquet"))
            if not files:
                return None
            # Read last 2-3 files (each holds many klines); cheap.
            frames = []
            for p in files[-3:]:
                try:
                    df = pd.read_parquet(p)
                    frames.append(df)
                except Exception:
                    continue
            if not frames:
                return None
            df = pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)
            self._binance_klines = df
            self._binance_loaded_at = now
            return df
        except Exception as exc:
            log.warning("binance_klines: load failed (%s)", exc)
            return None

    def _compute_cross_venue_features(
        self,
        now: datetime,
        cb_price_now: float | None,
        cb_ret_60s: float | None,
        cb_ret_120s: float | None,
        cb_ret_300s: float | None,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        df = self._get_binance_klines(now)
        if df is None or df.empty or "ts" not in df.columns or "close" not in df.columns:
            return out
        ts_ns = pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True)).asi8
        sig_ns = pd.Timestamp(now).value
        idx_now = int(np.searchsorted(ts_ns, sig_ns, side="right"))
        if idx_now == 0:
            return out
        bnc_close_now = float(df["close"].iloc[idx_now - 1])

        # Age of latest Binance kline relative to now
        latest_ts_ns = int(ts_ns[idx_now - 1])
        out["cv_minutes_since_bnc"] = float((sig_ns - latest_ts_ns) / 1e9 / 60.0)

        for window_secs, cb_ret in (
            (60, cb_ret_60s), (120, cb_ret_120s), (300, cb_ret_300s)
        ):
            target_ns = sig_ns - int(window_secs * 1e9)
            # Use the most recent kline at or BEFORE target_ns (klines are 1-min
            # granularity, so target_ns rarely falls exactly on a kline). The
            # previous side="left" version returned the kline AFTER target_ns,
            # which doesn't exist when target_ns is within the most recent
            # kline-stale window - caused 60s/120s features to silently NaN.
            idx_anchor = int(np.searchsorted(ts_ns, target_ns, side="right")) - 1
            if idx_anchor < 0 or idx_anchor >= idx_now:
                continue
            anchor_close = float(df["close"].iloc[idx_anchor])
            if anchor_close <= 0:
                continue
            bnc_ret = math.log(bnc_close_now / anchor_close)
            out[f"binance_us_ret_{window_secs}s"] = bnc_ret
            if cb_ret is not None and not math.isnan(cb_ret):
                out[f"cv_divergence_{window_secs}s"] = cb_ret - bnc_ret

        # cv_price_ratio = coinbase / binance (using current price snapshots)
        if cb_price_now is not None and not math.isnan(cb_price_now) and bnc_close_now > 0:
            out["cv_price_ratio"] = float(cb_price_now / bnc_close_now)

        return out

    # ------------------------------------------------------------------
    # Helper: derive (yes_bid, yes_ask) from KalshiOrderbookUpdate levels
    # ------------------------------------------------------------------
    def _derive_bid_ask(
        self, ob: KalshiOrderbookUpdate
    ) -> tuple[int | None, int | None]:
        """Return (yes_bid_cents, yes_ask_cents) from the level lists.

        yes_bid = max price across yes_levels where size > 0
        yes_ask = 100 - max price across no_levels where size > 0
        Either may be None if that side of the book is empty.
        """
        yes_bid: int | None = None
        try:
            yes_bid = max((int(p) for p, sz in ob.yes_levels if int(sz) > 0), default=None)
        except Exception:
            yes_bid = None
        no_bid: int | None = None
        try:
            no_bid = max((int(p) for p, sz in ob.no_levels if int(sz) > 0), default=None)
        except Exception:
            no_bid = None
        yes_ask = (100 - no_bid) if no_bid is not None else None
        return yes_bid, yes_ask

    # ------------------------------------------------------------------
    # Helper: BTC drift over a time window
    # ------------------------------------------------------------------
    def _drift_over_window(self, now: datetime, hours: float) -> float:
        cutoff = now - timedelta(hours=hours)
        for ts, c, _v in self._bars:
            if ts >= cutoff:
                start_close = float(c)
                end_close = float(self._bars[-1][1])
                if start_close > 0:
                    return (end_close / start_close) - 1.0
                return float("nan")
        return float("nan")

    # ------------------------------------------------------------------
    # Helper: BTC price at a past timestamp (interpolated from bar buffer)
    # ------------------------------------------------------------------
    def _btc_at(self, ts: datetime) -> float | None:
        if not self._bars:
            return None
        # Find the bar at or just before ts
        prior = None
        for bar_ts, close, _v in self._bars:
            if bar_ts <= ts:
                prior = close
            else:
                break
        return float(prior) if prior is not None else None

    # ------------------------------------------------------------------
    # Helpers: pull timestamps off events
    # ------------------------------------------------------------------
    def _market_close_ts(self, event: KalshiOrderbookUpdate) -> datetime | None:
        for attr in ("close_ts", "expiration_ts", "settle_ts", "market_close_ts"):
            v = getattr(event, attr, None)
            if v is not None:
                if isinstance(v, pd.Timestamp):
                    v = v.to_pydatetime()
                if v.tzinfo is None:
                    v = v.replace(tzinfo=timezone.utc)
                return v
        # Fall back: parse from ticker
        ticker = getattr(event, "market_ticker", None)
        if ticker:
            try:
                from scripts.train_mispricing_v12 import parse_close_ts_from_ticker
                ts = parse_close_ts_from_ticker(ticker)
                if ts is not None:
                    return ts.to_pydatetime()
            except Exception:
                pass
        return None

    def _event_ts(self, event: KalshiOrderbookUpdate) -> datetime | None:
        for attr in ("ts", "ts_utc", "received_ts"):
            v = getattr(event, attr, None)
            if v is not None:
                if isinstance(v, pd.Timestamp):
                    v = v.to_pydatetime()
                if v.tzinfo is None:
                    v = v.replace(tzinfo=timezone.utc)
                return v
        # Fallback: now
        return datetime.now(timezone.utc)

    def close(self) -> None:
        """Flush + close shadow log on shutdown."""
        if self._shadow_conn is not None:
            try:
                self._shadow_conn.commit()
                self._shadow_conn.close()
            except Exception:
                pass
            self._shadow_conn = None
