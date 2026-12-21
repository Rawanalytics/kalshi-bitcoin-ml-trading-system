"""Paper-trading engine: orchestrates Kalshi WS + Coinbase WS + strategy + fills.

The engine trades one active KXBTC15M market at a time. When that market
closes the engine stops, and the outer loop in scripts/run_paper_trade.py
starts a new engine for the next market.

Concurrency: two asyncio tasks run in parallel:
    1. kalshi_loop - reads orderbook deltas, maintains a current snapshot,
                      pushes KalshiOrderbookUpdate events to the strategy.
    2. coinbase_loop - reads BTC trades, feeds the bar aggregator, pushes
                       BTCBarClosed events to the strategy.

Both push into a single asyncio.Queue, which the engine drains. This serializes
event handling so the strategy never sees concurrent callbacks.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.bar_aggregator import (
    StreamingDollarBarBuilder,
    StreamingDollarImbalanceBarBuilder,
)
from src.data.coinbase_ws import CoinbaseWS
from src.data.tick_store import TickStore
from src.execution import Executor, LiveExecutor, PaperExecutor
from src.kalshi_client import KalshiREST, load_config
from src.kalshi_client.websocket import KalshiWebSocket
from src.paper_trade.events import (
    BTCBarClosed,
    BTCTick,
    Fill,
    KalshiOrderbookUpdate,
    KalshiTrade,
    OrderIntent,
)
from src.paper_trade.fill_model import KalshiFillModel
from src.paper_trade.positions import PositionBook
from src.paper_trade.trade_log import TradeLog

log = logging.getLogger(__name__)


# A strategy is just a callable: (event, position_book, latest_orderbook) -> list[OrderIntent].
StrategyFn = Callable[
    [object, PositionBook, KalshiOrderbookUpdate | None],
    list[OrderIntent],
]


@dataclass
class EngineConfig:
    market_ticker: str
    dollar_bar_threshold: float = 50_000.0
    tick_store_path: Path = Path("data")
    trade_log_path: Path = Path("data/paper_trade.sqlite")
    strategy_name: str = "noop"


@dataclass
class EngineStats:
    btc_ticks: int = 0
    bars_closed: int = 0
    kalshi_updates: int = 0
    intents_received: int = 0
    fills: int = 0
    unfilled_contracts: int = 0


class PaperTradeEngine:
    def __init__(self, cfg: EngineConfig, strategy: StrategyFn):
        self.cfg = cfg
        self.strategy = strategy
        self.positions = PositionBook()
        self.fill_model = KalshiFillModel()
        # Hand the strategy a reference to the fill_model so its per-market
        # position cap can count resting (unfilled) orders. Without this, the
        # cap only saw filled contracts and authorized $10 of new orders on
        # every tick - caused -$2,983 across 10 markets in an earlier paper run.
        # Outer loop in run_paper_trade.py builds a NEW engine each cycle but
        # REUSES the strategy, so we must rebind on every engine init.
        #
        # The strategy counts resting orders through the paper fill model
        # only. Open Kalshi orders are not counted this way.
        if hasattr(strategy, "set_fill_model"):
            strategy.set_fill_model(self.fill_model)
        # Wire the live-balance provider so the strategy's circuit breaker
        # recomputes its pct-based loss/exposure tiers off the CURRENT balance
        # each check (adaptive thresholds), not a frozen bankroll number. Reads
        # the same cached live balance the per-order cap uses; returns None until
        # the first probe (CB falls back to its static base meanwhile).
        if hasattr(strategy, "set_bankroll_provider"):
            strategy.set_bankroll_provider(self._cached_bankroll_usd)

        # --- Executor selection ---------------------------------------------
        # All OrderIntent dispatch flows through self.executor.execute(). For
        # paper this is a thin wrapper around fill_model; for live it's a
        # Kalshi-REST-backed implementation gated by THREE independent checks
        # (env var + sentinel file + bankroll cap). Any gate failure -> fall
        # back to PaperExecutor with a loud warning rather than crash, so
        # accidental mis-deploys don't take down the engine entirely.
        self._live_rest_client: object | None = None
        # Static dollar cap (older). Used if LIVE_BANKROLL_CAP_PCT is
        # NOT set. None disables the cap check entirely (paper mode).
        self._live_bankroll_cap_cents: int | None = None
        # Percentage-of-current-balance cap (preferred). None disables.
        # When set, overrides the static dollar cap. cap = balance x pct,
        # recomputed on every _execute call so it scales with PnL.
        self._live_bankroll_cap_pct: float | None = None
        # Track last balance probe to avoid hammering Kalshi REST on every intent
        # in a burst. Cached for cap-check purposes only.
        self._live_balance_cache_cents: int | None = None
        self._live_balance_cache_ts: pd.Timestamp | None = None
        self._live_balance_cache_ttl_s: float = 30.0
        # Idle-safe balance refresh timer: probe the live balance at least every
        # ~60s even with no order activity, so the CB's adaptive thresholds + the
        # adaptive per-market cap stay current when a held market settles between
        # trades. See the periodic block in the event loop.
        self._last_bal_refresh_ts: pd.Timestamp | None = None
        execution_mode = os.environ.get("EXECUTION_MODE", "paper").lower()
        if execution_mode == "paper":
            self.executor: Executor = PaperExecutor(self.fill_model)
            log.info("Executor: PaperExecutor (EXECUTION_MODE=paper)")
        elif execution_mode == "live":
            self.executor = self._make_live_executor_or_fallback(cfg.market_ticker)
        else:
            raise ValueError(
                f"Unknown EXECUTION_MODE={execution_mode!r}. "
                f"Valid values: 'paper', 'live'."
            )
        self.trade_log = TradeLog(cfg.trade_log_path)
        # Rebuild PositionBook from persisted fills.
        # Without this, engine restart (e.g., WS-health HALT triggers Docker
        # restart) starts in-memory book at 0 while sqlite has the contracts;
        # reconciliation then logs RECONCILE-DIVERGE (kalshi=N internal=0) ->
        # 3 cycles -> HALT loop. Must come AFTER trade_log creation but BEFORE
        # any background tasks (reconciliation, watchdogs) spin up.
        self._reload_positions_from_trade_log()
        self.tick_store = TickStore(
            cfg.tick_store_path, exchange="coinbase", product="BTC-USD"
        )
        self.dbar = StreamingDollarBarBuilder(threshold=cfg.dollar_bar_threshold)
        self.dib = StreamingDollarImbalanceBarBuilder()
        self.latest_ob: KalshiOrderbookUpdate | None = None
        self.stats = EngineStats()
        # Per-engine maker/taker counters. Reset each engine init (per market).
        # Used to emit a periodic maker-rate log line so the operator can see
        # execution quality in real time without running SQL.
        self._fills_total = 0
        self._fills_maker = 0
        self._fills_log_every_n = 10   # log rolling rate every N fills
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=10_000)
        self._stop = asyncio.Event()
        # WS-health tracking for connection-loss HALT. Updated in
        # _kalshi_loop on every message received. The watchdog task in run()
        # uses this to detect "no Kalshi data for > N sec" and HALT if we
        # have an open position we can't monitor.
        self._last_kalshi_ws_recv_ts: pd.Timestamp | None = None
        # Tunable: how long WS must be quiet before HALT-touch fires
        # IF position != 0. Default 60s - production reality is Kalshi WS
        # occasionally has 30-50s gaps that aren't actual disconnects. 30s
        # was too aggressive (4 false-positive HALTs in 4 hours on 2026-06-12).
        # Env var WS_LOSS_HALT_THRESHOLD_S overrides; must be > 5s.
        _ws_default_s = 60.0
        try:
            env_val = float(os.environ.get("WS_LOSS_HALT_THRESHOLD_S", _ws_default_s))
            self._ws_loss_halt_threshold_s = max(5.0, env_val)
        except (TypeError, ValueError):
            self._ws_loss_halt_threshold_s = _ws_default_s
            log.warning(
                "[WS-HEALTH] Invalid WS_LOSS_HALT_THRESHOLD_S env var; using %.0fs default",
                _ws_default_s,
            )

        # UTC-hour trading filter, optional. If LIVE_TRADING_HOURS is set,
        # intents are sent only in those UTC hours. Default unset = no filter
        # (all hours allowed by --sessions).
        self._live_trading_hours: set[int] | None = self._parse_trading_hours_env()

    async def run(self) -> None:
        """Run until stop() is called or a feed errors out unrecoverably."""
        kalshi_cfg = load_config()
        log.info(
            "PaperTradeEngine starting | market=%s | strategy=%s | env=%s",
            self.cfg.market_ticker, self.cfg.strategy_name, kalshi_cfg.env,
        )

        kalshi_ws = KalshiWebSocket(kalshi_cfg)
        coinbase_ws = CoinbaseWS(products=["BTC-USD"])

        kalshi_task = asyncio.create_task(self._kalshi_loop(kalshi_ws))
        coinbase_task = asyncio.create_task(self._coinbase_loop(coinbase_ws))
        consumer_task = asyncio.create_task(self._consume_loop())
        # NEW: market-close watchdog. When the active market closes, signal
        # _stop so the shell loop relaunches the engine on a fresh market.
        # Without this, engine hangs idle for hours on a settled market.
        watchdog_task = asyncio.create_task(self._market_close_watchdog())
        bg_tasks = [kalshi_task, coinbase_task, consumer_task, watchdog_task]

        # Live-mode-only background tasks - reconciliation + WS health.
        # Both rely on KalshiREST (held by LiveExecutor) and on a writeable
        # HALT sentinel path. The CB Tier 4 reads `data/HALT` (relative to
        # cwd = /app in container), so we touch THAT path so the strategy's
        # next callback sees HALT and suppresses intents.
        if isinstance(self.executor, LiveExecutor):
            halt_path = Path("data/HALT")
            # Explicit done-callback exposure of silent
            # task death. asyncio.create_task -> gather(return_exceptions=True)
            # swallows exceptions until gather returns, which never happens
            # while engine is alive. A reconciliation task that dies silently
            # = engine running with stale position state = real money risk.
            # The callback below surfaces any exception or cancellation IMMEDIATELY.
            def _bg_task_done_logger(name: str):
                def cb(task: asyncio.Task) -> None:
                    try:
                        exc = task.exception()
                    except asyncio.CancelledError:
                        log.warning("[BG-TASK] %s was CANCELLED", name)
                        return
                    except asyncio.InvalidStateError:
                        return  # task still running
                    if exc is not None:
                        log.error(
                            "[BG-TASK] %s DIED with %s: %s - engine continues "
                            "but this task will not restart automatically",
                            name, type(exc).__name__, exc,
                            exc_info=exc,
                        )
                    else:
                        log.warning(
                            "[BG-TASK] %s exited normally - should not happen "
                            "during steady-state operation",
                            name,
                        )
                return cb

            reconcile_task = asyncio.create_task(
                self.executor.run_reconciliation_loop(
                    self.positions, self._stop, halt_path,
                ),
                name="reconciliation",
            )
            reconcile_task.add_done_callback(_bg_task_done_logger("reconciliation"))
            ws_health_task = asyncio.create_task(
                self._ws_health_watchdog(halt_path),
                name="ws_health_watchdog",
            )
            ws_health_task.add_done_callback(_bg_task_done_logger("ws_health_watchdog"))
            bg_tasks.extend([reconcile_task, ws_health_task])
            log.info(
                "Live background tasks started: reconciliation (60s) + "
                "ws-health-watchdog (%.0fs threshold) + done-callback exposure",
                self._ws_loss_halt_threshold_s,
            )

        try:
            await self._stop.wait()
        finally:
            log.info("Engine stopping; cancelling tasks and flushing state...")
            for t in bg_tasks:
                t.cancel()
            # Best-effort wait for tasks to exit; don't block forever.
            await asyncio.gather(*bg_tasks, return_exceptions=True)
            await coinbase_ws.close()
            await kalshi_ws.close()
            # Close the live REST client if one was constructed.
            # Best-effort - don't block shutdown on a slow/hung close.
            if self._live_rest_client is not None:
                try:
                    await self._live_rest_client.aclose()
                except Exception as e:
                    log.warning("LiveExecutor REST client aclose failed: %s", e)
            self.tick_store.flush()
            self.trade_log.close()
            log.info("Stats: %s", self.stats)
            log.info("Realized PnL: %d cents | Total fees: %d cents",
                     self.positions.total_realized_pnl_cents(),
                     self.positions.total_fees_cents())

    def stop(self) -> None:
        self._stop.set()

    # --- Startup-time position reload -----------------------------

    def _reload_positions_from_trade_log(self) -> None:
        """Rebuild PositionBook from persisted fills for the current market.

        Background (2026-06-12):
        - PositionBook in memory was instantiated empty above.
        - After ANY engine restart (HALT-triggered, market rollover, container
          recreate), in-memory positions reset to 0 while sqlite still has the
          actual fills for the active market.
        - Reconciliation then reads PositionBook (0) vs Kalshi REST (N) and
          logs RECONCILE-DIVERGE. After 3 consecutive cycles, the reconcilier
          touches HALT, halting the engine.

        Fix: query persisted fills for the current market and apply each one
        to PositionBook BEFORE the reconciliation loop starts. Idempotent -
        called once at engine init, before any tasks spin up.

        Filter by market_ticker AND strategy_name. Settled markets aren't
        re-traded under different tickers, so filtering by market is sufficient
        to exclude settled history (each settled market had a unique ticker).

        Sqlite open by TradeLog __init__ above; reuses that connection via
        the TradeLog API. No additional DB handle needed.
        """
        try:
            fills = self.trade_log.read_fills_for_market(
                market_ticker=self.cfg.market_ticker,
                strategy=self.cfg.strategy_name,
            )
        except Exception as e:
            log.error(
                "[POSITIONS] reload-from-sqlite FAILED: %s - engine continues "
                "with empty PositionBook (RECONCILE-DIVERGE expected)", e,
            )
            return

        if not fills:
            log.info(
                "[POSITIONS] no prior fills for market=%s strategy=%s - "
                "PositionBook starts empty",
                self.cfg.market_ticker, self.cfg.strategy_name,
            )
            return

        for f in fills:
            self.positions.apply_fill(f)

        # Report final state so divergence after restart is obvious in logs
        net = self.positions.net_yes_contracts(self.cfg.market_ticker)
        exposure = self.positions.total_exposure_cents(self.cfg.market_ticker)
        log.warning(
            "[POSITIONS] RELOADED from sqlite: %d fills replayed for market=%s "
            "strategy=%s -> net_yes_contracts=%d total_exposure=$%.2f",
            len(fills), self.cfg.market_ticker, self.cfg.strategy_name,
            net, exposure / 100.0,
        )

    # --- watchdog -----------------------------------------------------------

    @staticmethod
    def _parse_close_ts_from_ticker(ticker: str):
        """Return UTC close_ts for a KXBTC15M ticker, or None if unparseable."""
        try:
            from zoneinfo import ZoneInfo
            from datetime import datetime as _dt
            ET = ZoneInfo("America/New_York")
            body = ticker.split("-")[1]   # 26MAY101715
            yy = "20" + body[:2]
            mmm = body[2:5]
            dd = body[5:7]
            hh = body[7:9]
            mm = body[9:11]
            et_dt = _dt.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
            et_aware = et_dt.replace(tzinfo=ET)
            return et_aware.astimezone(ZoneInfo("UTC"))
        except Exception:
            return None

    async def _ws_health_watchdog(self, halt_path: Path) -> None:
        """HALT if Kalshi WS hasn't delivered a message in
        ws_loss_halt_threshold_s seconds AND we have an open position.

        Auto-resume: once HALT fires, keep monitoring. When WS recovers
        and stays healthy for AUTO_RESUME_STABILITY_S, auto-remove HALT.
        Anti-flap: at most MAX_AUTO_RESUMES_PER_24H auto-resumes per 24h;
        beyond that, manual `rm data/HALT` is required.

        Why HALT instead of auto-flatten: auto-flatten has a race condition
        if WS recovers mid-flatten - we could end up double-positioned.
        For binary 15-min markets where worst-case unmonitored settlement
        is ~$5, HALT + manual flatten is the safer trade-off. Operator
        sees HALT in Kalshi UI logs and decides whether to flatten.

        Polls every 5s. Exits when _stop is set.
        """
        # Tunables for auto-resume. MAX_AUTO_RESUMES_PER_24H is the anti-flap
        # cap: after this many WS-health auto-resumes in 24h, a further WS halt
        # stays until manual clear. Env override: WS_MAX_AUTO_RESUMES_24H.
        # NOTE: the reconcile-divergence HALT is a SEPARATE, uncapped system, so
        # raising this does NOT weaken position-desync protection.
        AUTO_RESUME_STABILITY_S = 60.0
        try:
            MAX_AUTO_RESUMES_PER_24H = int(os.environ.get("WS_MAX_AUTO_RESUMES_24H", "3"))
        except ValueError:
            MAX_AUTO_RESUMES_PER_24H = 3

        # State persistence across watchdog re-creation
        # (engine re-creates watchdog on market rollover ~ every 15 min,
        # which previously reset all state and broke auto-resume).
        state_path = halt_path.parent / "ws_health_state.json"

        def _read_halt_metadata() -> dict[str, str]:
            """Read key=value from HALT file. Empty dict if file missing/invalid."""
            if not halt_path.exists():
                return {}
            try:
                content = halt_path.read_text().strip()
                if not content:
                    return {}  # legacy empty HALT - treat as hard (unknown source)
                return dict(
                    line.split("=", 1) for line in content.splitlines() if "=" in line
                )
            except Exception:
                return {}

        def _write_halt_metadata(source: str, hard: bool) -> None:
            """Atomically write metadata to HALT file."""
            now_iso = pd.Timestamp.now(tz="UTC").isoformat()
            content = f"source={source}\nhard={hard}\ntimestamp={now_iso}\n"
            tmp = halt_path.with_suffix(halt_path.suffix + ".tmp")
            try:
                tmp.write_text(content)
                tmp.replace(halt_path)
            except Exception as e:
                log.error("[WS-HEALTH] write metadata failed: %s; fallback touch", e)
                halt_path.touch()

        def _persist_history(history: list[pd.Timestamp]) -> None:
            """Save auto_resume_history to sidecar JSON."""
            import json
            try:
                state_path.write_text(json.dumps({
                    "auto_resume_history": [t.isoformat() for t in history],
                    "last_updated": pd.Timestamp.now(tz="UTC").isoformat(),
                }))
            except Exception as e:
                log.error("[WS-HEALTH] persist state failed: %s", e)

        def _load_history() -> list[pd.Timestamp]:
            """Load auto_resume_history from sidecar JSON."""
            import json
            if not state_path.exists():
                return []
            try:
                data = json.loads(state_path.read_text())
                return [pd.Timestamp(t) for t in data.get("auto_resume_history", [])]
            except Exception as e:
                log.warning("[WS-HEALTH] load state failed: %s", e)
                return []

        # Auto-resume state machine - initialize from persistent state on disk
        # (survives watchdog re-creation on market rollovers).
        halt_by_us = False              # True if this watchdog created current HALT
        healthy_since: pd.Timestamp | None = None  # When WS first recovered
        auto_resume_history: list[pd.Timestamp] = _load_history()  # Anti-flap accounting

        # Recovery-mode resumption: if HALT already exists at boot AND metadata
        # shows it's a soft WS-health halt, resume monitoring it (don't start
        # in normal mode and forget who touched the file).
        boot_meta = _read_halt_metadata()
        if (boot_meta.get("source") == "WS_HEALTH"
                and boot_meta.get("hard", "True") == "False"):
            halt_by_us = True
            log.info(
                "[WS-HEALTH] RESUMED soft-halt monitoring (HALT touched at %s by prior watchdog instance)",
                boot_meta.get("timestamp", "unknown"),
            )

        log.info(
            "[WS-HEALTH] watchdog started; threshold=%.0fs "
            "auto_resume_stability=%.0fs max_resumes_per_24h=%d "
            "(history: %d prior resumes, currently_in_recovery=%s)",
            self._ws_loss_halt_threshold_s,
            AUTO_RESUME_STABILITY_S, MAX_AUTO_RESUMES_PER_24H,
            len(auto_resume_history), halt_by_us,
        )

        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=5.0)
                break
            except asyncio.TimeoutError:
                pass

            if self._last_kalshi_ws_recv_ts is None:
                # No message ever received yet - engine still starting up.
                continue

            now = pd.Timestamp.now(tz="UTC")
            elapsed = (now - self._last_kalshi_ws_recv_ts).total_seconds()
            ws_quiet = elapsed >= self._ws_loss_halt_threshold_s
            net = self.positions.net_yes_contracts(self.cfg.market_ticker)

            if not halt_by_us:
                # --- Normal monitoring mode ---
                if not ws_quiet:
                    continue
                if net == 0:
                    # WS down but flat - log periodically, don't HALT.
                    int_elapsed = int(elapsed)
                    if int_elapsed % 30 < 5:
                        log.warning(
                            "[WS-HEALTH] WS quiet for %.0fs but position is flat",
                            elapsed,
                        )
                    continue

                # Fire HALT (do NOT stop engine - keep watchdog alive to auto-resume).
                # Write metadata so a re-created watchdog can resume monitoring.
                #
                # Don't overwrite an existing HALT that came from somewhere
                # else (manual touch, other tier). Without this check my manual
                # hard halt was downgraded to a soft WS-health halt that
                # auto-resumes (2026-06-12).
                existing_meta = _read_halt_metadata()
                if halt_path.exists() and not existing_meta:
                    # Existing HALT is empty (manual touch). Don't overwrite -
                    # it was set as a hard halt by someone/something else.
                    log.warning(
                        "[WS-HEALTH] would touch HALT but existing empty-content "
                        "HALT present (likely manual hard-halt). Not overwriting. "
                        "halt_by_us stays False - no auto-resume."
                    )
                    # Still log the trigger condition for visibility
                    log.error(
                        "[WS-HEALTH-HALT-SUPPRESSED] WS quiet %.0fs > %.0fs AND "
                        "net=%d on %s - would have touched HALT but external "
                        "HALT already present",
                        elapsed, self._ws_loss_halt_threshold_s, net,
                        self.cfg.market_ticker,
                    )
                    healthy_since = None
                    continue
                if existing_meta and existing_meta.get("hard", "True") == "True":
                    # Existing HALT is a hard-halt from another tier. Same logic.
                    log.warning(
                        "[WS-HEALTH] would touch HALT but existing hard-halt "
                        "present (source=%s). Not overwriting.",
                        existing_meta.get("source", "unknown"),
                    )
                    healthy_since = None
                    continue
                log.error(
                    "[WS-HEALTH-HALT] WS quiet %.0fs > %.0fs AND net=%d on %s - "
                    "touching %s (auto-resume eligible)",
                    elapsed, self._ws_loss_halt_threshold_s, net,
                    self.cfg.market_ticker, halt_path,
                )
                _write_halt_metadata(source="WS_HEALTH", hard=False)
                halt_by_us = True
                healthy_since = None
                continue

            # --- Recovery monitoring mode (halt_by_us=True) ---
            if not halt_path.exists():
                # External actor (manual `rm` or other code) cleared HALT
                log.info(
                    "[WS-HEALTH] HALT externally cleared; returning to normal monitoring"
                )
                halt_by_us = False
                healthy_since = None
                continue

            if ws_quiet:
                # Still no WS messages - reset stability window
                healthy_since = None
                continue

            # WS is currently healthy
            if healthy_since is None:
                healthy_since = now
                log.info(
                    "[WS-HEALTH] WS recovered; awaiting %.0fs stability before auto-resume",
                    AUTO_RESUME_STABILITY_S,
                )
                continue

            stable_for = (now - healthy_since).total_seconds()
            if stable_for < AUTO_RESUME_STABILITY_S:
                continue

            # Anti-flap: count resumes in last 24h
            cutoff = now - pd.Timedelta(hours=24)
            auto_resume_history = [t for t in auto_resume_history if t > cutoff]

            if len(auto_resume_history) >= MAX_AUTO_RESUMES_PER_24H:
                log.warning(
                    "[WS-HEALTH] auto-resume BLOCKED: %d resumes in last 24h "
                    ">= limit %d. Manual `rm data/HALT` required to clear.",
                    len(auto_resume_history), MAX_AUTO_RESUMES_PER_24H,
                )
                try:
                    from src.notifications.telegram import notify
                    notify(
                        f"[FLAP-LIMIT] WS-health auto-resume blocked: "
                        f"{len(auto_resume_history)} resumes in 24h. "
                        f"Manual rm data/HALT required."
                    )
                except Exception as e:
                    log.error("[WS-HEALTH] notify flap-limit failed: %s", e)
                # Stop trying to auto-resume; leave halt_by_us=True so we don't
                # re-fire HALT (already present). Reset healthy_since so we
                # don't log this every 5s.
                healthy_since = None
                continue

            # AUTO-RESUME: remove HALT, return to normal monitoring.
            # Persist history FIRST so the next watchdog instance sees the resume
            # count even if we crash between unlink and persist.
            auto_resume_history.append(now)
            _persist_history(auto_resume_history)
            try:
                halt_path.unlink()
            except FileNotFoundError:
                pass
            except Exception as e:
                log.error("[WS-HEALTH] auto-resume unlink failed: %s", e)
                # Roll back history append since we didn't actually resume
                auto_resume_history.pop()
                _persist_history(auto_resume_history)
                continue

            log.warning(
                "[WS-HEALTH] AUTO-RESUME: WS stable for %.0fs, HALT removed "
                "(%d/%d resumes used in last 24h)",
                stable_for, len(auto_resume_history), MAX_AUTO_RESUMES_PER_24H,
            )
            try:
                from src.notifications.telegram import notify
                notify(
                    f"[RESUME] WS-health auto-cleared after {stable_for:.0f}s "
                    f"stable WS ({len(auto_resume_history)}/{MAX_AUTO_RESUMES_PER_24H} "
                    f"in 24h)"
                )
            except Exception as e:
                log.error("[WS-HEALTH] notify resume failed: %s", e)

            halt_by_us = False
            healthy_since = None

        log.info("[WS-HEALTH] watchdog exiting")

    async def _market_close_watchdog(self) -> None:
        """Sleep until the active market's close_ts, then signal _stop.

        Without this, the engine processes events on a settled market forever
        (orderbook stops updating, fills stop happening, no auto-restart). The
        shell loop only relaunches on PROCESS exit, so we need to signal stop
        when the market we're trading closes.
        """
        from datetime import datetime, timezone
        close_ts = self._parse_close_ts_from_ticker(self.cfg.market_ticker)
        if close_ts is None:
            log.warning("watchdog: couldn't parse close_ts from %s; watchdog disabled",
                        self.cfg.market_ticker)
            return
        now = datetime.now(timezone.utc)
        sleep_secs = (close_ts - now).total_seconds()
        if sleep_secs <= 0:
            log.warning("watchdog: market %s already closed; stopping immediately",
                        self.cfg.market_ticker)
            self._stop.set()
            return
        # Add a small buffer (5s) past close so any final settlement messages
        # have a chance to flow through.
        log.info("watchdog: market %s closes at %s (in %.0fs)",
                 self.cfg.market_ticker, close_ts.isoformat(), sleep_secs)
        try:
            await asyncio.sleep(sleep_secs + 5.0)
        except asyncio.CancelledError:
            return
        log.info("watchdog: market %s closed; signaling engine stop",
                 self.cfg.market_ticker)
        self._stop.set()

    # --- feeds --------------------------------------------------------------

    async def _kalshi_loop(self, ws: KalshiWebSocket) -> None:
        # Maintain an in-memory book that we update from snapshots + deltas.
        # NOTE: book state survives reconnects - subsequent snapshots will
        # overwrite it, so transient disconnects don't poison the level state.
        yes_levels: dict[int, int] = {}
        no_levels: dict[int, int] = {}

        # OUTER reconnect loop (belt-and-suspenders). The inner
        # `stream_with_reconnect` already handles per-message disconnects, but
        # if it ever bubbles up an unexpected exception (e.g. auth failure or
        # an exception type we forgot to catch), this outer loop catches it,
        # logs, sleeps, and tries again. Without this, a single uncaught
        # exception silently kills Kalshi events for the rest of the night
        # while the engine and Coinbase loop keep running.
        outer_backoff = 5.0
        while not self._stop.is_set():
            try:
                async for msg in ws.stream_with_reconnect(
                    ["orderbook_delta", "trade"],
                    market_tickers=[self.cfg.market_ticker],
                ):
                    mtype = msg.get("type")
                    payload = msg.get("msg", {})
                    # WS-health tracking. Any message from Kalshi means
                    # the WS is alive. Updated before message-type dispatch
                    # so even heartbeats/unrecognized types count as "alive".
                    self._last_kalshi_ws_recv_ts = pd.Timestamp.now(tz="UTC")

                    if mtype == "orderbook_snapshot":
                        yes_levels.clear()
                        no_levels.clear()
                        for p_str, sz_str in payload.get("yes_dollars_fp", []) or []:
                            yes_levels[int(round(float(p_str) * 100))] = int(float(sz_str))
                        for p_str, sz_str in payload.get("no_dollars_fp", []) or []:
                            no_levels[int(round(float(p_str) * 100))] = int(float(sz_str))
                    elif mtype == "orderbook_delta":
                        price_cents = int(round(float(payload.get("price_dollars", "0")) * 100))
                        delta = int(float(payload.get("delta_fp", "0")))
                        side = payload.get("side")
                        target = yes_levels if side == "yes" else no_levels
                        cur = target.get(price_cents, 0) + delta
                        if cur <= 0:
                            target.pop(price_cents, None)
                        else:
                            target[price_cents] = cur
                    elif mtype == "trade":
                        try:
                            yp_raw = (payload.get("yes_price_dollars")
                                      or payload.get("yes_price")
                                      or payload.get("price_dollars")
                                      or "0")
                            yes_price = int(round(float(yp_raw) * 100)) if "." in str(yp_raw) else int(yp_raw)
                            cnt_raw = (payload.get("count")
                                       or payload.get("count_fp")
                                       or payload.get("size")
                                       or 0)
                            count = int(float(cnt_raw))
                            taker_side = str(payload.get("taker_side", "")).lower()
                            signed_count = count if taker_side == "yes" else -count
                            ticker = payload.get("market_ticker", self.cfg.market_ticker)
                            trade_evt = KalshiTrade(
                                ts=pd.Timestamp.now(tz="UTC"),
                                market_ticker=ticker,
                                yes_price=yes_price,
                                count=count,
                                signed_count=signed_count,
                                taker_side=taker_side,
                            )
                            await self._queue.put(trade_evt)
                            if not getattr(self, "_logged_first_trade", False):
                                log.info("kalshi_loop: first trade RAW payload=%s", payload)
                                self._logged_first_trade = True
                        except Exception as e:
                            log.warning("kalshi_loop: trade parse failed: %s payload=%s", e, payload)
                        continue
                    else:
                        continue

                    ts = pd.Timestamp.now(tz="UTC")
                    ob = KalshiOrderbookUpdate(
                        ts=ts,
                        market_ticker=self.cfg.market_ticker,
                        yes_levels=sorted(yes_levels.items(), reverse=True),
                        no_levels=sorted(no_levels.items(), reverse=True),
                    )
                    self.latest_ob = ob
                    self.stats.kalshi_updates += 1
                    await self._queue.put(ob)
                # Inner stream_with_reconnect ended (shouldn't normally - its
                # while-True is the inner loop). Loop back to outer reconnect.
                log.warning("kalshi_loop: stream_with_reconnect exited unexpectedly; restarting outer loop")
            except Exception as e:
                log.warning(
                    "kalshi_loop: outer-loop caught %s: %s; reconnecting in %.1fs",
                    type(e).__name__, e, outer_backoff,
                )
                try:
                    await ws.close()
                except Exception:
                    pass
                await asyncio.sleep(outer_backoff)
                outer_backoff = min(outer_backoff * 1.5, 60.0)
        log.info("kalshi_loop: stop event set; exiting")

    async def _coinbase_loop(self, ws: CoinbaseWS) -> None:
        async for trade in ws.stream_with_reconnect():
            self.stats.btc_ticks += 1
            self.tick_store.append(trade)

            tick_event = BTCTick(ts=trade.ts, price=trade.price, size=trade.size, side=trade.side)
            await self._queue.put(tick_event)

            bar = self.dbar.on_tick(trade.ts, trade.price, trade.size, trade.side)
            if bar is not None:
                self.stats.bars_closed += 1
                await self._queue.put(BTCBarClosed(
                    bar_kind="dollar",
                    open_ts=bar.open_ts, close_ts=bar.close_ts,
                    open=bar.open, high=bar.high, low=bar.low, close=bar.close,
                    volume=bar.volume, dollar_volume=bar.dollar_volume,
                    n_ticks=bar.n_ticks, signed_dollar_flow=bar.signed_dollar_flow,
                ))

            dib_bar = self.dib.on_tick(trade.ts, trade.price, trade.size, trade.side)
            if dib_bar is not None:
                await self._queue.put(BTCBarClosed(
                    bar_kind="imbalance",
                    open_ts=dib_bar.open_ts, close_ts=dib_bar.close_ts,
                    open=dib_bar.open, high=dib_bar.high, low=dib_bar.low,
                    close=dib_bar.close, volume=dib_bar.volume,
                    dollar_volume=dib_bar.dollar_volume, n_ticks=dib_bar.n_ticks,
                    signed_dollar_flow=dib_bar.signed_dollar_flow,
                ))

    async def _consume_loop(self) -> None:
        while not self._stop.is_set():
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            # Feed market events into the executor so paper's resting limit
            # orders can fill when subsequent trades cross our price levels.
            # For LiveExecutor these hooks are no-ops - real fills come from
            # Kalshi REST/WS, not from local trade observation.
            ts = pd.Timestamp.now(tz="UTC")
            # Periodic live-balance refresh (<= once/60s, live mode only) so the
            # circuit breaker's adaptive thresholds + per-market cap stay current
            # during idle stretches (e.g. a held market settling between trades).
            # _current_bankroll_cents has a 30s TTL + 10s timeout; queued events
            # are buffered during the await, so none are lost - only delayed.
            if (self._live_rest_client is not None
                    and (self._last_bal_refresh_ts is None
                         or (ts - self._last_bal_refresh_ts).total_seconds() >= 60.0)):
                self._last_bal_refresh_ts = ts
                try:
                    await self._current_bankroll_cents()
                except Exception:
                    pass
            if isinstance(event, KalshiTrade):
                trade_fills = self.executor.on_kalshi_trade(event, ts)
                for fill in trade_fills:
                    self.positions.apply_fill(fill)
                    self.trade_log.record(fill, self.cfg.strategy_name)
                    self.stats.fills += 1
                    log.info(
                        "[MAKER FILL] %s %s %d @ %dc fee=%.2fc | %s",
                        fill.action.upper(), fill.side.upper(),
                        fill.contracts, fill.price_cents, fill.fee_cents,
                        fill.intent_reason or "(no reason)",
                    )
                    self._record_fill_for_rate_log(fill.is_maker)
            elif isinstance(event, KalshiOrderbookUpdate):
                self.executor.on_orderbook_update(event, ts)

            try:
                intents = self.strategy(event, self.positions, self.latest_ob)
            except Exception as e:
                log.exception("Strategy callback raised: %s", e)
                continue

            # Trading-hours filter - suppress all intents if current UTC
            # hour is not in the configured allow-list. Strategy still ran so
            # its internal state (bar buffer, recent predictions) stays in sync;
            # we just don't dispatch the intents it produced.
            if self._live_trading_hours is not None and intents:
                current_hour = pd.Timestamp.now(tz="UTC").hour
                if current_hour not in self._live_trading_hours:
                    # Log occasionally so we know the filter is firing; throttle
                    # so a chatty strategy doesn't spam the log every tick.
                    self._trading_hours_suppressed_count = getattr(
                        self, "_trading_hours_suppressed_count", 0,
                    ) + len(intents)
                    if self._trading_hours_suppressed_count % 50 < len(intents):
                        log.info(
                            "[TRADING-HOURS] suppressed %d intent(s) - hour %d not in %s "
                            "(cumulative suppressed this cycle: %d)",
                            len(intents), current_hour,
                            sorted(self._live_trading_hours),
                            self._trading_hours_suppressed_count,
                        )
                    intents = []

            for intent in intents or []:
                await self._execute(intent)

    def _make_live_executor_or_fallback(self, market_ticker: str) -> Executor:
        """Three-gate kill switch for LIVE mode.

        All three gates must pass before LiveExecutor is constructed; any
        failure -> return PaperExecutor with a LOUD warning. This is intentional
        - we'd rather quietly drop back to paper than crash the engine or,
        worse, silently place real orders without the operator realizing.

        Gates:
            1. /app/data/LIVE_OK sentinel file exists. The "I really meant
               EXECUTION_MODE=live" gate. Touch this file ONLY after reading
               the risk controls in src/risk/ and accepting the risk.
            2. LIVE_BANKROLL_CAP_DOLLARS env var set to a positive number.
               Maximum dollar exposure on any single order - orders whose
               worst-case cost exceeds this are rejected pre-emptively.
            3. KalshiREST client successfully constructs (creds present, key
               file exists). If anything's missing, fall back.

        Returns PaperExecutor on any gate failure. The engine continues
        operating as a paper-trade canary, just not live.
        """
        # Avoid circular import - only needed for live mode
        from src.kalshi_client import KalshiREST, load_config

        sentinel = Path("/app/data/LIVE_OK")
        if not sentinel.exists():
            log.warning("=" * 68)
            log.warning("EXECUTION_MODE=live BUT sentinel %s is missing.", sentinel)
            log.warning("Falling back to PaperExecutor (no real orders will be placed).")
            log.warning("To enable live: read the risk controls in src/risk/, then:")
            log.warning("    docker compose exec v12-engine touch %s", sentinel)
            log.warning("=" * 68)
            return PaperExecutor(self.fill_model)

        # Prefer LIVE_BANKROLL_CAP_PCT (auto-scales with balance).
        # LIVE_BANKROLL_CAP_DOLLARS still supported as legacy static cap.
        # If both are set, pct wins (logged warning).
        pct_str = os.environ.get("LIVE_BANKROLL_CAP_PCT")
        dollars_str = os.environ.get("LIVE_BANKROLL_CAP_DOLLARS")
        cap_pct: float | None = None
        cap_dollars: float | None = None

        if pct_str:
            try:
                cap_pct = float(pct_str)
            except ValueError:
                log.warning("Invalid LIVE_BANKROLL_CAP_PCT=%r - must be a number. "
                            "Falling back to PaperExecutor.", pct_str)
                return PaperExecutor(self.fill_model)
            if not (0 < cap_pct <= 1.0):
                log.warning("LIVE_BANKROLL_CAP_PCT=%s must be in (0, 1.0]. "
                            "Falling back to PaperExecutor.", cap_pct)
                return PaperExecutor(self.fill_model)

        if dollars_str:
            try:
                cap_dollars = float(dollars_str)
            except ValueError:
                if cap_pct is None:
                    log.warning("Invalid LIVE_BANKROLL_CAP_DOLLARS=%r - must be a number. "
                                "Falling back to PaperExecutor.", dollars_str)
                    return PaperExecutor(self.fill_model)
            if cap_dollars is not None and cap_dollars <= 0:
                if cap_pct is None:
                    log.warning("LIVE_BANKROLL_CAP_DOLLARS=%s must be positive. "
                                "Falling back to PaperExecutor.", cap_dollars)
                    return PaperExecutor(self.fill_model)

        if cap_pct is None and cap_dollars is None:
            log.warning("=" * 68)
            log.warning("EXECUTION_MODE=live BUT neither LIVE_BANKROLL_CAP_PCT")
            log.warning("nor LIVE_BANKROLL_CAP_DOLLARS env var is set.")
            log.warning("Falling back to PaperExecutor.")
            log.warning("Set one of:")
            log.warning("  LIVE_BANKROLL_CAP_PCT=0.10   (10%% of current balance - auto-scales)")
            log.warning("  LIVE_BANKROLL_CAP_DOLLARS=5  (static $5 dollar ceiling)")
            log.warning("=" * 68)
            return PaperExecutor(self.fill_model)

        if cap_pct is not None and cap_dollars is not None:
            log.warning("Both LIVE_BANKROLL_CAP_PCT=%s and LIVE_BANKROLL_CAP_DOLLARS=%s set; "
                        "using PCT.", cap_pct, cap_dollars)
            cap_dollars = None  # PCT takes precedence

        try:
            kalshi_cfg = load_config()  # respects KALSHI_ENV (demo|prod)
            rest = KalshiREST(kalshi_cfg, timeout_s=10.0)
        except Exception as e:
            log.warning("Failed to construct KalshiREST client (%s: %s). "
                        "Falling back to PaperExecutor.", type(e).__name__, e)
            return PaperExecutor(self.fill_model)

        self._live_rest_client = rest
        if cap_pct is not None:
            self._live_bankroll_cap_pct = cap_pct
            cap_descr = f"{cap_pct * 100:.1f}% of current balance (auto-scales)"
        else:
            self._live_bankroll_cap_cents = int(round(cap_dollars * 100))
            cap_descr = f"${cap_dollars:.2f} per order (static)"

        log.warning("=" * 68)
        log.warning("LIVE EXECUTION MODE - real Kalshi orders WILL be placed")
        log.warning("  Kalshi env:      %s", kalshi_cfg.env)
        log.warning("  Bankroll cap:    %s", cap_descr)
        log.warning("  Sentinel:        %s (exists)", sentinel)
        log.warning("  Market:          %s", market_ticker)
        log.warning("  Emergency HALT:  touch /app/data/HALT")
        log.warning("=" * 68)

        return LiveExecutor(rest, market_ticker=market_ticker)

    @staticmethod
    def _parse_trading_hours_env() -> set[int] | None:
        """Parse LIVE_TRADING_HOURS env var into a set of UTC hour ints.

        Format: comma-separated UTC hours (0-23). Whitespace tolerated.
        Examples:
            LIVE_TRADING_HOURS=8,13,17,18,21
            LIVE_TRADING_HOURS=8, 13, 17, 18, 21   (also works)

        Returns:
            set of UTC ints if env var is set and valid
            None if env var unset (no filter applied)
            None if env var is malformed (loud warning printed) - fail-open so
                strategy still trades on all hours rather than going dark silently
        """
        raw = os.environ.get("LIVE_TRADING_HOURS")
        if not raw:
            return None
        try:
            hours = {int(h.strip()) for h in raw.split(",") if h.strip()}
        except ValueError:
            log.warning("LIVE_TRADING_HOURS=%r contains non-integer values; "
                        "treating as UNSET (no filter applied).", raw)
            return None
        bad = {h for h in hours if not (0 <= h <= 23)}
        if bad:
            log.warning("LIVE_TRADING_HOURS contains out-of-range hours %s; "
                        "treating as UNSET (no filter applied).", bad)
            return None
        if not hours:
            log.warning("LIVE_TRADING_HOURS is empty; treating as UNSET.")
            return None
        log.warning("=" * 68)
        log.warning("[TRADING-HOURS] filter ACTIVE - intents only fire during UTC hours: %s",
                    sorted(hours))
        log.warning("  (%d of 24 hours, %d%% of day)",
                    len(hours), int(len(hours) / 24 * 100))
        log.warning("=" * 68)
        return hours

    async def _current_bankroll_cents(self) -> int | None:
        """Read current Kalshi balance for percentage-cap calc.

        Cached for self._live_balance_cache_ttl_s seconds to avoid hammering
        Kalshi on every intent in a burst. Returns None on failure (cap check
        then falls back to denying or letting through based on caller).
        """
        if self._live_rest_client is None:
            return None
        now = pd.Timestamp.now(tz="UTC")
        if (
            self._live_balance_cache_cents is not None
            and self._live_balance_cache_ts is not None
            and (now - self._live_balance_cache_ts).total_seconds() < self._live_balance_cache_ttl_s
        ):
            return self._live_balance_cache_cents
        try:
            bal_resp = await self._live_rest_client.get_balance()
            cents = int(bal_resp.get("balance", 0))
            self._live_balance_cache_cents = cents
            self._live_balance_cache_ts = now
            return cents
        except Exception as e:
            log.warning("[LIVE CAP] balance probe failed (%s: %s); cap check will use stale cache or deny",
                        type(e).__name__, e)
            return self._live_balance_cache_cents  # may be None or stale

    def _cached_bankroll_usd(self) -> float | None:
        """Sync read of the most-recent live balance in USD, for the circuit
        breaker's adaptive thresholds. Returns None if not yet probed (the CB
        then uses its static fallback base). The cache is refreshed by the
        per-order cap path (_current_bankroll_cents, 30s TTL)."""
        c = getattr(self, "_live_balance_cache_cents", None)
        return c / 100.0 if c is not None else None

    async def _execute(self, intent: OrderIntent) -> None:
        self.stats.intents_received += 1
        ts = pd.Timestamp.now(tz="UTC")

        # Per-order bankroll cap check (live mode only). Reject
        # orders whose worst-case dollar cost exceeds the configured cap
        # BEFORE they reach the wire. Two modes:
        #   PCT: cap = current_balance x pct, recomputed per call
        #   DOLLARS (older): static cap_cents
        # PCT takes precedence if both are set (verified at construction).
        if intent.action == "buy":
            cap_cents: int | None = None
            cap_descr = ""
            if self._live_bankroll_cap_pct is not None:
                balance_cents = await self._current_bankroll_cents()
                if balance_cents is None:
                    log.warning(
                        "[LIVE CAP] DENY %s %s %d - could not read balance for pct cap | reason=%s",
                        intent.action.upper(), intent.side.upper(),
                        intent.contracts, intent.reason or "(no reason)",
                    )
                    self.stats.unfilled_contracts += intent.contracts
                    return
                cap_cents = int(balance_cents * self._live_bankroll_cap_pct)
                cap_descr = f"{self._live_bankroll_cap_pct * 100:.1f}%% of ${balance_cents/100:.2f} = ${cap_cents/100:.2f}"
            elif self._live_bankroll_cap_cents is not None:
                cap_cents = self._live_bankroll_cap_cents
                cap_descr = f"static ${cap_cents/100:.2f}"

            if cap_cents is not None:
                # Since 2026-06-12 the cap calculation uses the actual limit
                # price for limit orders. Previously hardcoded 100c per contract
                # treated all orders as if they could fill at any price up to
                # $1.00 - overly conservative for v12's longshot strategy class
                # where limit price is often 2-10c (e.g., BUY YES 28 @ 4c was
                # treated as $28 worst case when actual is $1.12).
                #
                # Rules:
                #   - LIMIT orders: worst case = contracts x limit_price_cents
                #     (Kalshi never fills above the limit price)
                #   - MARKET orders: worst case = contracts x 100c
                #     (could pay any price up to $1.00)
                #   - LIMIT without price (defensive): treat as market
                if intent.type_ == "limit" and intent.limit_price_cents is not None:
                    worst_case_cents = intent.contracts * intent.limit_price_cents
                    order_descr = f"LIMIT {intent.contracts} @ {intent.limit_price_cents}c"
                else:
                    worst_case_cents = intent.contracts * 100
                    order_descr = f"MARKET-worst-case {intent.contracts}x100c"

                if worst_case_cents > cap_cents:
                    log.warning(
                        "[LIVE CAP] rejecting %s %s %s ($%.2f > cap %s) | reason=%s",
                        intent.action.upper(), intent.side.upper(),
                        order_descr, worst_case_cents / 100.0, cap_descr,
                        intent.reason or "(no reason)",
                    )
                    self.stats.unfilled_contracts += intent.contracts
                    return

        # Routes through self.executor - PaperExecutor or LiveExecutor.
        # Rest of this function (logging, position apply, trade log) is
        # execution-agnostic and doesn't change between modes.
        result = await self.executor.execute(intent, self.latest_ob, ts)
        for fill in result.fills:
            self.positions.apply_fill(fill)
            self.trade_log.record(fill, self.cfg.strategy_name)
            self.stats.fills += 1
            log.info(
                "[FILL] %s %s %d @ %dc fee=%.2fc maker=%s | %s",
                intent.action.upper(), intent.side.upper(),
                fill.contracts, fill.price_cents, fill.fee_cents, fill.is_maker,
                intent.reason or "(no reason)",
            )
            self._record_fill_for_rate_log(fill.is_maker)
        self.stats.unfilled_contracts += result.unfilled_contracts
        if result.rejection_reason and not result.fills:
            log.info("[REJECT] %s -> %s", intent, result.rejection_reason)

    def _record_fill_for_rate_log(self, is_maker: bool) -> None:
        """Tally a fill into the maker/taker counter; log every N fills.

        Per-engine (per-market) counters - they reset when the engine is
        torn down at market close. Useful for spotting execution-quality
        drift within a single market run; for cross-market views, query
        `fills` in paper_trade.sqlite directly.
        """
        self._fills_total += 1
        if is_maker:
            self._fills_maker += 1
        if self._fills_total % self._fills_log_every_n == 0:
            rate = self._fills_maker / self._fills_total
            log.info(
                "[RATE] market=%s  fills=%d  maker=%d (%.1f%%)  taker=%d (%.1f%%)",
                self.cfg.market_ticker,
                self._fills_total,
                self._fills_maker, 100 * rate,
                self._fills_total - self._fills_maker, 100 * (1 - rate),
            )


# --- helpers ----------------------------------------------------------------


async def find_active_kxbtc15m_market() -> str:
    """Return the ticker of the currently-open KXBTC15M market whose 15-minute
    trading window closes soonest IN THE FUTURE.

    Bug fix 2026-05-09: Kalshi's API returns BOTH `close_time` (when the 15-min
    trading window ends; the actual settlement event we care about) and
    `expiration_time` (a separate field roughly 7 days later, likely the contract
    clearing/finalization timestamp). The previous version sorted by
    expiration_time, which (a) reported a misleading expiry to the log, and
    (b) failed to filter out markets whose 15-min window had already closed
    but were still listed as status=open (a demo-environment quirk). Both
    issues meant the engine could pick a stale market with no live trading.

    The fix: filter for close_time > now, sort by close_time, pick soonest.
    """
    from datetime import datetime, timezone

    cfg = load_config()
    async with KalshiREST(cfg) as api:
        resp = await api.get_markets(series_ticker="KXBTC15M", status="open", limit=20)
        markets = resp.get("markets", []) if isinstance(resp, dict) else []
        if not markets:
            raise RuntimeError("No open KXBTC15M markets found.")

        now = datetime.now(timezone.utc)

        def _close_dt(m: dict) -> datetime | None:
            ct = m.get("close_time")
            if not ct:
                return None
            try:
                return datetime.fromisoformat(ct.replace("Z", "+00:00"))
            except Exception:
                return None

        # Skip markets closing in less than MIN_RUNTIME_SEC. Engine startup
        # (model load + WS connections) can take 30-180 sec, so picking a
        # market that closes within that window means no events ever flow.
        # 180 sec = 3 minutes leaves a small safety margin for slow startup.
        MIN_RUNTIME_SEC = 180.0
        future_markets = [
            (m, dt) for m in markets
            if (dt := _close_dt(m)) is not None
            and (dt - now).total_seconds() > MIN_RUNTIME_SEC
        ]
        if not future_markets:
            raise RuntimeError(
                f"No KXBTC15M markets with close_time > now + {MIN_RUNTIME_SEC:.0f}s "
                f"({now.isoformat()}). The next 15-min market starts in <3min - "
                f"either wait a moment and re-run, or extend MIN_RUNTIME_SEC."
            )
        future_markets.sort(key=lambda pair: pair[1])
        m, close_dt = future_markets[0]
        ticker = m["ticker"]
        seconds_to_close = (close_dt - now).total_seconds()
        log.info(
            "Active market: %s  close_time=%s  (%.0fs to close;  expiration_time=%s)",
            ticker, close_dt.isoformat(), seconds_to_close, m.get("expiration_time"),
        )
        return ticker
