"""LiveExecutor - Executor implementation backed by real Kalshi REST.

Translates OrderIntents into real Kalshi orders and waits for fills via
short-window polling on `/portfolio/fills`.

execute() flow:
    1. Validate intent (no contracts -> reject; ticker mismatch -> reject;
       limit-order without price -> reject).
    2. Generate a deterministic client_order_id for idempotency + traceability.
    3. Place the order through KalshiREST.create_order (version 2 of the order
       API): a good-till-canceled limit order with a 30 second expiration.
    4. On 4xx error from create_order: return ExecutionResult with the
       Kalshi-provided rejection reason. The engine logs and moves on.
    5. Poll /portfolio/fills filtered by ticker, match the fills by order_id,
       dedupe, and accumulate until the target contracts are filled or
       fill_poll_timeout_s has elapsed. Cancel what is unfilled.
    6. Construct Fill objects matching the same shape as PaperExecutor.
    7. Return ExecutionResult.

Also hosts the reconciliation loop: a 60s background task that compares the
internal `PositionBook` to Kalshi's `/portfolio/positions` view, logs
`[RECONCILE-OK]` or `[RECONCILE-DIVERGE]` and triggers HALT on persistent
divergence.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.execution.base import ExecutionResult
# KalshiAPIError comes from errors.py (no httpx dep) so unit tests can import
# live.py without needing httpx installed. The KalshiREST type is only used
# for type hints - guarded by TYPE_CHECKING so tests can pass a duck-typed
# fake REST client without importing the real one.
from src.kalshi_client.errors import KalshiAPIError
from src.paper_trade.events import (
    Fill,
    KalshiOrderbookUpdate,
    KalshiTrade,
    OrderIntent,
)

if TYPE_CHECKING:
    from src.kalshi_client.rest import KalshiREST

log = logging.getLogger(__name__)


def make_client_order_id(intent: OrderIntent, ts: pd.Timestamp) -> str:
    """Generate a deterministic client_order_id for idempotency + traceability.

    Format: v12-{hash20}     # 24 chars total

    Length is FIXED at 24 chars regardless of ticker length. Kalshi rejects
    overly long client_order_ids ('invalid_parameters' 400 on ~76-char ids
    from multivariate-event tickers - found on 2026-06-11).
    Original format `v12-{ticker}-{ts_ms}-{hash8}` could blow past 70 chars
    for the longer multivariate tickers; this shorter form is safe across
    all Kalshi tickers we'll ever see.

    Determinism: same OrderIntent at same timestamp -> same client_order_id.
    If the engine resubmits (e.g. after a retry), Kalshi rejects the
    duplicate instead of double-trading. Critical safety property for a
    paper-trade-style engine that doesn't track open orders across restarts.

    Collision space: 2^80 from a 20-char (80-bit) sha256 prefix. At any
    realistic order rate the birthday-collision probability is effectively
    zero.

    Trade-off vs the long form: lose the ability to grep coids by ticker
    in logs. Compensate by ALWAYS logging the ticker alongside the coid
    in [LIVE ORDER] log lines, and by using order_id (Kalshi's UUID) as
    the primary cross-reference key for fills.
    """
    payload = (
        f"{intent.market_ticker}|{intent.side}|{intent.action}|{intent.type_}|"
        f"{intent.contracts}|{intent.limit_price_cents}|{intent.reason}|"
        f"{int(ts.timestamp() * 1000)}"
    )
    h = hashlib.sha256(payload.encode()).hexdigest()[:20]
    return f"v12-{h}"


def _fill_dedup_key(fill_dict: dict[str, Any]) -> str:
    """Stable unique key for a Kalshi fill response row.

    Used to dedupe across repeated polls of /portfolio/fills.

    Primary: `trade_id` (Kalshi's per-execution identifier).
    Fallback: composite of created_time + count + price + side, in case
    trade_id is absent in some response shape.
    """
    tid = fill_dict.get("trade_id")
    if tid:
        return f"tid:{tid}"
    return (
        f"fb:{fill_dict.get('created_time', '')}"
        f"|{fill_dict.get('count', 0)}"
        f"|{fill_dict.get('yes_price', '')}"
        f"|{fill_dict.get('no_price', '')}"
        f"|{fill_dict.get('side', '')}"
    )


class LiveExecutor:
    """Real Kalshi order placement + fill tracking. Implements Executor Protocol.

    Single-market scoped: one LiveExecutor instance corresponds to one
    KXBTC15M market. The engine instantiates a new one per market cycle
    (same lifecycle as PaperExecutor).

    Not safe for concurrent execute() calls on the same instance - the
    engine's _consume_loop serializes events, so this is fine in practice.
    If you ever fan execute() out to a worker pool, add a per-coid lock.
    """

    def __init__(
        self,
        rest: "KalshiREST",
        market_ticker: str,
        *,
        fill_poll_timeout_s: float = 2.0,
        fill_poll_interval_s: float = 0.25,
        fills_per_poll: int = 50,
    ) -> None:
        self._rest = rest
        self._market_ticker = market_ticker
        self._fill_poll_timeout_s = fill_poll_timeout_s
        self._fill_poll_interval_s = fill_poll_interval_s
        self._fills_per_poll = fills_per_poll

    async def execute(
        self,
        intent: OrderIntent,
        latest_ob: KalshiOrderbookUpdate | None,
        ts: pd.Timestamp,
    ) -> ExecutionResult:
        # --- Step 1: validate intent --------------------------------------
        if intent.contracts <= 0:
            return ExecutionResult([], 0, "non-positive contracts")
        if intent.market_ticker != self._market_ticker:
            return ExecutionResult(
                [], intent.contracts,
                f"intent_ticker_mismatch: intent={intent.market_ticker} "
                f"executor={self._market_ticker}",
            )
        if intent.type_ not in ("limit", "market"):
            return ExecutionResult([], intent.contracts, f"unknown_order_type:{intent.type_}")
        if intent.type_ == "limit" and intent.limit_price_cents is None:
            return ExecutionResult([], intent.contracts, "limit_order_missing_price")

        # --- Step 2: generate client_order_id ----------------------------
        client_order_id = make_client_order_id(intent, ts)

        # --- Step 3: map intent to create_order args ---------------------
        # Kalshi requires `yes_price` OR `no_price` on EVERY order, including
        # type=market (found on 2026-06-11: API returns
        # `invalid_order: exactly one of yes_price, no_price, yes_price_dollars,
        # or no_price_dollars should be provided`).
        #
        # For market orders we translate to "aggressive limit": buy YES @ 99c
        # (will lift any ask up to 99c), sell YES @ 1c (will hit any bid down
        # to 1c). For binary markets where price in [1, 99] cents, this is
        # equivalent to a real market order in practice.
        yes_price = no_price = None
        if intent.type_ == "limit":
            if intent.side == "yes":
                yes_price = intent.limit_price_cents
            else:
                no_price = intent.limit_price_cents
        elif intent.type_ == "market":
            aggressive = 99 if intent.action == "buy" else 1
            if intent.side == "yes":
                yes_price = aggressive
            else:
                no_price = aggressive

        # --- Step 4: place the order -------------------------------------
        try:
            # time_in_force omitted - Kalshi rejects English abbreviations
            # ("IOC"/"GTC"/"FOK") with "oneof" validator error. Found
            # on 2026-06-11. Platform default applies (GTC for limit; market
            # orders execute immediately). IOC-like behavior achieved via
            # explicit cancel after poll window (see step 6).
            order_resp = await self._rest.create_order(
                ticker=intent.market_ticker,
                side=intent.side,
                action=intent.action,
                type_=intent.type_,
                count=intent.contracts,
                client_order_id=client_order_id,
                yes_price=yes_price,
                no_price=no_price,
            )
            # V2 response is FLAT: {order_id, fill_count, remaining_count,
            # average_fill_price, average_fee_paid, ts_ms} - legacy v1 nested it
            # under "order". Point order_dict at the flat response so the step-6
            # references still resolve (under IOC the order self-cancels, so the
            # step-6 cancel degrades to a harmless 404/410 best-effort no-op).
            order_dict = order_resp or {}
            order_id = order_dict.get("order_id")
            log.info(
                "[LIVE ORDER v2] %s %s %s %d @ %s | coid=%s | order_id=%s | "
                "fill=%s remaining=%s",
                intent.action.upper(),
                intent.side.upper(),
                intent.type_.upper(),
                intent.contracts,
                intent.limit_price_cents if intent.limit_price_cents is not None else "MKT",
                client_order_id,
                order_id,
                order_dict.get("fill_count", "?"),
                order_dict.get("remaining_count", "?"),
            )
            if not order_id:
                # Without an order_id we can't match fills back to this order.
                # Kalshi has never produced this in practice; defensive only.
                return ExecutionResult(
                    [], intent.contracts,
                    "create_order_response_missing_order_id",
                )
        except KalshiAPIError as e:
            log.warning(
                "[LIVE REJECT] coid=%s kalshi_%d: %s",
                client_order_id, e.status, e.body[:200],
            )
            return ExecutionResult(
                [], intent.contracts,
                f"kalshi_api_{e.status}: {e.body[:200]}",
            )
        except Exception as e:
            # Unexpected (network, internal). Surface as rejection but log
            # with full trace so we can investigate.
            log.exception(
                "[LIVE EXCEPTION] coid=%s placing order: %s", client_order_id, e,
            )
            return ExecutionResult(
                [], intent.contracts,
                f"exception: {type(e).__name__}: {str(e)[:200]}",
            )

        # --- Step 5: poll for fills --------------------------------------
        fills: list[Fill] = []
        seen_fill_keys: set[str] = set()
        filled_count = 0
        target = intent.contracts
        poll_start = pd.Timestamp.now(tz="UTC")
        deadline = poll_start + pd.Timedelta(seconds=self._fill_poll_timeout_s)

        while pd.Timestamp.now(tz="UTC") < deadline:
            try:
                fills_resp = await self._rest.get_fills(
                    ticker=intent.market_ticker, limit=self._fills_per_poll,
                )
            except KalshiAPIError as e:
                log.warning(
                    "[LIVE POLL] get_fills failed coid=%s status=%d: %s",
                    client_order_id, e.status, e.body[:200],
                )
                await asyncio.sleep(self._fill_poll_interval_s)
                continue
            except Exception as e:
                log.warning(
                    "[LIVE POLL] get_fills exception coid=%s %s: %s",
                    client_order_id, type(e).__name__, e,
                )
                await asyncio.sleep(self._fill_poll_interval_s)
                continue

            all_fills = (fills_resp or {}).get("fills") or []
            # Fills are matched by order_id (NOT client_order_id - Kalshi
            # /portfolio/fills response does not include client_order_id;
            # verified against the demo API on 2026-06-11).
            matching = [f for f in all_fills if f.get("order_id") == order_id]

            new_count = self._process_matching_fills(
                matching, intent, ts, seen_fill_keys, fills,
            )
            filled_count += new_count

            if filled_count >= target:
                # Fully filled - no need to keep polling.
                break

            await asyncio.sleep(self._fill_poll_interval_s)

        # --- Step 6: cancel any unfilled remainder -----------------------
        # Since we can't use IOC TIF (Kalshi rejects the string), our
        # safety net for "don't leave a resting order behind" is to
        # explicitly cancel after the poll window. Best-effort; if the
        # cancel itself errors we log and continue - the worst case is a
        # resting order on Kalshi that the engine doesn't know about,
        # which the reconciliation loop will catch.
        #
        # Skip cancel if the create_order response already showed the
        # order as fully executed - DELETE on an executed order returns
        # 404 (verified on 2026-06-11).
        unfilled = max(0, target - filled_count)
        order_already_executed = (
            order_dict.get("status") == "executed"
            and int(float(order_dict.get("remaining_count_fp", 0) or 0)) == 0
        )
        if unfilled > 0 and intent.type_ == "limit" and not order_already_executed:
            try:
                await self._rest.cancel_order(order_id)
                log.info("[LIVE CANCEL] unfilled=%d coid=%s order_id=%s",
                         unfilled, client_order_id, order_id)
            except Exception as e:
                log.warning(
                    "[LIVE CANCEL FAIL] coid=%s order_id=%s %s: %s - "
                    "may leave resting order; reconciliation will catch",
                    client_order_id, order_id, type(e).__name__, e,
                )

            # --- Step 6b: post-cancel final poll ---
            # Fills can land at Kalshi BETWEEN our last poll and the cancel
            # taking effect. Without this final poll, those fills end up at
            # Kalshi but never in our PositionBook -> RECONCILE-DIVERGE.
            # On 2026-06-12 this caused a 21-contract miss on
            # KXBTC121300.
            #
            # We re-poll get_fills ONCE here. If new fills appear for this
            # order_id, record them via the same helper used in the main
            # poll loop. Best-effort - if this poll fails, reconciliation
            # is still the safety net; we just want to close the window.
            try:
                late_resp = await self._rest.get_fills(
                    ticker=intent.market_ticker, limit=self._fills_per_poll,
                )
                late_all = (late_resp or {}).get("fills") or []
                late_matching = [
                    f for f in late_all if f.get("order_id") == order_id
                ]
                late_new_count = self._process_matching_fills(
                    late_matching, intent, ts, seen_fill_keys, fills,
                )
                if late_new_count > 0:
                    filled_count += late_new_count
                    log.warning(
                        "[LIVE POST-CANCEL RECOVERY] coid=%s order_id=%s "
                        "recovered %d contract(s) that filled between last "
                        "poll and cancel",
                        client_order_id, order_id, late_new_count,
                    )
            except Exception as e:
                log.error(
                    "[LIVE POST-CANCEL POLL FAIL] coid=%s order_id=%s %s: %s "
                    " - reconciliation is still the safety net",
                    client_order_id, order_id, type(e).__name__, e,
                )

        # --- Step 7: assemble ExecutionResult -----------------------------
        rejection_reason: str | None = None
        if not fills and unfilled == target:
            rejection_reason = "no_fill_in_window"

        return ExecutionResult(
            fills=fills,
            unfilled_contracts=unfilled,
            rejection_reason=rejection_reason,
        )

    def _process_matching_fills(
        self,
        matching: list[dict],
        intent: "OrderIntent",
        ts: pd.Timestamp,
        seen_fill_keys: set[str],
        fills: list[Fill],
    ) -> int:
        """Convert raw Kalshi fill dicts -> Fill objects, dedupe, and append.

        Used by the poll loop and by the post-cancel recovery poll. Mutates
        `seen_fill_keys` and `fills`; returns the count of new contracts added.

        - dedupe by `_fill_dedup_key`
        - count via `count_fp` (Kalshi STRING decimal)
        - fee via `fee_cost` (dollars-decimal STRING)
        - price via `yes_price_dollars` / `no_price_dollars` (dollars STRING)
        - maker flag = NOT is_taker
        """
        new_contracts = 0
        for fill_dict in matching:
            key = _fill_dedup_key(fill_dict)
            if key in seen_fill_keys:
                continue
            seen_fill_keys.add(key)

            # Count: Kalshi returns `count_fp` as a decimal STRING
            count_raw = fill_dict.get("count_fp", fill_dict.get("count", 0))
            try:
                fill_count = int(float(count_raw))
            except (TypeError, ValueError):
                fill_count = 0
            if fill_count <= 0:
                continue

            # Fee: dollars-decimal STRING ("0.000700" = $0.0007 = 0.07c)
            fee_raw = fill_dict.get(
                "fee_cost",
                fill_dict.get("fees", fill_dict.get("fee", 0)),
            )
            try:
                fee_dollars = float(fee_raw)
            except (TypeError, ValueError):
                fee_dollars = 0.0
            fee_cents = fee_dollars * 100.0

            # Price: yes_price_dollars / no_price_dollars as STRINGS
            if intent.side == "yes":
                price_raw = fill_dict.get(
                    "yes_price_dollars", fill_dict.get("yes_price", 0),
                )
            else:
                price_raw = fill_dict.get(
                    "no_price_dollars", fill_dict.get("no_price", 0),
                )
            try:
                price_dollars = float(price_raw)
                if 0.0 <= price_dollars <= 1.0:
                    price = int(round(price_dollars * 100))
                else:
                    price = int(round(price_dollars))
            except (TypeError, ValueError):
                price = 0

            # Maker flag: maker = NOT is_taker
            is_taker_raw = fill_dict.get("is_taker")
            if is_taker_raw is None:
                is_maker = bool(fill_dict.get("is_maker", False))
            else:
                is_maker = not bool(is_taker_raw)

            fills.append(
                Fill(
                    ts=ts,
                    market_ticker=intent.market_ticker,
                    side=intent.side,
                    action=intent.action,
                    contracts=fill_count,
                    price_cents=price,
                    fee_cents=fee_cents,
                    is_maker=is_maker,
                    intent_reason=intent.reason,
                )
            )
            new_contracts += fill_count

        return new_contracts

    def on_kalshi_trade(
        self,
        trade: KalshiTrade,
        ts: pd.Timestamp,
    ) -> list[Fill]:
        # Live fills come from Kalshi REST/WS, not from observing public
        # trades. PaperExecutor uses this hook to drive resting-order maker
        # fills; LiveExecutor returns empty since Kalshi owns that state.
        return []

    def on_orderbook_update(
        self,
        ob: KalshiOrderbookUpdate,
        ts: pd.Timestamp,
    ) -> None:
        # Kalshi handles resting-order expiry server-side. Nothing for us
        # to do per-orderbook-tick.
        return None

    # ---------------------------------------------------------------------
    # Reconciliation background task
    # ---------------------------------------------------------------------

    async def reconcile_once(self, position_book: Any) -> str:
        """Single reconciliation check. Returns 'OK', 'DIVERGE', or 'ERROR'.

        Diff strategy:
            internal_net = position_book.net_yes_contracts(market_ticker)
            kalshi_net   = sum(int(float(p.position_fp)) for matching market_positions)
        If |internal_net - kalshi_net| > 0 -> DIVERGE.

        Also surfaces Kalshi's `resting_orders_count`. We expect 0 (our
        cancel-on-unfilled path should leave nothing resting). A non-zero
        count means an order didn't get cancelled and is sitting on Kalshi
        - log it loudly even if net_contracts agrees.
        """
        try:
            resp = await self._rest.get_positions(ticker=self._market_ticker)
        except KalshiAPIError as e:
            log.warning("[RECONCILE] get_positions kalshi_%d: %s", e.status, e.body[:200])
            return "ERROR"
        except Exception as e:
            log.warning("[RECONCILE] get_positions %s: %s", type(e).__name__, e)
            return "ERROR"

        market_positions = (resp or {}).get("market_positions") or []
        kalshi_net = 0
        kalshi_resting = 0
        for mp in market_positions:
            if mp.get("ticker") != self._market_ticker:
                continue
            try:
                kalshi_net += int(float(mp.get("position_fp", "0") or "0"))
            except (TypeError, ValueError):
                pass
            try:
                kalshi_resting += int(mp.get("resting_orders_count", 0) or 0)
            except (TypeError, ValueError):
                pass

        internal_net = int(position_book.net_yes_contracts(self._market_ticker))

        if kalshi_net != internal_net:
            log.warning(
                "[RECONCILE-DIVERGE] ticker=%s kalshi_net=%d internal_net=%d "
                "kalshi_resting=%d",
                self._market_ticker, kalshi_net, internal_net, kalshi_resting,
            )
            return "DIVERGE"

        if kalshi_resting > 0:
            # Net agrees but Kalshi has resting orders we didn't track.
            # Not strictly a DIVERGE since the position view matches, but
            # worth surfacing - could indicate cancel-on-unfilled failed
            # and left an order live.
            log.warning(
                "[RECONCILE-RESTING] ticker=%s net=%d agrees BUT kalshi_resting=%d "
                " - our cancel-on-unfilled may have failed",
                self._market_ticker, kalshi_net, kalshi_resting,
            )

        log.info(
            "[RECONCILE-OK] ticker=%s net=%d resting=%d",
            self._market_ticker, kalshi_net, kalshi_resting,
        )
        return "OK"

    async def run_reconciliation_loop(
        self,
        position_book: Any,
        stop_event: asyncio.Event,
        halt_file_path: "Path",
        *,
        interval_s: float = 60.0,
        halt_after_n_consecutive_diverge: int = 3,
        auto_resume_after_ok: int = 3,
    ) -> None:
        """Background task: reconcile every interval_s. HALT on persistent
        divergence (N consecutive DIVERGE returns).

        Loops until stop_event is set OR HALT is triggered.

        The stop_event-aware sleep means engine shutdown doesn't have to wait
        a full interval to exit cleanly.
        """
        from pathlib import Path  # noqa: F401 - for runtime type hint

        log.info(
            "[RECONCILE] starting reconciliation loop interval=%.0fs halt_after=%d",
            interval_s, halt_after_n_consecutive_diverge,
        )
        consecutive_diverge = 0
        consecutive_ok = 0
        while not stop_event.is_set():
            # Sleep with early-exit if stop_event fires
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
                # If we get here without TimeoutError, stop was signalled
                break
            except asyncio.TimeoutError:
                pass  # interval elapsed - proceed with reconciliation

            if stop_event.is_set():
                break

            # One failed cycle must not end the loop: catch, log, continue.
            # On 2026-06-12 the loop went silent for 5+ minutes with no
            # exception surfacing through asyncio.gather(return_exceptions=True),
            # and the engine ran on stale position state.
            try:
                result = await self.reconcile_once(position_book)
            except Exception as e:
                log.error(
                    "[RECONCILE] cycle threw %s: %s - treating as ERROR, "
                    "loop continues, no consecutive_diverge increment",
                    type(e).__name__, e, exc_info=True,
                )
                continue

            if result == "DIVERGE":
                consecutive_diverge += 1
                consecutive_ok = 0
                if consecutive_diverge >= halt_after_n_consecutive_diverge:
                    log.error(
                        "[RECONCILE-HALT] %d consecutive DIVERGE on %s - touching %s",
                        consecutive_diverge, self._market_ticker, halt_file_path,
                    )
                    try:
                        # Write a marker INTO the sentinel when WE create it, so the
                        # auto-recover below can tell a reconcile-set HALT
                        # (auto-clearable) from a manual/other HALT (empty file ->
                        # never auto-cleared). If it already exists, leave content
                        # as-is (don't convert a manual HALT into a clearable one).
                        if not halt_file_path.exists():
                            halt_file_path.write_text("RECONCILE-SET\n")
                        else:
                            halt_file_path.touch()
                    except Exception as e:
                        log.error("[RECONCILE-HALT] mark %s failed: %s",
                                  halt_file_path, e)
                    stop_event.set()
                    break
            elif result == "OK":
                consecutive_diverge = 0
                consecutive_ok += 1
                # AUTO-RECOVER: once several clean cycles follow a reconcile-set
                # HALT, the divergence has resolved (e.g. the divergent market
                # settled) -> clear the HALT so the engine resumes WITHOUT a manual
                # rm. Only clears reconcile-set halts (sentinel contains the
                # marker); a manual HALT (empty file) is never touched. Fully
                # wrapped so a file error can never kill this safety-critical loop.
                try:
                    if (consecutive_ok >= auto_resume_after_ok
                            and halt_file_path.exists()
                            and "RECONCILE-SET" in halt_file_path.read_text()):
                        halt_file_path.unlink()
                        consecutive_ok = 0
                        log.warning(
                            "[RECONCILE-AUTORESUME] cleared reconcile-set HALT (%s) "
                            "after %d consecutive RECONCILE-OK - engine resuming",
                            halt_file_path, auto_resume_after_ok,
                        )
                except FileNotFoundError:
                    consecutive_ok = 0
                except Exception as e:
                    log.error("[RECONCILE-AUTORESUME] non-fatal error: %s", e)
            # ERROR: don't increment consecutive_diverge - transient network
            # issues shouldn't trigger HALT
        log.info("[RECONCILE] reconciliation loop exiting")
