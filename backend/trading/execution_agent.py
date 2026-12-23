"""Order lifecycle manager for broker submissions and confirmed fills.

An exchange acknowledgement is not a fill. This module resolves broker order
states before reporting executed quantity and never resubmits an order whose
final state is unknown.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import math
import os
from typing import Any, Dict, List, Optional
import uuid

import services.ingestion as _ingestion_mod
from trading.live_state import LiveSafetyStore, get_live_safety_store

logger = logging.getLogger("apex.execution_agent")


class ExecutionAgent:
    """Track broker orders until fill/rejection/cancellation is confirmed."""

    _FILLED = {"FILLED", "COMPLETE", "COMPLETED", "TRADED"}
    _REJECTED = {"REJECTED", "FAILED"}
    _CANCELLED = {"CANCELLED", "CANCELED", "EXPIRED", "CANCELLED_AFTER_MARKET_ORDER"}

    def __init__(
        self,
        broker: Any = None,
        *,
        default_slice_delay_sec: float = 0.0,
        status_poll_interval_sec: float = 0.25,
        status_timeout_sec: float = 4.0,
        cancel_confirm_timeout_sec: float = 1.0,
        state_store: LiveSafetyStore | None = None,
    ) -> None:
        self.broker = broker
        self.default_slice_delay_sec = max(0.0, float(default_slice_delay_sec))
        self.status_poll_interval_sec = max(0.01, float(status_poll_interval_sec))
        self.status_timeout_sec = max(0.0, float(status_timeout_sec))
        self.cancel_confirm_timeout_sec = max(0.0, float(cancel_confirm_timeout_sec))
        self.orders: dict[str, dict[str, Any]] = {}
        self._state_store = state_store
        self._explicit_state_store = state_store is not None
        self._orders_loaded = False

    def _persistent_state_enabled(self) -> bool:
        return self._explicit_state_store or "PYTEST_CURRENT_TEST" not in os.environ

    def _get_state_store(self) -> LiveSafetyStore:
        if self._state_store is None:
            self._state_store = get_live_safety_store()
        return self._state_store

    def _ensure_orders_loaded(self) -> None:
        if self._orders_loaded:
            return
        if not self._persistent_state_enabled():
            self._orders_loaded = True
            return
        # Persistence corruption is an error, not permission to submit into an
        # account whose pending-order state was silently forgotten.
        self.orders.update(self._get_state_store().load_executions())
        self._orders_loaded = True

    def _persist_execution(self, state: Dict[str, Any]) -> None:
        self._ensure_orders_loaded()
        if self._persistent_state_enabled():
            self._get_state_store().save_execution(state)

    def _persist_cash_fill(self, execution: Dict[str, Any], child: Dict[str, Any]) -> None:
        if bool(getattr(self.broker, "is_paper", False)) or not self._persistent_state_enabled():
            return
        order_id = child.get("order_id")
        qty = int(child.get("filled_qty") or 0)
        price = float(child.get("avg_fill_price") or 0.0)
        if qty <= 0 or price <= 0:
            return
        if not order_id:
            raise RuntimeError("Confirmed live fill has no broker order id for cash-ledger idempotency")
        fees = float(child.get("commission") or 0.0) + float(child.get("dp_charge") or 0.0)
        self._get_state_store().record_cash_fill(
            execution_id=str(execution["execution_id"]),
            broker_order_id=str(order_id),
            symbol=str(execution["symbol"]),
            side=str(execution["side"]),
            quantity=qty,
            price_inr=price,
            fees_inr=fees,
        )

    def attach_broker(self, broker: Any) -> None:
        self.broker = broker

    @staticmethod
    def plan_vwap_slices(quantity: float, *, max_chunk: int = 500) -> list[int]:
        qty_i = ExecutionAgent._int_qty(quantity)
        if qty_i <= 0:
            return []
        if qty_i <= max_chunk:
            return [qty_i]
        n_slices = max(2, min(10, (qty_i + max_chunk - 1) // max_chunk))
        base, rem = divmod(qty_i, n_slices)
        return [base + (1 if idx < rem else 0) for idx in range(n_slices) if base + (1 if idx < rem else 0) > 0]

    @classmethod
    def _status_class(cls, raw_status: Any) -> str:
        status = str(raw_status or "UNKNOWN").strip().upper().replace(" ", "_")
        if status in cls._FILLED:
            return "FILLED"
        if status in cls._REJECTED:
            return "REJECTED"
        if status in cls._CANCELLED:
            return "CANCELLED"
        if status in {"PARTIAL", "PARTIALLY_FILLED", "PARTIALLY_EXECUTED"}:
            return "PARTIAL"
        return "PENDING"

    @staticmethod
    def _int_qty(value: Any, default: int = 0) -> int:
        try:
            number = float(value)
            if isinstance(value, bool) or not number.is_integer() or number < 0:
                return default
            return int(number)
        except (TypeError, ValueError, OverflowError):
            return default

    async def _resolve_child(self, acknowledgement: Dict[str, Any], requested_qty: int, requested_price: float) -> Dict[str, Any]:
        """Resolve one submit into confirmed quantity, price and terminality."""
        broker_order_id = acknowledgement.get("order_id") or acknowledgement.get("broker_order_id")
        initial_status = self._status_class(acknowledgement.get("status"))
        status = initial_status
        latest: Dict[str, Any] = dict(acknowledgement)
        acknowledged_fill = self._int_qty(
            acknowledgement.get("filled_qty", acknowledgement.get("filled_quantity")),
            requested_qty if initial_status == "FILLED" and getattr(self.broker, "is_paper", False) else 0,
        )
        ack_price = float(
            acknowledgement.get("avg_fill_price")
            or acknowledgement.get("average_price")
            or acknowledgement.get("fill_price")
            or 0.0
        )

        async def poll_once() -> Dict[str, Any] | None:
            nonlocal status, latest
            if not broker_order_id or not hasattr(self.broker, "get_order_status"):
                return None
            try:
                latest = await self.broker.get_order_status(str(broker_order_id))
            except Exception as exc:
                latest = {"order_id": broker_order_id, "status": "ERROR", "reason": str(exc)}
                status = "PENDING"
                return latest
            status = self._status_class(latest.get("status"))
            return latest

        # Immediate, broker-confirmed fills (e.g. paper execution) need no poll.
        if initial_status not in {"FILLED", "REJECTED", "CANCELLED"} and broker_order_id:
            deadline = asyncio.get_running_loop().time() + self.status_timeout_sec
            while True:
                await poll_once()
                if status in {"FILLED", "REJECTED", "CANCELLED"}:
                    break
                if asyncio.get_running_loop().time() >= deadline:
                    break
                await asyncio.sleep(min(self.status_poll_interval_sec, max(0.0, deadline - asyncio.get_running_loop().time())))

        observed_fill = self._int_qty(
            latest.get("filled_quantity", latest.get("filled_qty")),
            acknowledged_fill,
        )
        avg_price = float(
            latest.get("average_price")
            or latest.get("avg_fill_price")
            or (ack_price if initial_status == "FILLED" else 0.0)
            or 0.0
        )

        # A partial/open order is cancelled at timeout; the cancellation itself
        # is not considered final until a follow-up status confirms it.
        if status not in {"FILLED", "REJECTED", "CANCELLED"} and broker_order_id:
            cancel_error = None
            try:
                cancel_ok = bool(await self.broker.cancel_order(str(broker_order_id)))
            except Exception as exc:
                cancel_ok = False
                cancel_error = str(exc)
            if cancel_ok:
                deadline = asyncio.get_running_loop().time() + self.cancel_confirm_timeout_sec
                while True:
                    await poll_once()
                    if status in {"FILLED", "REJECTED", "CANCELLED"}:
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        break
                    await asyncio.sleep(min(self.status_poll_interval_sec, max(0.0, deadline - asyncio.get_running_loop().time())))
            if cancel_error:
                latest["cancel_error"] = cancel_error

            next_qty = self._int_qty(latest.get("filled_quantity", latest.get("filled_qty")), observed_fill)
            if next_qty < observed_fill:
                status = "PENDING"
                latest = {"average_price": avg_price, "reason": "Broker cumulative quantity regressed"}
            else:
                observed_fill = next_qty
            avg_price = float(
                latest.get("average_price")
                or latest.get("avg_fill_price")
                or (ack_price if initial_status == "FILLED" else 0.0)
                or 0.0
            )

        # Without an average execution price a positive quantity cannot safely
        # be booked or valued. Preserve the unresolved broker ID for reconciliation.
        if observed_fill > requested_qty or (status == "FILLED" and observed_fill != requested_qty):
            status = "PENDING"
            latest["reason"] = "Inconsistent broker fill quantity"
            if observed_fill > requested_qty:
                observed_fill = 0
        price_verified = observed_fill == 0 or (math.isfinite(avg_price) and avg_price > 0)
        lifecycle = status
        if not price_verified:
            lifecycle = "PENDING"
        elif status in {"CANCELLED", "REJECTED"} and observed_fill > 0:
            lifecycle = "PARTIAL"
        elif status == "PARTIAL":
            lifecycle = "PARTIAL"

        terminal = lifecycle in {"FILLED", "REJECTED", "CANCELLED", "PARTIAL"} and (status in {"FILLED", "REJECTED", "CANCELLED"})
        if lifecycle == "PARTIAL" and observed_fill == requested_qty:
            lifecycle = "FILLED"

        return {
            "order_id": str(broker_order_id) if broker_order_id else None,
            "status": lifecycle if terminal else "PENDING",
            "broker_status": str(latest.get("status") or acknowledgement.get("status") or "UNKNOWN"),
            "requested_qty": requested_qty,
            "filled_qty": observed_fill,
            "avg_fill_price": round(avg_price, 4) if price_verified else 0.0,
            "terminal": terminal,
            "reason": latest.get("reason") or latest.get("status_message") or acknowledgement.get("reason"),
            "commission": float(latest.get("commission") or acknowledgement.get("commission") or 0.0),
            "dp_charge": float(latest.get("dp_charge") or acknowledgement.get("dp_charge") or 0.0),
            "slippage": float(latest.get("slippage") or acknowledgement.get("slippage") or 0.0),
            "realized_pnl": float(latest.get("realized_pnl") or acknowledgement.get("realized_pnl") or 0.0),
        }

    async def execute_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        order_type: str = "LIMIT",
        tag: Optional[str] = None,
        product: Optional[str] = None,
        slice_delay_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Submit and track child orders; return only broker-confirmed fills."""
        if self.broker is None:
            raise RuntimeError("ExecutionAgent has no broker attached")

        self._ensure_orders_loaded()

        parent_id = f"EXE-{uuid.uuid4().hex[:10].upper()}"
        sym_u = str(symbol).strip().upper()
        dir_u = str(side).strip().upper()
        slices = self.plan_vwap_slices(qty)
        is_live_broker = not bool(getattr(self.broker, "is_paper", False))
        if slices and is_live_broker and self._persistent_state_enabled():
            cash_ledger = self._get_state_store().get_cash_ledger()
            if not cash_ledger.get("initialized"):
                rec = {
                    "execution_id": parent_id,
                    "symbol": sym_u,
                    "side": dir_u,
                    "requested_qty": int(max(0, float(qty))),
                    "filled_qty": 0,
                    "status": "REJECTED",
                    "reason": "LIVE_CASH_LEDGER_NOT_INITIALIZED",
                    "child_orders": [],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                self.orders[parent_id] = rec
                self._persist_execution(rec)
                return rec
        if not slices:
            rec = {
                "execution_id": parent_id, "symbol": sym_u, "side": dir_u,
                "requested_qty": 0, "filled_qty": 0, "status": "REJECTED",
                "reason": "Quantity must be a positive whole number", "child_orders": [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self.orders[parent_id] = rec
            self._persist_execution(rec)
            _ingestion_mod.kafka_queue.publish("orders", sym_u, rec)
            return rec

        state = {
            "execution_id": parent_id,
            "symbol": sym_u,
            "side": dir_u,
            "order_type": order_type,
            "requested_qty": int(sum(slices)),
            "filled_qty": 0,
            "vwap_slices": len(slices),
            "execution_algo": "VWAP_SLICED" if len(slices) > 1 else "SINGLE_LIMIT",
            "status": "SUBMISSION_IN_PROGRESS",
            "expected_price": float(price),
            "avg_fill_price": 0.0,
            "notional": 0.0,
            "total_commission": 0.0,
            "total_dp_charge": 0.0,
            "total_slippage": 0.0,
            "realized_pnl": 0.0,
            "child_orders": [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.orders[parent_id] = state
        # Durable intent precedes any network call. A restart between this write
        # and the broker acknowledgement is treated as unresolved, never retried.
        self._persist_execution(state)
        _ingestion_mod.kafka_queue.publish("orders", sym_u, {"execution_id": parent_id, "status": "PLACED", "symbol": sym_u, "qty": state["requested_qty"]})

        delay = self.default_slice_delay_sec if slice_delay_sec is None else max(0.0, float(slice_delay_sec))
        total_notional = 0.0
        unresolved = False
        for idx, chunk_qty in enumerate(slices):
            if idx > 0 and delay > 0:
                await asyncio.sleep(delay)
            child_slot = {
                "order_id": None,
                "status": "PENDING",
                "broker_status": "SUBMISSION_STARTED",
                "requested_qty": chunk_qty,
                "filled_qty": 0,
                "avg_fill_price": 0.0,
                "terminal": False,
                "reason": "Submission started; reconcile broker state after restart",
            }
            state["child_orders"].append(child_slot)
            self._persist_execution(state)
            try:
                acknowledgement = await self.broker.place_order(
                    ticker=sym_u,
                    direction=dir_u,
                    quantity=chunk_qty,
                    order_type=order_type,
                    price=price,
                    tag=tag,
                    product=product,
                )
            except Exception as exc:
                acknowledgement = {"status": "SUBMISSION_UNKNOWN", "reason": str(exc)}

            child = await self._resolve_child(dict(acknowledgement or {}), chunk_qty, float(price))
            try:
                self._persist_cash_fill(state, child)
            except Exception as exc:
                child["cash_ledger_error"] = str(exc)
                state["cash_ledger_error"] = str(exc)
                state["reason"] = "Confirmed fill could not be durably booked; live trading halted for reconciliation"
                try:
                    store = self._get_state_store()
                    store.set_kill_switch(
                        True,
                        reason="Live fill could not be written to the durable cash ledger: " + str(exc),
                        changed_by="execution_agent",
                    )
                except Exception:
                    logger.critical("Could not persist emergency kill switch after cash-ledger failure")
                try:
                    from core.config import get_settings

                    object.__setattr__(get_settings(), "emergency_kill_switch_active", True)
                except Exception:
                    logger.critical("Could not activate in-process emergency kill switch after cash-ledger failure")
            state["child_orders"][-1] = child
            fill_qty = int(child["filled_qty"])
            if fill_qty > 0 and child["avg_fill_price"] > 0:
                total_notional += child["avg_fill_price"] * fill_qty
                state["filled_qty"] += fill_qty
                state["notional"] = round(total_notional, 4)
                state["avg_fill_price"] = round(total_notional / state["filled_qty"], 4)
                for key, child_key in (("total_commission", "commission"), ("total_dp_charge", "dp_charge"), ("total_slippage", "slippage"), ("realized_pnl", "realized_pnl")):
                    state[key] = round(float(state[key]) + float(child[child_key]), 2)
            self._persist_execution(state)

            if not child["terminal"]:
                unresolved = True
                state["reason"] = child.get("reason") or "Broker order state unresolved; no replacement submitted"
                break
            if child["status"] in {"REJECTED", "CANCELLED", "PARTIAL"}:
                if child.get("reason"):
                    state["reason"] = child["reason"]
                break

        if unresolved:
            state["status"] = "PARTIAL_PENDING" if state["filled_qty"] > 0 else "PENDING"
        elif state["filled_qty"] >= state["requested_qty"]:
            state["status"] = "FILLED"
        elif state["filled_qty"] > 0:
            state["status"] = "PARTIAL"
        elif state["child_orders"] and state["child_orders"][-1]["status"] == "CANCELLED":
            state["status"] = "CANCELLED"
        elif not state.get("reason"):
            state["status"] = "REJECTED"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        self._persist_execution(state)
        _ingestion_mod.kafka_queue.publish("orders", sym_u, {
            "execution_id": parent_id,
            "symbol": sym_u,
            "side": dir_u,
            "status": state["status"],
            "filled_qty": state["filled_qty"],
            "avg_fill_price": state["avg_fill_price"],
            "execution_algo": state["execution_algo"],
        })
        return state

    async def reconcile_pending_orders(self, broker: Any | None = None) -> Dict[str, Any]:
        """Refresh persisted non-terminal broker orders after startup without resubmitting."""
        self._ensure_orders_loaded()
        active_broker = broker or self.broker
        if active_broker is None or not hasattr(active_broker, "get_order_status"):
            return {"checked": 0, "resolved": 0, "unresolved": 0}

        checked = resolved = 0
        for execution in list(self.orders.values()):
            changed = False
            for child in execution.get("child_orders", []):
                order_id = child.get("order_id")
                if child.get("terminal") or not order_id:
                    continue
                checked += 1
                try:
                    status_payload = await active_broker.get_order_status(str(order_id))
                except Exception as exc:
                    child["last_reconcile_error"] = str(exc)
                    changed = True
                    continue
                broker_status = str(status_payload.get("status") or "UNKNOWN")
                status = self._status_class(broker_status)
                fill_qty = self._int_qty(status_payload.get("filled_quantity", status_payload.get("filled_qty")))
                requested = int(child.get("requested_qty") or 0)
                try:
                    avg_price = float(status_payload.get("average_price") or status_payload.get("avg_fill_price") or 0.0)
                except (TypeError, ValueError):
                    avg_price = 0.0
                if (fill_qty < int(child.get("filled_qty") or 0) or fill_qty > requested
                        or (status == "FILLED" and fill_qty != requested)
                        or (fill_qty and (not math.isfinite(avg_price) or avg_price <= 0))):
                    child["reason"] = "Inconsistent cumulative fill, retaining prior evidence"
                    changed = True
                    continue
                for field in ("commission", "dp_charge"):
                    if status_payload.get(field) is not None:
                        child[field] = status_payload[field]
                child.update({
                    "broker_status": broker_status,
                    "filled_qty": fill_qty,
                    "avg_fill_price": round(avg_price, 4),
                    "reason": status_payload.get("reason") or status_payload.get("status_message") or child.get("reason"),
                })
                if status in {"FILLED", "REJECTED", "CANCELLED"} or fill_qty > 0:
                    child["status"] = "PARTIAL" if fill_qty > 0 and status != "FILLED" else status
                    child["terminal"] = status in {"FILLED", "CANCELLED", "REJECTED"}
                    try:
                        self._persist_cash_fill(execution, child)
                    except Exception as exc:
                        child["cash_ledger_error"] = str(exc)
                        execution["cash_ledger_error"] = str(exc)
                        execution["reason"] = "Recovered fill could not be durably booked; live trading halted"
                        try:
                            self._get_state_store().set_kill_switch(
                                True,
                                reason="Recovered live fill could not be written to the cash ledger: " + str(exc),
                                changed_by="execution_agent_recovery",
                            )
                        except Exception:
                            logger.critical("Could not persist emergency kill switch after recovered cash-ledger failure")
                        try:
                            from core.config import get_settings

                            object.__setattr__(get_settings(), "emergency_kill_switch_active", True)
                        except Exception:
                            logger.critical("Could not activate in-process kill switch after recovered ledger failure")
                    resolved += int(child["terminal"])
                changed = True

            if changed:
                children = execution.get("child_orders", [])
                execution["filled_qty"] = sum(self._int_qty(c.get("filled_qty")) for c in children)
                notional = sum(
                    self._int_qty(c.get("filled_qty")) * float(c.get("avg_fill_price") or 0.0)
                    for c in children
                )
                execution["notional"] = round(notional, 4)
                execution["avg_fill_price"] = (
                    round(notional / execution["filled_qty"], 4) if execution["filled_qty"] else 0.0
                )
                if any(not c.get("terminal") for c in children):
                    execution["status"] = "PARTIAL_PENDING" if execution["filled_qty"] else "PENDING"
                elif execution["filled_qty"] >= int(execution.get("requested_qty") or 0):
                    execution["status"] = "FILLED"
                elif execution["filled_qty"] > 0:
                    execution["status"] = "PARTIAL"
                elif children and str(children[-1].get("status")).upper() == "CANCELLED":
                    execution["status"] = "CANCELLED"
                else:
                    execution["status"] = "REJECTED"
                execution["reconciled_at"] = datetime.now(timezone.utc).isoformat()
                self._persist_execution(execution)

        unresolved = sum(
            1
            for execution in self.orders.values()
            for child in execution.get("child_orders", [])
            if not child.get("terminal")
        )
        return {"checked": checked, "resolved": resolved, "unresolved": unresolved}

    def get_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        self._ensure_orders_loaded()
        return list(self.orders.values())[-max(1, int(limit)) :][::-1]

    def get_unresolved_executions(self) -> List[Dict[str, Any]]:
        self._ensure_orders_loaded()
        return [
            execution
            for execution in self.orders.values()
            if str(execution.get("status") or "").upper() == "SUBMISSION_IN_PROGRESS"
            or any(not child.get("terminal") for child in execution.get("child_orders", []))
        ]


execution_agent = ExecutionAgent()
