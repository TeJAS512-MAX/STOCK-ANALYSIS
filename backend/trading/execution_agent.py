"""Order lifecycle manager for broker submissions and confirmed fills.

An exchange acknowledgement is not a fill. This module resolves broker order
states before reporting executed quantity and never resubmits an order whose
final state is unknown.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional
import uuid

import services.ingestion as _ingestion_mod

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
    ) -> None:
        self.broker = broker
        self.default_slice_delay_sec = max(0.0, float(default_slice_delay_sec))
        self.status_poll_interval_sec = max(0.01, float(status_poll_interval_sec))
        self.status_timeout_sec = max(0.0, float(status_timeout_sec))
        self.cancel_confirm_timeout_sec = max(0.0, float(cancel_confirm_timeout_sec))
        self.orders: dict[str, dict[str, Any]] = {}

    def attach_broker(self, broker: Any) -> None:
        self.broker = broker

    @staticmethod
    def plan_vwap_slices(quantity: float, *, max_chunk: int = 500) -> list[int]:
        qty_i = int(round(float(quantity)))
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
            return max(0, int(float(value)))
        except (TypeError, ValueError):
            return default

    async def _resolve_child(self, acknowledgement: Dict[str, Any], requested_qty: int, requested_price: float) -> Dict[str, Any]:
        """Resolve one submit into confirmed quantity, price and terminality."""
        broker_order_id = acknowledgement.get("order_id") or acknowledgement.get("broker_order_id")
        initial_status = self._status_class(acknowledgement.get("status"))
        status = initial_status
        latest: Dict[str, Any] = dict(acknowledgement)
        acknowledged_fill = self._int_qty(
            acknowledgement.get("filled_qty", acknowledgement.get("filled_quantity")),
            requested_qty if initial_status == "FILLED" else 0,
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
        if status == "FILLED" and observed_fill <= 0:
            observed_fill = requested_qty
        observed_fill = min(requested_qty, observed_fill)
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

            observed_fill = min(
                requested_qty,
                self._int_qty(latest.get("filled_quantity", latest.get("filled_qty")), observed_fill),
            )
            avg_price = float(
                latest.get("average_price")
                or latest.get("avg_fill_price")
                or (ack_price if initial_status == "FILLED" else 0.0)
                or 0.0
            )

        # Without an average execution price a positive quantity cannot safely
        # be booked or valued. Preserve the unresolved broker ID for reconciliation.
        price_verified = observed_fill == 0 or avg_price > 0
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

        parent_id = f"EXE-{uuid.uuid4().hex[:10].upper()}"
        sym_u = str(symbol).strip().upper()
        dir_u = str(side).strip().upper()
        slices = self.plan_vwap_slices(qty)
        if not slices:
            rec = {
                "execution_id": parent_id, "symbol": sym_u, "side": dir_u,
                "requested_qty": qty, "filled_qty": 0, "status": "REJECTED",
                "reason": "Quantity must be positive", "child_orders": [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self.orders[parent_id] = rec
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
            "status": "PLACED",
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
        _ingestion_mod.kafka_queue.publish("orders", sym_u, {"execution_id": parent_id, "status": "PLACED", "symbol": sym_u, "qty": state["requested_qty"]})

        delay = self.default_slice_delay_sec if slice_delay_sec is None else max(0.0, float(slice_delay_sec))
        total_notional = 0.0
        unresolved = False
        for idx, chunk_qty in enumerate(slices):
            if idx > 0 and delay > 0:
                await asyncio.sleep(delay)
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
            state["child_orders"].append(child)
            fill_qty = int(child["filled_qty"])
            if fill_qty > 0 and child["avg_fill_price"] > 0:
                total_notional += child["avg_fill_price"] * fill_qty
                state["filled_qty"] += fill_qty
                state["notional"] = round(total_notional, 4)
                state["avg_fill_price"] = round(total_notional / state["filled_qty"], 4)
                for key, child_key in (("total_commission", "commission"), ("total_dp_charge", "dp_charge"), ("total_slippage", "slippage"), ("realized_pnl", "realized_pnl")):
                    state[key] = round(float(state[key]) + float(child[child_key]), 2)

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

    def get_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        return list(self.orders.values())[-max(1, int(limit)) :][::-1]


execution_agent = ExecutionAgent()
