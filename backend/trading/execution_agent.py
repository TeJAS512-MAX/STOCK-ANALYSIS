"""
trading/execution_agent.py — VWAP Slicing Execution Agent & Order Lifecycle Tracker
===================================================================================
Wraps order dispatch with:
1. Full lifecycle tracking: PLACED -> PARTIAL -> FILLED / REJECTED
2. Automatic VWAP slicing for large quantities (`qty > 500`, chunked in blocks
   of up to `qty // slices` with configurable inter-slice delay — zero sleep
   blocking during fast/paper tests when `slice_delay_sec=0`).
3. Publishes every order transition to `KafkaReadyQueue("orders")` cleanly.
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
    """Manages order lifecycle states and VWAP slice scheduling over a BrokerProvider."""

    def __init__(self, broker: Any = None, *, default_slice_delay_sec: float = 0.0) -> None:
        self.broker = broker
        self.default_slice_delay_sec = max(0.0, float(default_slice_delay_sec))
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
        """Dispatch an order (VWAP-slicing if qty > 500) and record lifecycle state transitions."""
        if self.broker is None:
            raise RuntimeError("ExecutionAgent has no broker attached")

        parent_id = f"EXE-{uuid.uuid4().hex[:10].upper()}"
        sym_u = str(symbol).strip().upper()
        dir_u = str(side).strip().upper()
        slices = self.plan_vwap_slices(qty)
        if not slices:
            rec = {
                "execution_id": parent_id,
                "symbol": sym_u,
                "side": dir_u,
                "requested_qty": qty,
                "filled_qty": 0,
                "status": "REJECTED",
                "reason": "Quantity must be positive",
                "slices": [],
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
        for idx, chunk_qty in enumerate(slices):
            if idx > 0 and delay > 0:
                await asyncio.sleep(delay)
            res = await self.broker.place_order(
                ticker=sym_u,
                direction=dir_u,
                quantity=chunk_qty,
                order_type=order_type,
                price=price,
                tag=tag,
                product=product,
            )
            status_child = str(res.get("status") or "REJECTED").upper()
            if status_child in ("FILLED", "COMPLETE", "EXCHANGE_PENDING"):
                fill_px = float(res.get("fill_price") or price)
                state["filled_qty"] += int(chunk_qty)
                total_notional += fill_px * chunk_qty
                state["avg_fill_price"] = round(total_notional / max(1, state["filled_qty"]), 4)
                state["total_commission"] = round(state["total_commission"] + float(res.get("commission") or 0.0), 2)
                state["total_dp_charge"] = round(state["total_dp_charge"] + float(res.get("dp_charge") or 0.0), 2)
                state["total_slippage"] = round(state["total_slippage"] + float(res.get("slippage") or 0.0), 2)
                state["realized_pnl"] = round(state["realized_pnl"] + float(res.get("realized_pnl") or 0.0), 2)
                state["child_orders"].append(res)
                state["status"] = "PARTIAL" if state["filled_qty"] < state["requested_qty"] else "FILLED"
            else:
                state["child_orders"].append(res)
                state["status"] = "PARTIAL" if state["filled_qty"] > 0 else "REJECTED"
                state["reason"] = res.get("rejection_reason") or res.get("reason") or "Broker rejected order chunk"
                break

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
