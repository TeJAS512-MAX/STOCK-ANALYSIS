from __future__ import annotations

import pytest

from trading.execution_agent import ExecutionAgent


class ConfirmingBroker:
    is_paper = False

    def __init__(self, states, *, cancel_result=True):
        self.states = list(states)
        self.cancel_result = cancel_result
        self.cancelled = []

    async def place_order(self, **kwargs):
        return {"order_id": "UPX-1", "status": "EXCHANGE_PENDING"}

    async def get_order_status(self, order_id):
        if len(self.states) > 1:
            return self.states.pop(0)
        return self.states[0]

    async def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return self.cancel_result


@pytest.mark.asyncio
async def test_exchange_ack_is_not_a_fill_and_confirmed_fill_uses_broker_values():
    broker = ConfirmingBroker([
        {"order_id": "UPX-1", "status": "complete", "filled_quantity": 3, "average_price": 101.25},
    ])
    agent = ExecutionAgent(broker, status_timeout_sec=0.01, cancel_confirm_timeout_sec=0.01)

    result = await agent.execute_order(symbol="ABC", side="BUY", qty=3, price=100.0)

    assert result["status"] == "FILLED"
    assert result["filled_qty"] == 3
    assert result["avg_fill_price"] == 101.25
    assert broker.cancelled == []


@pytest.mark.asyncio
async def test_timeout_cancels_and_books_only_confirmed_partial_quantity():
    broker = ConfirmingBroker([
        {"order_id": "UPX-1", "status": "open", "filled_quantity": 1, "average_price": 99.5},
        {"order_id": "UPX-1", "status": "cancelled", "filled_quantity": 1, "average_price": 99.5},
    ])
    agent = ExecutionAgent(broker, status_timeout_sec=0.0, cancel_confirm_timeout_sec=0.01)

    result = await agent.execute_order(symbol="ABC", side="BUY", qty=3, price=100.0)

    assert broker.cancelled == ["UPX-1"]
    assert result["status"] == "PARTIAL"
    assert result["filled_qty"] == 1
    assert result["avg_fill_price"] == 99.5


@pytest.mark.asyncio
async def test_unknown_order_state_stays_pending_and_is_never_replaced():
    broker = ConfirmingBroker(
        [{"order_id": "UPX-1", "status": "open", "filled_quantity": 0, "average_price": 0}],
        cancel_result=False,
    )
    agent = ExecutionAgent(broker, status_timeout_sec=0.0, cancel_confirm_timeout_sec=0.0)

    result = await agent.execute_order(symbol="ABC", side="BUY", qty=3, price=100.0)

    assert result["status"] == "PENDING"
    assert result["filled_qty"] == 0
    assert result["child_orders"][0]["order_id"] == "UPX-1"
    assert broker.cancelled == ["UPX-1"]


def test_ledger_records_only_filled_exit_quantity(tmp_path):
    from intelligence.swing.ledger import (
        record_swing_paper_tranche_to,
        resolve_swing_paper_tranche_in,
    )

    ledger_path = tmp_path / "swing_ledger.json"
    tranche = record_swing_paper_tranche_to(
        ledger_path,
        [{"symbol": "ABC", "last_close": 100.0, "suggested_qty": 10, "suggested_budget_inr": 1000.0}],
        "2026-12-01",
        10000.0,
    )
    tid = tranche["tranche_id"]

    partial = resolve_swing_paper_tranche_in(
        ledger_path,
        tid,
        {"ABC": 110.0},
        cost_fn=lambda _buy, _sell: {"total_cost_inr": 0.0},
        realized_pnls={"ABC": 40.0},
        exit_quantities={"ABC": 4},
    )
    assert partial["positions"][0]["suggested_qty"] == 6
    assert partial["positions"][0]["closed_qty"] == 4
    assert partial["positions"][0]["result"] is None
    assert partial["status"] == "open"

    final = resolve_swing_paper_tranche_in(
        ledger_path,
        tid,
        {"ABC": 110.0},
        cost_fn=lambda _buy, _sell: {"total_cost_inr": 0.0},
        realized_pnls={"ABC": 60.0},
        exit_quantities={"ABC": 6},
    )
    assert final["positions"][0]["suggested_qty"] == 0
    assert final["positions"][0]["realized_pnl_inr"] == 100.0
    assert final["positions"][0]["result"] == "win"
    assert final["status"] == "resolved"


@pytest.mark.asyncio
async def test_live_reconciliation_matches_positions_but_fails_closed_on_untracked_order(monkeypatch):
    from intelligence import swing_alpha
    from trading.bot_engine import AITradingEngine
    from trading.execution_agent import execution_agent

    monkeypatch.setattr(
        swing_alpha,
        "_load_ledger",
        lambda: {
            "tranches": [{
                "status": "open",
                "positions": [{"symbol": "ABC", "suggested_qty": 2, "result": None}],
            }],
        },
    )
    original_orders = execution_agent.orders
    execution_agent.orders = {}

    class SnapshotBroker:
        async def get_reconciliation_snapshot(self):
            return {
                "account": {"cash": 1000.0, "total_equity": 1200.0},
                "positions": [{"symbol": "ABC", "quantity": 1}],
                "holdings": [{"symbol": "ABC", "quantity": 1}],
                "orders": [{"id": "UPX-UNTRACKED", "status": "open"}],
                "captured_at": "2026-12-01T09:00:00+00:00",
            }

    try:
        result = await AITradingEngine()._reconcile_live_account(SnapshotBroker())
    finally:
        execution_agent.orders = original_orders

    assert result["positions"]["status"] == "matched"
    assert result["funds"]["status"] == "uncompared"
    assert result["status"] == "mismatch"
    assert result["orders"]["differences"]["untracked_broker_open"] == ["UPX-UNTRACKED"]
