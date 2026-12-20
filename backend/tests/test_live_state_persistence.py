from __future__ import annotations

import pytest

from trading.execution_agent import ExecutionAgent
from trading.live_state import LiveSafetyStore


def test_live_state_store_persists_kill_switch_orders_and_cash(tmp_path):
    path = tmp_path / "live-safety.sqlite3"
    store = LiveSafetyStore(path)
    store.set_kill_switch(True, reason="test trigger", changed_by="test")
    store.save_execution({"execution_id": "EXE-1", "status": "PENDING", "child_orders": []})
    store.set_cash_baseline(10_000.0, operator="test", reason="verified fixture baseline")
    store.record_cash_fill(
        execution_id="EXE-1",
        broker_order_id="UPX-1",
        symbol="ABC",
        side="BUY",
        quantity=2,
        price_inr=100.0,
        fees_inr=1.5,
    )

    reopened = LiveSafetyStore(path)

    assert reopened.get_kill_switch()["active"] is True
    assert reopened.load_executions()["EXE-1"]["status"] == "PENDING"
    cash = reopened.get_cash_ledger()
    assert cash["initialized"] is True
    assert cash["expected_cash_inr"] == pytest.approx(9798.5)
    duplicate = reopened.record_cash_fill(
        execution_id="EXE-1",
        broker_order_id="UPX-1",
        symbol="ABC",
        side="BUY",
        quantity=2,
        price_inr=100.0,
        fees_inr=1.5,
    )
    assert duplicate["fill_recorded"] is False
    assert duplicate["expected_cash_inr"] == pytest.approx(9798.5)


def test_runtime_store_uses_configured_persistent_path(tmp_path, monkeypatch):
    from trading import live_state

    path = tmp_path / "mounted-volume" / "live-safety.sqlite3"
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("LIVE_SAFETY_DB_PATH", str(path))

    store = live_state.get_live_safety_store()
    store.set_kill_switch(True, reason="container persistence test", changed_by="test")

    assert store.path == path
    assert path.is_file()


@pytest.mark.asyncio
async def test_execution_agent_persists_unknown_submission_before_restart(tmp_path):
    store = LiveSafetyStore(tmp_path / "live-safety.sqlite3")
    store.set_cash_baseline(10_000.0, operator="test", reason="verified fixture baseline")

    class UnknownBroker:
        is_paper = False

        async def place_order(self, **kwargs):
            return {"status": "SUBMISSION_UNKNOWN", "reason": "simulated ambiguous response"}

    agent = ExecutionAgent(UnknownBroker(), state_store=store)
    result = await agent.execute_order(symbol="ABC", side="BUY", qty=2, price=100.0)

    restored = ExecutionAgent(state_store=store)
    history = restored.get_history()

    assert result["status"] == "PENDING"
    assert history[0]["execution_id"] == result["execution_id"]
    assert history[0]["child_orders"][0]["order_id"] is None
    assert history[0]["child_orders"][0]["terminal"] is False


@pytest.mark.asyncio
async def test_recovered_terminal_fill_updates_cash_ledger_once(tmp_path):
    store = LiveSafetyStore(tmp_path / "live-safety.sqlite3")
    store.set_cash_baseline(10_000.0, operator="test", reason="verified fixture baseline")

    class FilledBroker:
        is_paper = False

        async def get_order_status(self, order_id):
            return {
                "order_id": order_id,
                "status": "complete",
                "filled_quantity": 2,
                "average_price": 100.0,
            }

    store.save_execution({
        "execution_id": "EXE-2",
        "symbol": "ABC",
        "side": "BUY",
        "requested_qty": 2,
        "filled_qty": 0,
        "status": "PENDING",
        "child_orders": [{
            "order_id": "UPX-2",
            "requested_qty": 2,
            "filled_qty": 0,
            "terminal": False,
            "status": "PENDING",
        }],
    })
    agent = ExecutionAgent(FilledBroker(), state_store=store)

    first = await agent.reconcile_pending_orders()
    second = await agent.reconcile_pending_orders()

    assert first["resolved"] == 1
    assert second["resolved"] == 0
    assert store.get_cash_ledger()["expected_cash_inr"] == pytest.approx(9800.0)
    assert store.get_cash_ledger()["fill_count"] == 1


@pytest.mark.asyncio
async def test_cash_ledger_seed_is_operator_confirmed_and_read_only(monkeypatch, tmp_path):
    from api.routes import bot as bot_routes
    from trading import live_state

    store = LiveSafetyStore(tmp_path / "live-safety.sqlite3")
    monkeypatch.setattr(live_state, "get_live_safety_store", lambda: store)

    class ReadOnlyBroker:
        is_paper = False

        async def get_account(self):
            return {"status": "UPSTOX_CONNECTED", "cash": 12500.0, "total_equity": 12500.0}

        async def get_orders(self):
            return []

    monkeypatch.setattr(bot_routes.engine, "broker", ReadOnlyBroker())
    payload = bot_routes.LiveCashLedgerSeedRequest(
        confirmed=True,
        reason="verified balance in Upstox app",
    )

    result = await bot_routes.seed_live_cash_ledger(payload, principal={"sub": "test-admin"})

    assert result["status"] == "seeded"
    assert result["live_trading_enabled"] is False
    assert result["ledger"]["expected_cash_inr"] == pytest.approx(12500.0)
