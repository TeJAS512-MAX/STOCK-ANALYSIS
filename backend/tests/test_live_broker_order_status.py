"""Regression tests for list-shaped Upstox order-details responses."""
from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from trading.live_broker import LiveBroker


def _history():
    return [
        {
            "status": "open",
            "filled_quantity": 0,
            "average_price": 0.0,
            "pending_quantity": 5,
            "order_timestamp": "2026-12-20 09:15:01",
            "exchange_timestamp": "2026-12-20 09:15:02",
        },
        {
            "status": "open",
            "filled_quantity": 2,
            "average_price": 100.5,
            "pending_quantity": 3,
            "order_timestamp": "2026-12-20 09:15:01",
            "exchange_timestamp": "2026-12-20 09:15:04",
        },
        {
            "status": "complete",
            "filled_quantity": 5,
            "average_price": 100.8,
            "pending_quantity": 0,
            "order_timestamp": "2026-12-20 09:15:01",
            "exchange_timestamp": "2026-12-20 09:15:09",
        },
    ]


def test_latest_order_record_uses_newest_timestamp_even_if_list_is_unordered():
    rows = _history()

    latest = LiveBroker._latest_order_record([rows[2], rows[0], rows[1]])

    assert latest["status"] == "complete"
    assert latest["filled_quantity"] == 5
    assert latest["average_price"] == pytest.approx(100.8)


def test_latest_order_record_supports_sdk_like_objects():
    row = SimpleNamespace(
        status="rejected",
        filled_quantity=0,
        average_price=0.0,
        pending_quantity=0,
        status_message="RMS: margin",
        exchange_timestamp=None,
        order_timestamp="2026-12-20 09:15:01",
    )

    latest = LiveBroker._latest_order_record([row])

    assert latest["status"] == "rejected"
    assert latest["status_message"] == "RMS: margin"


def test_empty_order_details_are_normalized_to_empty_record():
    assert LiveBroker._latest_order_record([]) == {}
    assert LiveBroker._latest_order_record(None) == {}


@pytest.mark.asyncio
async def test_get_order_status_reads_latest_list_record(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/order/details"
        return httpx.Response(200, json={"status": "success", "data": _history()})

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "trading.live_broker.httpx.AsyncClient",
        lambda *args, **kwargs: real_client(
            *args,
            transport=transport,
            timeout=kwargs.get("timeout", 8.0),
        ),
    )

    broker = LiveBroker.__new__(LiveBroker)
    broker._upstox_access_token = "test-token"
    broker._rest_headers = lambda: {"Authorization": "Bearer test-token"}

    result = await broker.get_order_status("UPX-1")

    assert result["order_id"] == "UPX-1"
    assert result["status"] == "complete"
    assert result["filled_quantity"] == 5
    assert result["average_price"] == pytest.approx(100.8)


@pytest.mark.asyncio
async def test_live_order_is_blocked_and_alerted_when_access_token_is_expiring(monkeypatch):
    from trading import live_broker as lb_mod

    payload = {
        "exp": int((datetime.now(timezone.utc) + timedelta(minutes=5)).timestamp()),
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii").rstrip("=")
    safe_settings = SimpleNamespace(live_trading_enabled=True, emergency_kill_switch_active=False)
    monkeypatch.setattr(lb_mod, "get_settings", lambda: safe_settings)
    monkeypatch.setattr(lb_mod, "settings", safe_settings)

    broker = LiveBroker.__new__(LiveBroker)
    broker._upstox_access_token = f"header.{encoded}.signature"

    result = await broker.place_order(
        ticker="NSE_EQ|INE002A01018",
        direction="BUY",
        quantity=1,
        order_type="LIMIT",
        price=100.0,
    )

    assert result["status"] == "REJECTED"
    assert result["reason"] == "UPSTOX_ACCESS_TOKEN_EXPIRING_SOON"


@pytest.mark.asyncio
async def test_live_order_is_blocked_until_cash_ledger_is_initialized(monkeypatch):
    from trading import live_broker as lb_mod

    safe_settings = SimpleNamespace(live_trading_enabled=True, emergency_kill_switch_active=False)
    monkeypatch.setattr(lb_mod, "get_settings", lambda: safe_settings)
    monkeypatch.setattr(lb_mod, "settings", safe_settings)

    broker = LiveBroker.__new__(LiveBroker)
    broker._upstox_access_token = "test-token-with-unknown-expiry"

    result = await broker.place_order(
        ticker="NSE_EQ|INE002A01018",
        direction="BUY",
        quantity=1,
        order_type="LIMIT",
        price=100.0,
    )

    assert result["status"] == "REJECTED"
    assert result["reason"] == "LIVE_CASH_LEDGER_NOT_INITIALIZED"
