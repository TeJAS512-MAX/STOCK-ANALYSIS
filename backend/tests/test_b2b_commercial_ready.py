"""
tests/test_b2b_commercial_ready.py — Commercial readiness integration tests.

Covers:
  1. INSTRUMENT_KEYS expansion (66 stocks) and SYMBOL_SECTORS parity
  2. B2B auth: api_auth_enabled=False → open; api_auth_enabled=True → 401/403/200
  3. /api/v1/auth/token endpoint: invalid key → 401; valid key → JWT
  4. Prospective swing paper ledger: record → resolve → aggregate stats
  5. Swing AI schema version bump (v3) and 28-orthogonal feature columns
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from services.quote_validation import prior_weekday
from fastapi.testclient import TestClient


# ── 1. INSTRUMENT_KEYS & SYMBOL_SECTORS Parity ───────────────────────────────

def test_instrument_keys_has_66_or_more_stocks():
    from services.providers.upstox_market_data import INSTRUMENT_KEYS
    assert len(INSTRUMENT_KEYS) >= 66, f"Expected >=66 instrument keys, got {len(INSTRUMENT_KEYS)}"


def test_instrument_keys_has_eternal_and_zomato():
    """ETERNAL is the renamed ZOMATO ticker; both should be present for backwards compat."""
    from services.providers.upstox_market_data import INSTRUMENT_KEYS
    assert "ETERNAL" in INSTRUMENT_KEYS, "ETERNAL (renamed ZOMATO) must be present"
    assert "ZOMATO" in INSTRUMENT_KEYS, "ZOMATO kept for backwards compatibility"
    # Both point to the same ISIN
    assert INSTRUMENT_KEYS["ETERNAL"] == INSTRUMENT_KEYS["ZOMATO"] == "NSE_EQ|INE758T01015"


def test_instrument_keys_has_next50_stocks():
    from services.providers.upstox_market_data import INSTRUMENT_KEYS
    next50 = ["HAL", "SIEMENS", "ABB", "BHEL", "EICHERMOT", "BAJAJ-AUTO",
               "HEROMOTOCO", "TVSMOTOR", "DIVISLAB", "APOLLOHOSP", "TORNTPHARM",
               "LUPIN", "PERSISTENT", "COFORGE", "BRITANNIA", "GODREJCP",
               "DABUR", "VBL", "COLPAL", "CHOLAFIN", "SHRIRAMFIN", "BANKBARODA",
               "PNB", "INDIGO", "DLF", "PIDILITIND", "HAVELLS", "TATAPOWER", "GAIL"]
    missing = [s for s in next50 if s not in INSTRUMENT_KEYS]
    assert not missing, f"Missing Next-50 instrument keys: {missing}"


def test_instrument_keys_all_valid_format():
    from services.providers.upstox_market_data import INSTRUMENT_KEYS
    for sym, key in INSTRUMENT_KEYS.items():
        assert key.startswith("NSE_EQ|INE"), f"{sym} has invalid key format: {key}"


def test_symbol_sectors_covers_all_instrument_keys():
    from services.providers.upstox_market_data import INSTRUMENT_KEYS
    from trading.bot_engine import SYMBOL_SECTORS
    # Every instrument key symbol should have a sector mapping
    missing = [s for s in INSTRUMENT_KEYS if s not in SYMBOL_SECTORS and s != "ZOMATO"]
    assert not missing, f"SYMBOL_SECTORS missing sectors for: {missing}"


# ── 2. Swing AI Schema & Feature Columns ─────────────────────────────────────

def test_swing_schema_version_is_9():
    from intelligence.swing_alpha import SWING_SCHEMA_VERSION
    assert SWING_SCHEMA_VERSION == 9, f"Expected SWING_SCHEMA_VERSION=9, got {SWING_SCHEMA_VERSION}"


def test_swing_feature_columns_no_collinear_excess():
    from intelligence.swing_alpha import SWING_FEATURE_COLUMNS
    collinear = [c for c in SWING_FEATURE_COLUMNS if c.startswith("excess_")]
    assert not collinear, f"Collinear excess_* features must be removed: {collinear}"


def test_swing_feature_columns_has_33_features():
    from intelligence.swing_alpha import SWING_FEATURE_COLUMNS
    assert len(SWING_FEATURE_COLUMNS) == 33, f"Expected 33 orthogonal features, got {len(SWING_FEATURE_COLUMNS)}"


# ── 3. B2B Auth: Open in Dev, Enforced in Prod ───────────────────────────────

@pytest.fixture()
def open_client() -> Generator:
    """Standard test client — api_auth_enabled=False (default dev mode)."""
    from main import app
    with TestClient(app) as c:
        yield c


def test_signals_open_when_auth_disabled(open_client):
    """With api_auth_enabled=False, /api/v1/signals is open (no auth header needed)."""
    resp = open_client.get("/api/v1/signals")
    assert resp.status_code in (200, 500), f"Expected open access, got {resp.status_code}: {resp.text}"


def test_auth_token_endpoint_no_keys_configured(open_client):
    """With no b2b_api_keys configured, /api/v1/auth/token returns 503."""
    resp = open_client.post("/api/v1/auth/token", json={"api_key": "anything"})
    assert resp.status_code == 503


# ── 4. /api/v1/auth/token with Configured B2B Keys ───────────────────────────

@pytest.fixture()
def auth_client():
    """Client with api_auth_enabled=True and a configured test API key."""
    from main import app
    from core.config import get_settings, Settings

    # Monkeypatch settings to inject test keys
    test_key = "testkey_b2b_01"
    with patch("core.security.settings") as mock_sec_settings:
        mock_sec_settings.jwt_secret_key.get_secret_value.return_value = "test_jwt_secret_key_32chars_padded"
        mock_sec_settings.jwt_algorithm = "HS256"
        mock_sec_settings.jwt_access_token_expire_minutes = 30
        mock_sec_settings.bcrypt_rounds = 10
        with patch("api.routes.auth.get_settings") as mock_get:
            mock_settings = MagicMock()
            mock_settings.b2b_api_keys = f"{test_key}:trader"
            mock_settings.jwt_access_token_expire_minutes = 30
            mock_get.return_value = mock_settings
            with TestClient(app) as c:
                yield c, test_key


def test_auth_token_valid_key(auth_client):
    client, key = auth_client
    resp = client.post("/api/v1/auth/token", json={"api_key": key})
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["role"] == "trader"
    assert data["token_type"] == "bearer"


def test_auth_token_invalid_key(auth_client):
    client, _ = auth_client
    resp = client.post("/api/v1/auth/token", json={"api_key": "wrong_key_xyz"})
    assert resp.status_code == 401


# ── 5. Prospective Swing Paper Ledger ─────────────────────────────────────────

@pytest.fixture()
def temp_ledger(tmp_path, monkeypatch):
    """Redirect ledger writes to a temporary file."""
    ledger_file = tmp_path / "swing_paper_ledger.json"
    import intelligence.swing_alpha as sa
    monkeypatch.setattr(sa, "SWING_PAPER_LEDGER_PATH", ledger_file)
    return ledger_file


def test_record_swing_paper_tranche_creates_ledger(temp_ledger):
    from intelligence.swing_alpha import record_swing_paper_tranche

    recs = [
        {"symbol": "RELIANCE", "sector": "Energy", "last_close": 2800.0,
         "predicted_15d_net_pct": 3.5, "suggested_qty": 10, "suggested_budget_inr": 28000.0},
        {"symbol": "TCS", "sector": "IT", "last_close": 3500.0,
         "predicted_15d_net_pct": 2.1, "suggested_qty": 5, "suggested_budget_inr": 17500.0},
    ]
    tranche = record_swing_paper_tranche(recs, "2026-11-28", 100000.0)

    assert tranche["status"] == "open"
    assert len(tranche["positions"]) == 2
    assert tranche["positions"][0]["symbol"] == "RELIANCE"
    assert temp_ledger.exists()

    ledger = json.loads(temp_ledger.read_text())
    assert len(ledger["tranches"]) == 1


def test_resolve_swing_paper_tranche_calculates_pnl(temp_ledger):
    from intelligence.swing_alpha import record_swing_paper_tranche, resolve_swing_paper_tranche

    recs = [
        {"symbol": "RELIANCE", "sector": "Energy", "last_close": 2800.0,
         "predicted_15d_net_pct": 3.5, "suggested_qty": 10, "suggested_budget_inr": 28000.0},
        {"symbol": "TCS", "sector": "IT", "last_close": 3500.0,
         "predicted_15d_net_pct": 2.1, "suggested_qty": 5, "suggested_budget_inr": 17500.0},
    ]
    tranche = record_swing_paper_tranche(recs, "2026-11-28", 100000.0)
    tid = tranche["tranche_id"]

    resolved = resolve_swing_paper_tranche(tid, {"RELIANCE": 2900.0, "TCS": 3400.0})

    assert resolved["status"] == "resolved"
    summary = resolved["summary"]
    assert summary["positions_resolved"] == 2
    # RELIANCE: (2900-2800)/2800*100 - 0.32 = 3.571 - 0.32 = 3.251% → WIN
    # TCS: (3400-3500)/3500*100 - 0.32 = -2.857 - 0.32 = -3.177% → LOSS
    assert summary["wins"] == 1
    assert summary["profit_factor"] > 0


def test_resolve_swing_paper_tranche_partial_keeps_open_until_all_exit(temp_ledger):
    from intelligence.swing_alpha import record_swing_paper_tranche, resolve_swing_paper_tranche

    recs = [
        {"symbol": "RELIANCE", "sector": "Energy", "last_close": 2800.0,
         "predicted_15d_net_pct": 3.5, "suggested_qty": 10, "suggested_budget_inr": 28000.0},
        {"symbol": "TCS", "sector": "IT", "last_close": 3500.0,
         "predicted_15d_net_pct": 2.1, "suggested_qty": 5, "suggested_budget_inr": 17500.0},
    ]
    tranche = record_swing_paper_tranche(recs, "2026-11-28", 100000.0)
    tid = tranche["tranche_id"]

    partial = resolve_swing_paper_tranche(tid, {"RELIANCE": 2900.0})
    assert partial["status"] == "open"
    assert partial["summary"]["positions_resolved"] == 1
    assert partial["summary"]["wins"] == 1

    final = resolve_swing_paper_tranche(tid, {"TCS": 3600.0})
    assert final["status"] == "resolved"
    assert final["summary"]["positions_resolved"] == 2
    assert final["summary"]["wins"] == 2


def test_get_swing_paper_ledger_stats_aggregate(temp_ledger):
    from intelligence.swing_alpha import (
        get_swing_paper_ledger_stats,
        record_swing_paper_tranche,
        resolve_swing_paper_tranche,
    )

    recs = [
        {"symbol": "INFY", "sector": "IT", "last_close": 1800.0,
         "predicted_15d_net_pct": 4.0, "suggested_qty": 15, "suggested_budget_inr": 27000.0},
    ]
    tranche = record_swing_paper_tranche(recs, "2026-11-27", 100000.0)
    resolve_swing_paper_tranche(tranche["tranche_id"], {"INFY": 1900.0})

    stats = get_swing_paper_ledger_stats()
    agg = stats["aggregate"]
    assert agg["resolved_tranches"] == 1
    assert agg["total_positions_resolved"] == 1
    assert agg["win_rate_pct"] == 100.0
    assert agg["net_pnl_inr"] > 0


# ── 6. Bot Ledger Endpoints ────────────────────────────────────────────────────

def test_bot_swing_ledger_endpoint_returns_200(open_client):
    resp = open_client.get("/api/v1/bot/swing/ledger")
    assert resp.status_code == 200
    data = resp.json()
    assert "ledger" in data
    assert "aggregate" in data


def test_bot_swing_paper_scan_with_record_param(open_client):
    """paper-scan with record=true should return ledger_tranche field."""
    with patch("intelligence.swing_alpha.score_latest_swing_universe") as mock_score:
        mock_score.return_value = {
            "status": "ok",
            "as_of": "2026-11-28T00:00:00+00:00",
            "recommendations": [],
            "all_ranked": [],
            "capital": 100000.0,
            "tranche_slot_pct": 5.0,
            "nifty_above_sma200": True,
            "nifty_above_sma50": True,
            "stale_days": 0,
            "data_source": "cache",
        }
        resp = open_client.post("/api/v1/bot/swing/paper-scan?record=true")
    assert resp.status_code == 200
    data = resp.json()
    assert "ledger_tranche" in data


# ── 7. Route-Level B2B RBAC Enforcement & Upstox Helpers ─────────────────────

def test_has_permission_wildcard_does_not_leak_paper_trade():
    from core.security import has_permission

    assert has_permission("viewer", "read:signals") is True
    assert has_permission("viewer", "paper_trade") is False
    assert has_permission("analyst", "read:portfolio") is True
    assert has_permission("analyst", "paper_trade") is False
    assert has_permission("analyst", "admin") is False
    assert has_permission("trader", "paper_trade") is True
    assert has_permission("trader", "admin") is False
    assert has_permission("admin", "admin") is True


def test_b2b_auth_enforced_when_enabled():
    from main import app

    mock_settings = MagicMock()
    mock_settings.api_auth_enabled = True
    mock_settings.is_production = False
    mock_settings.live_trading_enabled = False
    mock_settings.b2b_api_keys = "vkey_001:viewer,tkey_001:trader,akey_001:admin"
    mock_settings.jwt_access_token_expire_minutes = 30

    with (
        patch("api.deps.get_settings", return_value=mock_settings),
        patch("api.routes.auth.get_settings", return_value=mock_settings),
        patch("core.security.settings") as mock_sec_settings,
        patch("intelligence.swing_alpha.score_latest_swing_universe") as mock_score,
    ):
        mock_sec_settings.jwt_secret_key.get_secret_value.return_value = "test_jwt_secret_key_32chars_padded"
        mock_sec_settings.jwt_algorithm = "HS256"
        mock_sec_settings.jwt_access_token_expire_minutes = 30
        mock_sec_settings.bcrypt_rounds = 10
        mock_score.return_value = {
            "status": "ok",
            "as_of": "2026-11-27T00:00:00+05:30",
            "recommendations": [],
            "all_ranked": [],
            "capital": 50000.0,
            "tranche_slot_pct": 3.33,
            "nifty_above_sma200": True,
            "nifty_above_sma50": True,
            "stale_days": 0,
            "data_source": "cache",
        }
        with TestClient(app) as client:
            # 1) Unauthenticated request blocked with 401
            assert client.get("/api/v1/signals/swing").status_code == 401
            assert client.get("/api/v1/bot/status").status_code == 401
            # 2) Viewer can read signals via X-API-Key, blocked on paper_trade (403)
            assert client.get("/api/v1/signals/swing", headers={"X-API-Key": "vkey_001"}).status_code == 200
            assert client.post("/api/v1/bot/swing/paper-scan", headers={"X-API-Key": "vkey_001"}).status_code == 403
            assert client.post("/api/v1/token/update", json={"analytics_token": "x"}, headers={"X-API-Key": "vkey_001"}).status_code == 403
            # 3) Trader exchanges API key -> JWT -> allowed on paper-scan, blocked on admin token/update (403)
            tok_resp = client.post("/api/v1/auth/token", json={"api_key": "tkey_001"})
            assert tok_resp.status_code == 200
            trader_jwt = tok_resp.json()["access_token"]
            assert client.post("/api/v1/bot/swing/paper-scan", headers={"Authorization": f"Bearer {trader_jwt}"}).status_code == 200
            assert client.post("/api/v1/token/update", json={"analytics_token": "x"}, headers={"Authorization": f"Bearer {trader_jwt}"}).status_code == 403


def test_token_oauth_url_returns_default_redirect(open_client, monkeypatch):
    monkeypatch.setenv("UPSTOX_API_KEY", "demo-client-id")
    monkeypatch.setenv("UPSTOX_REDIRECT_URI", "https://127.0.0.1")
    resp = open_client.get("/api/v1/token/oauth-url")
    assert resp.status_code == 200
    body = resp.json()
    assert body["api_key_set"] is True
    assert body["redirect_uri"] == "https://127.0.0.1"
    assert "client_id=demo-client-id" in body["oauth_url"]


@pytest.mark.asyncio
async def test_live_quote_uses_analytics_token_when_daily_token_expired(monkeypatch):
    import base64
    from contextlib import asynccontextmanager
    from services.providers import upstox_market_data as mod

    expired_payload = base64.urlsafe_b64encode(b'{"exp":1000000000}').decode().rstrip("=")
    expired_jwt = f"hdr.{expired_payload}.sig"
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", expired_jwt)
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "valid-analytics-token")

    seen_auth = []

    class Resp:
        status_code = 200
        def raise_for_status(self):
            return None
        def json(self):
            return {
                "status": "success",
                "data": {
                    "NSE_EQ:RELIANCE": {
                        "last_price": 0.0,
                        "ohlc": {"open": 1390.0, "high": 1400.0, "low": 1380.0, "close": 1382.6},
                        "volume": 1000,
                    }
                },
            }

    class Client:
        async def get(self, url, headers, params):
            seen_auth.append(headers["Authorization"])
            return Resp()

    @asynccontextmanager
    async def fake_client(timeout):
        yield Client()

    monkeypatch.setattr(mod.httpx, "AsyncClient", fake_client)
    quote = await mod.get_live_quote("RELIANCE")
    assert seen_auth == ["Bearer valid-analytics-token"]
    assert quote["ltp"] == 1382.6


@pytest.mark.asyncio
async def test_paper_broker_persists_state_when_path_configured(tmp_path):
    from trading.paper_broker import PaperBroker

    state_file = tmp_path / "paper_state.json"
    b1 = PaperBroker(initial_capital=50_000.0, state_path=state_file)
    fill = await b1.place_order("TECHM", "BUY", 2, "MARKET", price=1800.0, tag="swing_15d_cnc")
    assert fill["status"] == "FILLED"
    b1.update_price("TECHM", 1850.0)
    assert state_file.exists()

    # Re-instantiate from same state file -> preserves cash, fills, and MTM price
    b2 = PaperBroker(state_path=state_file)
    pos = await b2.get_positions()
    acct = await b2.get_account()
    assert len(pos) == 1
    assert pos[0]["symbol"] == "TECHM"
    assert pos[0]["current_price"] == 1850.0
    assert acct["total_pnl"] != 0.0
    assert len(b2.get_fills()) == 1


def test_signals_swing_exposes_universe_and_coefs(open_client):
    resp = open_client.get("/api/v1/signals/swing")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body.get("universe_symbols", [])) >= 67
    swing_model = body.get("swing_model", {})
    if swing_model.get("state") != "not_trained":
        assert swing_model.get("schema_version") in (3, 4, 5, 9)
        assert len(swing_model.get("dev_folds", [])) == 5
        assert len(swing_model.get("top_ridge_coefficients", {})) >= 28


def test_signals_quote_endpoint_unknown_returns_404_and_valid_returns_200(open_client, monkeypatch):
    bad = open_client.get("/api/v1/signals/quote/NOT_A_REAL_TICKER_XYZ")
    assert bad.status_code == 404

    async def fake_quote(sym: str):
        return {
            "symbol": sym,
            "instrument_key": "NSE_EQ|INE066F01020",
            "ltp": 5074.0,
            "open": 4909.6,
            "high": 5148.0,
            "low": 4905.0,
            "close": 5074.0,
            "volume": 2412050,
            "avg_price": 5020.0,
            "upper_circuit": 5580.0,
            "lower_circuit": 4560.0,
            "timestamp": "2026-11-28T13:00:00+00:00",
            "source": "Upstox Official API (Real-time NSE)",
        }

    from services.providers import upstox_market_data
    monkeypatch.setattr(upstox_market_data, "get_live_quote", fake_quote)
    ok = open_client.get("/api/v1/signals/quote/HAL")
    assert ok.status_code == 200
    data = ok.json()
    assert data["symbol"] == "HAL"
    assert data["ltp"] == 5074.0
    assert data["sector"] == "INDUSTRIALS"


def test_swing_includes_sparkline_15d_and_manual_paper_order_roundtrip(open_client, monkeypatch):
    from intelligence import swing_alpha

    def fake_swing_score(capital: float = 50_000.0, **kwargs):
        ranked = {
            "symbol": "WIPRO",
            "rank": 1,
            "sparkline_15d": [float(i) for i in range(15)],
            "suggested_budget_inr": min(float(capital) * 0.10, 50_000.0),
        }
        return {
            "status": "ok",
            "recommendations": [dict(ranked)],
            "all_ranked": [dict(ranked)],
        }

    monkeypatch.setattr(swing_alpha, "score_latest_swing_universe", fake_swing_score)
    swing_small = open_client.get("/api/v1/signals/swing").json()
    top_ranked = (swing_small["recommendations"] or swing_small["all_ranked"])[0]
    assert len(top_ranked["sparkline_15d"]) == 15

    # Verify rupee-cost-aware scaling cleanly populates recommendations at Rs.5L institutional capital
    swing_large = open_client.get("/api/v1/signals/swing?capital=500000").json()
    assert len(swing_large["all_ranked"]) > 0

    async def fake_quote(sym: str):
        return {"symbol": sym, "ltp": 500.0, "close": 500.0, "timestamp": datetime.now(timezone.utc).isoformat(),
                "best_bid": 499.9, "best_ask": 500.1, "bid_qty": 50, "ask_qty": 50}

    from services.providers import upstox_market_data
    from trading import bot_engine
    from trading.paper_broker import PaperBroker
    monkeypatch.setattr(upstox_market_data, "get_live_quote", fake_quote)
    monkeypatch.setattr(bot_engine.engine, "broker", PaperBroker(initial_capital=50_000.0))

    buy_resp = open_client.post("/api/v1/bot/paper-order", json={"symbol": "WIPRO", "direction": "BUY", "quantity": 2})
    assert buy_resp.status_code == 200
    assert buy_resp.json()["order"]["status"] == "FILLED"

    sell_resp = open_client.post("/api/v1/bot/paper-order", json={"symbol": "WIPRO", "direction": "SELL", "quantity": 2})
    assert sell_resp.status_code == 200
    assert sell_resp.json()["order"]["status"] == "FILLED"


def test_auto_mode_cycle_allocates_protects_and_exits_swing_positions(qualifying_neural_inputs, open_client, monkeypatch, tmp_path):
    from intelligence import swing_alpha
    from intelligence import readiness
    from services.providers import upstox_market_data
    from trading import bot_engine
    from trading.paper_broker import PaperBroker, estimate_cnc_round_trip_cost

    ledger_path = tmp_path / "swing_ledger_test.json"
    monkeypatch.setattr(swing_alpha, "SWING_PAPER_LEDGER_PATH", ledger_path)
    monkeypatch.setattr(readiness, "get_readiness_snapshot", lambda: {"swing_oos_ready": True})

    async def fake_quote(sym: str):
        return {
            "symbol": sym,
            "ltp": 1000.0,
            "best_bid": 999.9, "best_ask": 1000.1, "bid_qty": 10, "ask_qty": 10,
            "close": 1000.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    monkeypatch.setattr(upstox_market_data, "get_live_quote", fake_quote)
    monkeypatch.setattr(bot_engine, "get_live_quote", fake_quote)
    monkeypatch.setattr(
        swing_alpha,
        "score_latest_swing_universe",
        lambda capital, total_allocation_pct=None, **_kw: {
            "status": "ok",
            "as_of": f"{prior_weekday()}T00:00:00+05:30",
            "nifty_above_sma200": True,
            "all_ranked": [
                {
                    "symbol": "RELIANCE",
                    "rank": 1,
                    "sector": "ENERGY",
                    "direction": "LONG",
                    "core_eligible": True,
                    "last_close": 1000.0,
                    "suggested_budget_inr": 5000.0,
                    # Only four shares fit after slippage. Preserve the 1.5% net
                    # forecast by supplying gross return with their actual costs.
                    "predicted_15d_gross_pct": 1.5 + estimate_cnc_round_trip_cost(4000)["total_pct"],
                    "predicted_15d_net_pct": 1.5,
                    "sma200_dist_pct": 2.0,
                    "sharpe_20": 0.8,
                    "rsi14": 55.0,
                }
            ],
        },
    )

    broker = PaperBroker(initial_capital=50_000.0)
    eng = bot_engine.AITradingEngine()
    eng.broker = broker
    monkeypatch.setattr(bot_engine, "engine", eng)
    import api.routes.bot as bot_route
    monkeypatch.setattr(bot_route, "engine", eng)

    # First autonomous cycle enters a Swing CNC tranche automatically
    cycle1 = open_client.post("/api/v1/bot/run-cycle", json={"auto_strategy": "swing_cnc"})
    assert cycle1.status_code == 200
    c1_data = cycle1.json()
    assert c1_data["auto_strategy"] == "swing_cnc"
    assert len(c1_data["swing_summary"]["entered"]) > 0, c1_data["swing_summary"]
    assert c1_data["swing_summary"]["entered"][0]["qty"] == 4
    assert len(c1_data["protected_swing_symbols"]) > 0

    status_resp = open_client.get("/api/v1/bot/status").json()
    assert status_resp["auto_strategy"] == "swing_cnc"
    assert status_resp["cycle_count"] >= 1
    assert status_resp["active_swing_tranches"] == 1

    # Simulate a -2% pullback -> Swing AI must NOT scalp-dump it (catastrophe stop is -8%)
    held_sym = c1_data["protected_swing_symbols"][0]

    async def dip_quote(sym: str):
        return {
            "symbol": sym,
            "ltp": 980.0,
            "best_bid": 979.9, "best_ask": 980.1, "bid_qty": 10, "ask_qty": 10,
            "close": 980.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    monkeypatch.setattr(upstox_market_data, "get_live_quote", dip_quote)
    monkeypatch.setattr(bot_engine, "get_live_quote", dip_quote)
    cycle2 = open_client.post("/api/v1/bot/run-cycle", json={"auto_strategy": "hybrid"})
    assert cycle2.status_code == 200
    assert cycle2.json()["swing_summary"]["exited"] == []
    assert held_sym in cycle2.json()["protected_swing_symbols"]

    # Simulate catastrophic -10% drop on one held name -> Auto stop-loss exits cleanly
    async def crash_quote(sym: str):
        px = 890.0 if sym == held_sym else 1000.0
        return {
            "symbol": sym,
            "ltp": px,
            "close": px,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    monkeypatch.setattr(upstox_market_data, "get_live_quote", crash_quote)
    monkeypatch.setattr(bot_engine, "get_live_quote", crash_quote)
    no_book = open_client.post("/api/v1/bot/run-cycle", json={"auto_strategy": "swing_cnc"})
    assert no_book.json()["swing_summary"]["exited"] == []
    assert no_book.json()["swing_summary"]["skipped_reason"] == "unverified_exit_quote"

    async def confirmed_crash(sym):
        q = await crash_quote(sym)
        return {**q, "best_bid": q["ltp"] - 0.1, "best_ask": q["ltp"] + 0.1, "bid_qty": 10, "ask_qty": 10}

    monkeypatch.setattr(upstox_market_data, "get_live_quote", confirmed_crash)
    monkeypatch.setattr(bot_engine, "get_live_quote", confirmed_crash)
    cycle3 = open_client.post("/api/v1/bot/run-cycle", json={"auto_strategy": "swing_cnc"})
    assert cycle3.status_code == 200
    exited_syms = [e["symbol"] for e in cycle3.json()["swing_summary"]["exited"]]
    assert held_sym in exited_syms


def test_merge_candle_series_deduplicates_chronologically():
    from intelligence.swing_alpha import _merge_candle_series

    a = [{"timestamp": "2026-11-25T00:00:00+05:30", "close": 100.0}]
    b = [
        {"timestamp": "2026-11-25T00:00:00+05:30", "close": 102.0},
        {"timestamp": "2026-11-26T00:00:00+05:30", "close": 105.0},
    ]
    merged = _merge_candle_series(a, b)
    assert len(merged) == 2
    assert merged[0]["close"] == 102.0
    assert merged[1]["close"] == 105.0


def test_deterministic_news_catalyst_scoring():
    from intelligence.rss_ingester import analyze_catalyst_deterministic

    # 1. Material negative catalyst vetoes trade
    neg_ev = {"headline": "SEBI issues fraud investigation notice", "symbol": "INFY"}
    tech_bull = {"rsi": 50.0, "return_20": 2.0, "vol_ratio": 1.2, "candidate_direction": "LONG"}
    res_neg = analyze_catalyst_deterministic(neg_ev, tech_bull)
    assert res_neg["sentiment_label"] == "NEGATIVE"
    assert res_neg["final_decision"] == "NO_TRADE"
    assert not res_neg["edge_exceeds_costs"]

    # 2. Overextended technicals (RSI > 75) trigger HIGHLY priced in warning
    hot_bull = {"rsi": 82.0, "return_20": 18.0, "vol_ratio": 0.8, "candidate_direction": "LONG"}
    pos_ev = {"headline": "Secures major contract win with global enterprise", "symbol": "TCS"}
    res_hot = analyze_catalyst_deterministic(pos_ev, hot_bull)
    assert res_hot["priced_in"] == "HIGHLY"

    # 3. Clean catalyst aligned with positive quant momentum
    solid_bull = {"rsi": 54.0, "return_20": 4.5, "vol_ratio": 1.5, "candidate_direction": "LONG"}
    res_solid = analyze_catalyst_deterministic(pos_ev, solid_bull)
    assert res_solid["sentiment_label"] == "POSITIVE"
    assert res_solid["final_decision"] == "TRADE"
    assert res_solid["edge_exceeds_costs"] is True


def test_rss_ingester_nse_symbol_matching_and_crypto_filter():
    from intelligence.rss_ingester import _match_nse_symbols

    # Crypto spam headline must be rejected
    crypto_title = "Litecoin, Cardano, Stellar, and Chainlink All Outperformed Bitcoin This Week."
    assert _match_nse_symbols(crypto_title) == []

    # 'LT' must not falsely trigger on 'Litecoin' or words containing 'lt'
    lt_test = "Litecoin surges 5 percent on global crypto exchanges"
    assert _match_nse_symbols(lt_test) == []

    # Valid NSE company aliases
    info_title = "Infosys wins massive cloud transformation deal with European telco"
    assert "INFY" in _match_nse_symbols(info_title)

    techm_title = "Tech Mahindra announces strategic partnership with Google Cloud"
    assert "TECHM" in _match_nse_symbols(techm_title)


def test_bot_engine_opening_gap_guard_and_trailing_stop_logic():
    from trading.bot_engine import (
        _is_swing_entry_gap_acceptable,
        _update_swing_trailing_stop,
        SWING_PROTECTIVE_STOP_PCT,
        SWING_TRAILING_ACTIVATION_PCT,
        SWING_TRAILING_LOCK_PCT,
        SWING_ENTRY_MAX_GAP_PCT,
        SWING_ENTRY_MIN_GAP_PCT,
    )
    from core.experiment_config import SwingExperimentConfig

    cfg = SwingExperimentConfig()
    assert SWING_ENTRY_MIN_GAP_PCT == cfg.entry_min_gap_pct == -4.0
    assert SWING_ENTRY_MAX_GAP_PCT == cfg.entry_max_gap_pct == 2.0
    assert SWING_PROTECTIVE_STOP_PCT == -cfg.hard_stop_pct == -7.5
    assert SWING_TRAILING_LOCK_PCT == cfg.trail_lock_pct == 2.2
    assert SWING_TRAILING_ACTIVATION_PCT == cfg.trail_arm_pct == 5.5

    # Gap guard is directional: [-4.0%, +2.0%] is accepted at its boundaries.
    assert _is_swing_entry_gap_acceptable(1020.0, 1000.0) is True  # +2.0%
    assert _is_swing_entry_gap_acceptable(1021.0, 1000.0) is False  # +2.1%
    assert _is_swing_entry_gap_acceptable(960.0, 1000.0) is True  # -4.0%
    assert _is_swing_entry_gap_acceptable(955.0, 1000.0) is False  # -4.5%

    # The runtime uses the same activation and locked gain as the backtest.
    pos = {"entry_close": 1000.0, "highest_price": 1000.0, "trailing_stop_active": False}
    _update_swing_trailing_stop(pos, entry_price=1000.0, current_price=1054.0)
    assert pos["trailing_stop_active"] is False

    # Price hits +5.5% -> trailing activates and locks the configured +2.2% floor.
    _update_swing_trailing_stop(pos, entry_price=1000.0, current_price=1055.0)
    assert pos["trailing_stop_active"] is True
    assert pos["highest_price"] == 1055.0
    expected_stop = round(1000.0 * (1.0 + SWING_TRAILING_LOCK_PCT / 100.0), 4)
    assert pos["trailing_stop_price"] == expected_stop == 1022.0


@pytest.mark.asyncio
async def test_swing_cycle_skips_gapped_and_vetoed_candidates_and_backfills(qualifying_neural_inputs, monkeypatch, tmp_path):
    from trading import bot_engine
    from trading.paper_broker import PaperBroker
    from intelligence import swing_alpha, event_radar as er_mod

    monkeypatch.setattr(swing_alpha, "SWING_PAPER_LEDGER_PATH", tmp_path / "swing_ledger.json")
    import intelligence.readiness as readiness_mod
    monkeypatch.setattr(readiness_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": False, "intraday_oos_ready": False})

    fake_events = [
        {"event_id": "v1", "symbol": "TCS", "headline": "SEBI issues investigation notice on accounting", "is_simulated": False, "published_at": "2026-11-28T00:00:00+00:00"}
    ]
    monkeypatch.setattr(er_mod.event_radar, "events_db", fake_events)

    ranked_recs = [
        {"symbol": "INFY", "rank": 1, "sector": "IT", "direction": "LONG", "core_eligible": True, "last_close": 1000.0, "suggested_budget_inr": 3000.0, "predicted_15d_net_pct": 2.1, "sma200_dist_pct": 1.5, "sharpe_20": 0.9, "rsi14": 55.0},
        {"symbol": "TCS", "rank": 2, "sector": "IT", "direction": "LONG", "core_eligible": True, "last_close": 1000.0, "suggested_budget_inr": 3000.0, "predicted_15d_net_pct": 1.9, "sma200_dist_pct": 1.2, "sharpe_20": 0.8, "rsi14": 53.0},
        {"symbol": "RELIANCE", "rank": 6, "sector": "ENERGY_POWER", "direction": "LONG", "core_eligible": True, "last_close": 1000.0, "suggested_budget_inr": 3100.0, "predicted_15d_net_pct": 3.0, "sma200_dist_pct": 1.0, "sharpe_20": 0.6, "rsi14": 50.0},
    ]
    score_calls = []

    def fake_score_latest_swing_universe(capital, total_allocation_pct, **kwargs):
        score_calls.append((capital, total_allocation_pct))
        return {"status": "ok", "as_of": f"{prior_weekday()}T00:00:00+05:30", "nifty_above_sma200": True, "all_ranked": ranked_recs}

    monkeypatch.setattr(swing_alpha, "score_latest_swing_universe", fake_score_latest_swing_universe)

    async def fake_quote(sym: str):
        # INFY gapped +3.0% (must skip), RELIANCE flat 0% (must fill slot)
        ltp = 1030.0 if sym == "INFY" else 1000.0
        return {"symbol": sym, "ltp": ltp, "close": ltp, "best_bid": ltp - 0.1, "best_ask": ltp + 0.1, "bid_qty": 10, "ask_qty": 10, "timestamp": datetime.now(timezone.utc).isoformat()}

    monkeypatch.setattr(bot_engine, "get_live_quote", fake_quote)

    broker = PaperBroker(initial_capital=50_000.0)
    eng = bot_engine.AITradingEngine()
    summary = await eng._run_swing_cycle(broker, {"INFY": "NSE_EQ|1", "TCS": "NSE_EQ|2", "RELIANCE": "NSE_EQ|3"}, {})
    entered_syms = [e["symbol"] for e in summary["entered"]]
    assert "INFY" not in entered_syms
    assert "TCS" not in entered_syms
    assert "RELIANCE" in entered_syms
    assert summary["entered"][0]["qty"] == 3  # Three shares plus slippage fit the planned budget.
    entry = swing_alpha._load_ledger()["tranches"][0]["entry_date"]
    assert datetime.fromisoformat(entry).date() == datetime.now(bot_engine.IST_ZONE).date()
    # The full paper review vetoes TCS before the execution shortlist.
    tcs = next(r for r in eng.last_paper_scan["reviews"] if r["symbol"] == "TCS")
    assert tcs["decision"] == "HOLD" and tcs["reason"] == "News veto"
    assert any(g["symbol"] == "INFY" for g in summary["skipped_gap"])
    assert summary["validation_mode"] == "forward_paper_only"
    assert score_calls and score_calls[0][1] == swing_alpha.SWING_TOTAL_ALLOCATION_PCT

    from types import SimpleNamespace

    # Live broker without strict reconciliation snapshot must fail closed immediately
    unreconciled_live = await bot_engine.AITradingEngine()._run_swing_cycle(
        SimpleNamespace(is_paper=False), {}, {}
    )
    assert unreconciled_live["skipped_reason"] == "live_account_reconciliation_mismatch"

    # Once reconciliation matches, OOS gate must still block live execution
    live_eng = bot_engine.AITradingEngine()

    async def _matched_reconcile(_broker):
        return {"status": "matched", "mismatches": []}

    live_eng._reconcile_live_account = _matched_reconcile
    async def _account():
        return {"total_equity": 50000.0, "cash": 50000.0}

    async def _positions():
        return []

    live_block = await live_eng._run_swing_cycle(
        SimpleNamespace(is_paper=False, get_account=_account, get_positions=_positions), {}, {}
    )
    assert live_block["skipped_reason"] == "live_capital_not_ready"


def test_event_radar_purge_noise_and_rss_macro_feeds():
    from intelligence.event_radar import EventRadar
    from intelligence.rss_ingester import NOISE_TERMS, _feed_urls, _match_nse_symbols

    er = EventRadar.__new__(EventRadar)
    er.events_db = [
        {"event_id": "1", "headline": "Litecoin and Bitcoin surge 12%"},
        {"event_id": "2", "headline": "Kotak Mahindra Bank reports strong Q2 net profit rises"},
    ]
    er._save_db = lambda: None
    removed = er.purge_noise_events(NOISE_TERMS)
    assert removed == 1
    assert len(er.events_db) == 1
    assert "KOTAKBANK" in _match_nse_symbols("Kotak Mahindra Bank reports strong Q2 results")
    urls = _feed_urls(["RELIANCE"])
    assert any("%5ENSEI" in u or "^NSEI" in u for u in urls)


def test_closed_trade_learning_and_performance_endpoints(open_client):
    from trading.bot_engine import AITradingEngine

    eng = AITradingEngine()
    assert eng._adaptive_size_multiplier == 1.0
    eng._record_closed_trade_learning(symbol="RELIANCE", regime="ranging", realized_pnl=-400.0, notional=10000.0, commission=12.5, reason="SL")
    eng._record_closed_trade_learning(symbol="INFY", regime="ranging", realized_pnl=-300.0, notional=10000.0, commission=12.5, reason="SL")
    eng._record_closed_trade_learning(symbol="TCS", regime="trending", realized_pnl=200.0, notional=10000.0, commission=12.5, reason="TP")
    eng._record_closed_trade_learning(symbol="SBIN", regime="ranging", realized_pnl=-250.0, notional=10000.0, commission=12.5, reason="SL")

    assert eng._adaptive_size_multiplier == 0.65
    metrics = eng.get_performance_metrics()
    assert metrics["total_trades"] == 4
    assert metrics["win_rate_pct"] == 25.0
    assert metrics["total_realized_pnl"] == -750.0
    assert metrics["total_costs_inr"] == 50.0
    assert metrics["expectancy_inr"] == -187.5
    assert metrics["profit_factor"] == round(200.0 / 950.0, 2)
    assert metrics["max_drawdown_pct"] > 0.0
    assert "sharpe_ratio" in metrics
    assert metrics["adaptive_size_multiplier"] == 0.65
    assert metrics["regime_stats"]["ranging"]["trades"] == 3
    assert metrics["regime_stats"]["trending"]["win_rate_pct"] == 100.0

    status_resp = open_client.get("/api/v1/bot/status")
    assert status_resp.status_code == 200
    assert "performance_metrics" in status_resp.json()

    perf_resp = open_client.get("/api/v1/bot/performance")
    assert perf_resp.status_code == 200
    perf = perf_resp.json()
    for field in ("profit_factor", "expectancy_inr", "max_drawdown_pct", "sharpe_ratio", "adaptive_size_multiplier", "regime_stats"):
        assert field in perf


def test_signals_ask_post_and_get_returns_exact_levels(open_client, monkeypatch):
    from intelligence import decision_engine as de_mod, event_radar as er_mod, readiness as r_mod, swing_alpha as sa_mod
    from intelligence import deep_quant_net as dq_mod
    from services.providers import upstox_market_data as umd

    monkeypatch.setattr(er_mod.event_radar, "events_db", [])

    async def fake_quote(sym: str):
        return {"symbol": sym, "ltp": 1400.0, "close": 1395.0, "bid": 1399.5, "ask": 1400.5}

    async def fake_features(sym: str, interval: str = "30m"):
        return {
            "symbol": sym, "ltp": 1400.0, "close": 1400.0, "rsi": 57.5, "prev_rsi": 54.0,
            "macd": 4.2, "macd_signal": 3.1, "macd_hist": 1.1,
            "bb_upper": 1435.0, "bb_lower": 1360.0, "bb_pct_b": 0.53, "bb_width": 5.3,
            "ema9": 1394.0, "ema21": 1385.0, "vwap": 1392.0, "atr14": 18.0,
            "vol_ratio": 1.35, "momentum": 1.8, "volatility": 1.28, "trend_strength": 0.64,
            "range_pct": 1.5, "return_1": 0.5, "return_5": 1.6, "return_20": 3.8,
            "frac_diff_pct": 0.4, "cusum_event": 1.0, "body_pct": 0.55, "hour_ist": 11.5,
            "source": "mock_live",
        }

    ranked_payload = {
        "status": "ok",
        "as_of": "2026-11-28",
        "nifty_above_sma200": True,
        "nifty_above_sma50": True,
        "recommendations": [
            {"rank": 1, "symbol": "RELIANCE", "sector": "ENERGY_POWER", "last_close": 1400.0, "predicted_15d_gross_pct": 2.72, "predicted_15d_net_pct": 2.40, "suggested_budget_inr": 4500.0, "suggested_qty": 3},
        ],
        "all_ranked": [
            {"rank": 1, "symbol": "RELIANCE", "sector": "ENERGY_POWER", "last_close": 1400.0, "predicted_15d_gross_pct": 2.72, "predicted_15d_net_pct": 2.40},
        ],
    }

    monkeypatch.setattr(umd, "get_live_quote", fake_quote)
    monkeypatch.setattr(umd, "compute_features", fake_features)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50_000.0, **kwargs: ranked_payload)
    # The route contract is independent of optional Torch inference. Avoid
    # loading/running the full universe model twice in this deterministic API test.
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {})
    monkeypatch.setattr(r_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": False})
    monkeypatch.setattr(de_mod, "_optional_gemini_qa_answer", lambda q, ctx: None)

    post_res = open_client.post("/api/v1/signals/ask", json={"question": "Should I buy RELIANCE on BSE?"})
    assert post_res.status_code == 200
    body = post_res.json()
    assert body["symbol"] == "RELIANCE"
    assert body["exchange"] == "BSE"
    assert body["instrument_keys"]["bse"].startswith("BSE_EQ|")
    assert body["verdict"] == "BUY"
    assert body["levels"]["entry_price_inr"] == 1400.0
    assert body["levels"]["stop_loss_inr"] < 1400.0
    assert body["levels"]["target_price_inr"] > 1400.0
    assert body["levels"]["suggested_qty"] >= 1
    assert "RELIANCE" in body["exact_answer"]

    get_res = open_client.get("/api/v1/signals/ask?q=Best+stocks+now")
    assert get_res.status_code == 200
    get_body = get_res.json()
    assert get_body["auto_selected_top_pick"] is True
    assert get_body["symbol"] == "RELIANCE"







