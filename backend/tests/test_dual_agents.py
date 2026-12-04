"""Tests for the Dual-Agent Architecture (Agent 1: Stock & Trading AI, Agent 2: Chatbot AI)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


def test_agents_registry_and_bot_identity(monkeypatch):
    from intelligence import deep_quant_net as dq_mod, readiness as r_mod, swing_alpha as sa_mod
    from main import app
    from trading import bot_engine
    from trading.paper_broker import PaperBroker

    eng = bot_engine.AITradingEngine()
    eng.broker = PaperBroker(initial_capital=20_000.0, state_path=None)
    monkeypatch.setattr(bot_engine, "engine", eng)
    monkeypatch.setattr(sa_mod, "_load_ledger", lambda: {"tranches": []})
    monkeypatch.setattr(
        r_mod,
        "get_readiness_snapshot",
        lambda: {
            "paper_ready": True,
            "swing_oos_ready": True,
            "intraday_oos_ready": False,
            "live_capital_ready": False,
            "recommended_strategy": "swing_15d_cnc_delivery",
            "blocking_reasons": [],
        },
    )
    monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "ready"})

    with TestClient(app) as client:
        res = client.get("/api/v1/agents")
        assert res.status_code == 200
        body = res.json()
        assert body["architecture"] == "dual_agent"
        assert body["agent_count"] == 2
        assert body["agents"]["stock_trading_agent"]["agent_id"] == "stock_trading_agent"
        assert body["agents"]["stock_trading_agent"]["live_trading_enabled"] is False
        assert body["agents"]["stock_trading_agent"]["account"]["total_equity"] == 20_000.0
        assert body["agents"]["chatbot_agent"]["agent_id"] == "chatbot_agent"
        assert body["agents"]["chatbot_agent"]["delegates_to"] == "stock_trading_agent"

        bot_status = client.get("/api/v1/bot/status")
        assert bot_status.status_code == 200
        assert bot_status.json()["agent_id"] == "stock_trading_agent"


def test_chatbot_agent_delegates_stock_analysis_to_stock_trading_agent(monkeypatch):
    from intelligence import (
        decision_engine as de_mod,
        deep_quant_net as dq_mod,
        event_radar as er_mod,
        nlp_chat_agent as chat_mod,
        readiness as r_mod,
        swing_alpha as sa_mod,
    )
    from main import app
    from services.providers import upstox_market_data as umd

    monkeypatch.setattr(er_mod.event_radar, "events_db", [])
    monkeypatch.setattr(chat_mod, "_optional_gemini_chat_synthesis", lambda q, h, t: None)
    monkeypatch.setattr(de_mod, "_optional_gemini_qa_answer", lambda q, c: None)

    async def fake_quote(sym: str):
        return {"symbol": sym, "ltp": 1400.0, "close": 1400.0}

    async def fake_features(sym: str, interval: str = "30m"):
        return {
            "symbol": sym,
            "ltp": 1400.0,
            "close": 1400.0,
            "rsi": 52.0,
            "prev_rsi": 50.0,
            "macd": 1.2,
            "macd_signal": 0.9,
            "macd_hist": 0.3,
            "bb_upper": 1440.0,
            "bb_lower": 1360.0,
            "bb_pct_b": 0.5,
            "bb_width": 5.7,
            "ema9": 1398.0,
            "ema21": 1390.0,
            "vwap": 1399.0,
            "atr14": 20.0,
            "vol_ratio": 1.2,
            "momentum": 1.1,
            "volatility": 1.4,
            "trend_strength": 0.8,
            "range_pct": 1.4,
            "return_1": 0.4,
            "return_5": 1.1,
            "return_20": 2.2,
            "frac_diff_pct": 0.1,
            "cusum_event": 1.0,
            "body_pct": 0.3,
            "hour_ist": 11.0,
            "source": "mock",
        }

    ranked = {
        "status": "ok",
        "as_of": "2026-12-01",
        "nifty_above_sma200": True,
        "nifty_above_sma50": True,
        "recommendations": [
            {
                "rank": 1,
                "symbol": "RELIANCE",
                "sector": "ENERGY_POWER",
                "last_close": 1400.0,
                "predicted_15d_gross_pct": 2.3,
                "predicted_15d_net_pct": 1.98,
                "suggested_budget_inr": 3500.0,
                "suggested_qty": 2,
            }
        ],
        "all_ranked": [
            {
                "rank": 1,
                "symbol": "RELIANCE",
                "sector": "ENERGY_POWER",
                "last_close": 1400.0,
                "predicted_15d_gross_pct": 2.3,
                "predicted_15d_net_pct": 1.98,
            }
        ],
    }
    mock_deep = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "deep_pred_15d_pct": 1.8,
            "q10_raw_pct": -1.2,
            "q90_raw_pct": 4.8,
            "conformal_low_90_pct": -2.9,
            "conformal_high_90_pct": 6.5,
            "conformal_width_90_pct": 9.4,
            "uncertainty_abstain": False,
        }
    }

    monkeypatch.setattr(umd, "get_live_quote", fake_quote)
    monkeypatch.setattr(umd, "compute_features", fake_features)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda historical_data=None, capital=50_000.0: ranked)
    monkeypatch.setattr(r_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "recommended_strategy": "swing_15d_cnc_delivery", "blocking_reasons": []})
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda historical_data=None: mock_deep)
    monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "ready", "torch_installed": True})

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/agents/chatbot/ask",
            json={"message": "Should I buy RELIANCE?", "session_id": "dual_agent_test"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["agent_id"] == "chatbot_agent"
        assert payload["delegated_to_agent"] == "stock_trading_agent"
        assert payload["cards"]["trade_plan"]["symbol"] == "RELIANCE"
        assert payload["cards"]["trade_plan"]["verdict"] == "BUY"
        assert "unified_quant_oracle" in payload["tools_run"]

        # Pure non-tool conversational turn does not mark stock delegation
        cb_status = client.get("/api/v1/agents/chatbot/status")
        assert cb_status.status_code == 200
        assert cb_status.json()["agent_id"] == "chatbot_agent"


def test_stock_trading_agent_lifecycle_and_action_delegation(monkeypatch):
    from intelligence import (
        nlp_chat_agent as chat_mod,
        online_learner as ol_mod,
        paper_arena as pa_mod,
        stock_trading_agent as sta_mod,
        training_pipeline as tp_mod,
    )
    from main import app
    from trading import bot_engine

    assert chat_mod.FinancialChatbotAgent is chat_mod.TradingChatAgent
    assert chat_mod.financial_chatbot_agent is chat_mod.trading_chat_agent

    started_calls = []

    def fake_start(market_mode: str = "stocks", auto_strategy: str = "swing_cnc"):
        started_calls.append((market_mode, auto_strategy))
        bot_engine.engine.is_running = True
        bot_engine.engine.market_mode = market_mode
        bot_engine.engine.auto_strategy = auto_strategy
        return True

    def fake_stop():
        bot_engine.engine.is_running = False
        return None

    async def fake_reset(initial_capital: float = 20_000.0, clear_ledger: bool = True, reset_learning: bool = False):
        return {"status": "ok", "initial_capital": initial_capital, "clear_ledger": clear_ledger}

    async def fake_step(auto_strategy: str = "swing_cnc", target_profit_inr: float = 1000.0):
        return {"status": "ok", "cycle": 3, "auto_strategy": auto_strategy, "target_profit_inr": target_profit_inr}

    async def fake_arena(initial_capital: float = 20_000.0, arena_sessions: int = 120, ml_mode: str = "aggressive"):
        return {"status": "ok", "initial_capital": initial_capital, "arena_sessions": arena_sessions}

    monkeypatch.setattr(bot_engine.engine, "start", fake_start)
    monkeypatch.setattr(bot_engine.engine, "stop", fake_stop)
    monkeypatch.setattr(bot_engine.engine, "reset_paper_account", fake_reset)
    monkeypatch.setattr(tp_mod, "run_live_paper_trading_step", fake_step)
    monkeypatch.setattr(pa_mod, "run_paper_arena_simulation", fake_arena)
    monkeypatch.setattr(ol_mod.online_learner, "get_summary", lambda: {"trades_learned": 4})

    with TestClient(app) as client:
        st = client.get("/api/v1/agents/stock/status")
        assert st.status_code == 200
        assert st.json()["agent_id"] == "stock_trading_agent"

        s_resp = client.post("/api/v1/agents/stock/start", json={"market_mode": "stocks", "auto_strategy": "swing_cnc"})
        assert s_resp.status_code == 200
        assert s_resp.json()["agent_id"] == "stock_trading_agent"
        assert s_resp.json()["status"] == "started"

        c_resp = client.post("/api/v1/agents/stock/cycle", json={"auto_strategy": "swing_cnc", "target_profit_inr": 1500.0})
        assert c_resp.status_code == 200
        assert c_resp.json()["cycle"] == 3

        e_resp = client.post("/api/v1/agents/stock/stop")
        assert e_resp.status_code == 200
        assert e_resp.json()["status"] == "stopped"

    import asyncio

    reset_res = asyncio.run(sta_mod.stock_trading_agent.reset_paper_portfolio(initial_capital=25_000.0))
    assert reset_res["initial_capital"] == 25_000.0
    arena_res = asyncio.run(sta_mod.stock_trading_agent.run_paper_arena(initial_capital=25_000.0, arena_sessions=90))
    assert arena_res["arena_sessions"] == 90
    learn_res = asyncio.run(sta_mod.stock_trading_agent.get_learning_report())
    assert learn_res["trades_learned"] == 4

