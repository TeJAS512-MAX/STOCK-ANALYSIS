"""Regression and behavior tests for online mistake learning, paper-reset, and enriched signals endpoints."""
from __future__ import annotations

import numpy as np
import pytest


def test_online_learner_fast_mistake_adaptation_and_quarantine(tmp_path):
    from intelligence.online_learner import OnlineLearner

    learner = OnlineLearner(state_path=tmp_path / "ai_learning_memory.json", enabled=True)
    feats = {"rsi14": 74.0, "ret_5": 6.5, "atr_pct": 2.4, "dist_20_high_pct": -1.2}

    # Two consecutive losing predictions on INFY where swing model was over-optimistic
    # while deep model was cautious -> should trigger cooldown veto & shift weight toward deep_pytorch.
    rec1 = learner.record_outcome(
        symbol="INFY",
        strategy="swing_cnc",
        sector="IT",
        regime="ranging",
        entry_price=1500.0,
        exit_price=1440.0,
        realized_pnl=-120.0,
        realized_pct=-4.0,
        predicted_swing_pct=3.5,
        predicted_deep_pct=-1.0,
        reason="SWING_STOP_LOSS",
        entry_features=feats,
    )
    assert rec1["quarantined_anomaly"] is False

    rec2 = learner.record_outcome(
        symbol="INFY",
        strategy="swing_cnc",
        sector="IT",
        regime="ranging",
        entry_price=1450.0,
        exit_price=1395.0,
        realized_pnl=-110.0,
        realized_pct=-3.79,
        predicted_swing_pct=3.2,
        predicted_deep_pct=-0.8,
        reason="SWING_STOP_LOSS",
        entry_features=feats,
    )
    assert rec2["quarantined_anomaly"] is False

    w_swing, w_deep = learner.get_ensemble_weights()
    assert w_deep > w_swing

    adj = learner.adjust_prediction(symbol="INFY", sector="IT", regime="ranging", features=feats)
    assert adj["cooldown_veto"] is True
    assert adj["symbol_consecutive_losses"] == 2
    assert adj["adjustment_pct"] < 0.0

    # Extreme corporate-action-like collapse without stop loss should be quarantined cleanly
    rec_split = learner.record_outcome(
        symbol="TECHM",
        strategy="swing_cnc",
        sector="IT",
        regime="trending",
        entry_price=1600.0,
        exit_price=800.0,
        realized_pnl=-800.0,
        realized_pct=-50.0,
        predicted_swing_pct=2.0,
        predicted_deep_pct=1.8,
        reason="MARK_TO_MARKET",
        entry_features=feats,
    )
    assert rec_split["quarantined_anomaly"] is True
    summary = learner.get_summary()
    assert summary["split_artifacts_quarantined"] == 1
    assert summary["clean_outcomes_count"] == 2

    learner.append_llm_lesson({
        "timestamp": "2026-11-30T10:00:00Z",
        "symbol": "INFY",
        "realized_pct": -3.79,
        "actionable_rule": "Avoid buying overbought IT pullbacks above RSI 70 in ranging Nifty tape.",
    })
    prompt_block = learner.recent_lessons_prompt_block()
    assert "INFY" in prompt_block
    assert "RSI 70" in prompt_block


@pytest.mark.asyncio
async def test_bot_paper_reset_and_learning_endpoints(client):
    from trading.bot_engine import engine

    prev_broker = engine.broker
    try:
        reset_resp = await client.post(
            "/api/v1/bot/paper-reset",
            json={"initial_capital": 20000.0, "clear_ledger": False, "reset_learning": False},
        )
        assert reset_resp.status_code == 200
        body = reset_resp.json()
        assert body["status"] == "ok"
        assert pytest.approx(body["account"]["total_equity"], rel=1e-3) == 20000.0
        assert body["ledger_cleared"] is False

        learn_resp = await client.get("/api/v1/bot/learning")
        assert learn_resp.status_code == 200
        learn_json = learn_resp.json()
        assert learn_json["status"] == "ok"
        assert "adaptive_weights" in learn_json

        perf_resp = await client.get("/api/v1/bot/performance")
        assert perf_resp.status_code == 200
        assert "online_learning" in perf_resp.json()
    finally:
        engine.broker = prev_broker


@pytest.mark.asyncio
async def test_signals_watchlist_and_thesis_endpoint(client, monkeypatch):
    from api.routes import signals as sig_routes

    assert "ETERNAL" in sig_routes.WATCHLIST
    assert "ZOMATO" not in sig_routes.WATCHLIST

    async def fake_answer(question: str, symbol: str | None = None, exchange: str | None = None, capital: float = 20000.0):
        return {
            "status": "ok",
            "symbol": symbol,
            "verdict": "BUY",
            "capital": capital,
        }

    monkeypatch.setattr("intelligence.decision_engine.answer_stock_question", fake_answer)
    resp = await client.get("/api/v1/signals/sig_RELIANCE")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["symbol"] == "RELIANCE"
    assert payload["analysis"]["verdict"] == "BUY"

    missing = await client.get("/api/v1/signals/UNKNOWN_THESIS_XYZ")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_paper_arena_endpoint_and_trade_summary(client, monkeypatch):
    from intelligence.paper_arena import _summarize_trades

    stats = _summarize_trades(
        [
            {"realized_pnl": 400.0},
            {"realized_pnl": -150.0},
            {"realized_pnl": 350.0},
        ],
        initial_capital=20_000.0,
        final_equity=20_600.0,
        equity_curve=[20_000.0, 20_400.0, 20_250.0, 20_600.0],
    )
    assert stats["net_profit_inr"] == 600.0
    assert stats["return_pct"] == 3.0
    assert stats["total_trades"] == 3
    assert stats["win_rate_pct"] == 66.67
    assert stats["profit_factor"] == round(750.0 / 150.0, 2)

    async def fake_arena(**kwargs):
        return {
            "status": "ok",
            "initial_capital": kwargs.get("initial_capital"),
            "swing_paper_arena": {"adaptive_ai": {"net_profit_inr": 600.0}},
        }

    monkeypatch.setattr("intelligence.paper_arena.run_paper_arena_simulation", fake_arena)
    resp = await client.post("/api/v1/bot/paper-arena", json={"initial_capital": 20000.0, "arena_sessions": 60})
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    latest = await client.get("/api/v1/bot/paper-arena/latest")
    assert latest.status_code == 200
    assert "status" in latest.json()
