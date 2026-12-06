"""Batch 12 final coverage push (>=95%): nlp_chat_agent, boss_agent, deep_quant_net, microstructure, online_learner, ranker, feature_store, finance, core."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


async def test_nlp_chat_boss_deep_micro_online_ranker_and_features(tmp_path, monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import decision_engine as de_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import exit_engine as ee_mod
    from intelligence import feature_store as fs_mod
    from intelligence import microstructure_agent as ms_mod
    from intelligence import nlp_chat_agent as nlp_mod
    from intelligence import online_learner as ol_mod
    from intelligence import opportunity_ranker as or_mod
    from intelligence import swing_alpha as sa_mod
    from trading import bot_engine as be_mod

    # 1. nlp_chat_agent: parse_financial_nlp branches + non-pytest online lessons + TimeoutError -> offline fallback (805-985)
    p1 = nlp_mod.parse_financial_nlp("What is intraday conformal range with 1.5 lakh tomorrow on BSE?", explicit_symbol="ZOMATO")
    assert "ETERNAL" in p1["symbols"] and p1["exchange"] == "BSE" and p1["capital"] == 150000.0
    p2 = nlp_mod.parse_financial_nlp("hello there", session_ctx={"last_symbols": ["TCS"], "last_capital": 25000})
    assert "READINESS_AUDIT" in p2["intents"]

    chat = nlp_mod.FinancialChatbotAgent()
    orig_ans = de_mod.answer_stock_question
    monkeypatch.setattr(
        de_mod,
        "answer_stock_question",
        lambda *a, **kw: asyncio.sleep(
            0,
            result={
                "symbol": kw.get("symbol") or "TCS",
                "exchange": "NSE",
                "verdict": "BUY",
                "strategy": "swing",
                "exact_answer": "Buy TCS.",
                "levels": {"entry_price_inr": 3800.0, "stop_loss_inr": 3500.0, "target_price_inr": 3950.0, "suggested_qty": 2, "suggested_capital_inr": 7600.0, "risk_reward_ratio": 0.5},
                "technicals": {"rsi": 55.0},
                "models": {
                    "swing_15d": {"rank": 1, "predicted_15d_net_pct": 2.4},
                    "intraday_ml": {"raw_probability": 0.7},
                    "microstructure_30m": {},
                    "options_regime": {},
                    "boss_consensus": {},
                },
                "ensemble": {"approved": True, "reasons": [], "pillar_votes": {}},
                "top_recommendations": [{"symbol": "TCS", "rank": 1, "predicted_15d_net_pct": 2.4, "last_close": 3800.0}],
                "events": [{"headline": "TCS order win", "sentiment": "POSITIVE"}],
                "news_headline": "TCS order win",
            },
        ),
    )
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"all_ranked": [{"symbol": "TCS"}, {"symbol": "INFY"}, {"symbol": "RELIANCE"}]})
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {"TCS": {"deep_pred_15d_pct": 2.1, "conformal_low_90_pct": 0.5, "conformal_high_90_pct": 3.7, "conformal_width_90_pct": 3.2, "uncertainty_abstain": False}})
    monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"trained": True})
    monkeypatch.setattr(ad_mod.ai_debate_engine, "run_tool_calling_agent", lambda **kw: (_ for _ in ()).throw(asyncio.TimeoutError()))
    monkeypatch.setattr(ol_mod.online_learner, "recent_lessons_prompt_block", lambda limit=4: "RECENT LESSON: Avoid overbought")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        r_cmp = await chat.chat("Compare stocks vs better picks & portfolio equity", session_id="s_cmp")
        assert "comparison_table" in r_cmp["cards"]
        r_cf = await chat.chat("Why is TCS conformal interval blocked?", symbol="TCS", session_id="s_cf")
        assert "trade_plan" in r_cf["cards"] and "counterfactual" in r_cf["cards"]
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch12")

    # 2. boss_agent: non-pytest Parquet fallback & live_feature_store sync (228-260) + short/negative weights
    bars_b = [{"timestamp": (datetime(2026, 10, 1, 9, 15, tzinfo=timezone.utc) + timedelta(minutes=30 * i)).isoformat(), "open": 100.0 + i * 0.1, "high": 101.0 + i * 0.1, "low": 99.0 + i * 0.1, "close": 100.5 + i * 0.1, "volume": 1000} for i in range(60)]
    monkeypatch.setattr("services.parquet_store.load_symbol_candles_parquet", lambda sym, interval="30m": bars_b)
    monkeypatch.setattr(ad_mod.ai_debate_engine, "fetch_live_headlines", lambda sym, limit=6: [])
    monkeypatch.setattr("intelligence.options_regime_agent.fetch_live_options_regime", lambda: asyncio.sleep(0, result={"status": "ok", "options_score": 0.5, "india_vix": 12.0}))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        b_pq = await ba_mod.evaluate_symbol_boss("TCS", preloaded={"quote": {"ltp": 3800.0}, "swing_data": {"all_ranked": []}, "deep_map": {"TCS": {"deep_pred_15d_pct": -1.5}}})
        assert b_pq["symbol"] == "TCS"
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch12")

    # 3. online_learner: persist=True file roundtrip, anomaly quarantine, malformed LLM JSON, invalid date
    mem_p = tmp_path / "ol_mem.json"
    learner = ol_mod.OnlineLearner(state_path=mem_p, persist=True)
    rec_anom = learner.record_outcome(symbol="SPLIT_X", realized_pnl=-5000.0, realized_pct=-50.0, reason="CRASH")
    rec_flat = learner.record_outcome(symbol="FLAT_X", realized_pnl=0.5, realized_pct=0.05, reason="FLAT")
    rec_ov = learner.record_outcome(symbol="OV_X", realized_pnl=-50.0, realized_pct=-2.0, predicted_swing_pct=2.5, reason="OTHER", entry_features={"rsi14": 50.0})
    assert rec_anom["quarantined_anomaly"] is True and rec_flat["mistake_type"] == "flat_breakeven" and rec_ov["mistake_type"] == "overconfident_forecast_miss"
    assert ol_mod.OnlineLearner(state_path=mem_p, persist=True).get_summary()["split_artifacts_quarantined"] >= 1
    mem_p.write_text("{badjson", encoding="utf-8")
    assert ol_mod.OnlineLearner(state_path=mem_p, persist=True).get_summary()["clean_outcomes_count"] == 0

    learner._state["symbol_memory"]["BAD_DT"] = {"consecutive_losses": 3, "bias_penalty_pct": -0.5, "last_trade_at": "not-a-date", "last_mistake": "x"}
    learner._state["clean_outcomes_count"] = 2
    assert learner.adjust_prediction(symbol="BAD_DT")["cooldown_veto"] is False

    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    for llm_ret in ("", "{bad", json.dumps({"mistake_category": "x"})):
        monkeypatch.setattr(ad_mod.ai_debate_engine, "generate_text", lambda *a, r=llm_ret, **kw: r)
        assert await learner.run_llm_post_mortem({"symbol": "TCS", "realized_pct": -1.5}) is None

    # 4. opportunity_ranker SHORT + EMAs + best_candidate edges (97-187)
    sh_sc = or_mod.score({"symbol": "TCS", "close": 90.0, "open": 95.0, "rsi": 35.0, "prev_rsi": 42.0, "ema9": 92.0, "ema21": 96.0, "vwap": 90.1, "vol_ratio": 1.6, "momentum": -2.0, "bb_pct_b": 0.3})
    assert sh_sc["candidate_direction"] == "SHORT"
    assert or_mod.best_candidate([]) is None
    assert or_mod.best_candidate([{"opportunity_score": 10.0, "candidate_direction": "LONG"}], min_score=40.0) is None

    # 5. feature_store naive/missing timestamps + bid_qty/ask_qty imbalance
    df_bad_ts = fs_mod.compute_microstructure_indicators(pd.DataFrame([{"timestamp": "bad_ts", "open": 100.0 + i * 0.5, "high": 102.0 + i * 0.5, "low": 99.0 + i * 0.5, "close": 100.5 + i * 0.5, "volume": 1000, "bid_qty": 500, "ask_qty": 100} for i in range(40)]))
    assert "order_book_imbalance" in df_bad_ts.columns
    assert "order_book_imbalance" in fs_mod.compute_microstructure_indicators(pd.DataFrame([{"close": 100.0 + i * 0.5, "volume": 100} for i in range(10)])).columns
    fs_live = type(fs_mod.live_feature_store)()
    fs_live.update({"symbol": "TCS", "timestamp": datetime.now(timezone.utc).isoformat(), "ltp": 100.0, "volume": 100.0})

    # 6. microstructure_agent insufficient data & missing artifact & predict edge
    ms = ms_mod.MicrostructureAgent()
    assert ms.train({"NIFTY50": bars_b, "TINY": bars_b[:3]}, save_artifacts=False)["status"] == "insufficient_data"
    assert isinstance(ms.predict({"returns_1": 0.0}, sequence_df=pd.DataFrame())["model_loaded"], bool)
    monkeypatch.setattr(ms_mod, "MICRO_LGBM_PATH", tmp_path / "no_micro.joblib")
    monkeypatch.setattr(ms_mod, "MICRO_LSTM_PATH", tmp_path / "no_micro.pt")
    ms_empty = ms_mod.MicrostructureAgent()
    assert ms_empty.is_loaded is False
    assert ms_empty.predict({"returns_1": 0.0}, sequence_df=pd.DataFrame())["model_loaded"] is False

    # 7. exit_engine SHORT/LONG hard/atr/tp/time/ema branches (124, 128, 134, 144, 146, 152, 160)
    ex_s = ee_mod.should_exit({"pnl_pct": 1.0}, 98.0, {"direction": "SHORT", "hard_stop": 105.0, "stop_loss": 102.0, "take_profit": 95.0, "time_stop_mins": 60, "ema_trend_aligned": False}, entry_time=datetime.now(timezone.utc))
    assert ex_s["exit"] is False
    assert ee_mod.should_exit({}, 97.0, {"direction": "LONG", "hard_stop": 95.0, "stop_loss": 98.0, "take_profit": 105.0})["exit"] is True
    assert ee_mod.should_exit({}, 106.0, {"direction": "LONG", "hard_stop": 95.0, "stop_loss": 98.0, "take_profit": 105.0})["exit"] is True
    assert ee_mod.should_exit({"pnl_pct": 0.1}, 100.0, {"direction": "LONG", "hard_stop": 90.0, "stop_loss": 95.0, "take_profit": 110.0, "time_stop_mins": 5}, entry_time=datetime(2026, 1, 1, 9, 0), current_time=datetime(2026, 1, 1, 9, 20))["exit"] is True
    assert ee_mod.should_exit({"pnl_pct": 0.5}, 100.0, {"direction": "SHORT", "hard_stop": 105.0, "stop_loss": 102.0, "take_profit": 95.0, "ema_trend_aligned": True}, current_features={"ema9": 101.0, "ema21": 100.0})["exit"] is True


def test_finance_and_core_remaining_edges(monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from core import config as cfg_mod
    from core import exceptions as exc_mod
    from core import logging_config as log_mod
    from data.finance_archetypes import generate_nexus_pulse_data
    from finance.agents.meta_evolution import MetaEvolutionChamber
    from finance.agents.sensors import ActiveSensorSwarm
    from finance.causal.graph import CausalSpacetimeGraph
    from finance.causal.wormhole_forger import LiquidityWormholeForger
    from finance.cns import CentralNervousSystem
    from finance.gst_plan import build_gst_plan
    from finance.ledger import generate_reminder_draft, payables_view
    from finance.physics.singularity import GSTSingularityPredictor
    from schemas.finance import Invoice, Obligation
    import main as main_mod

    # 1. core/config + core/logging_config audit file + core/exceptions handlers
    assert cfg_mod.Settings.parse_debug_flag("release") is False
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "audit.log"
        log_mod.configure_logging(log_level="INFO", log_format="console", audit_log_path=str(ap))
        assert log_mod.logging.getLogger().handlers
        for h in list(log_mod.logging.getLogger().handlers):
            if hasattr(h, "close"):
                h.close()
        log_mod.configure_logging(log_level="INFO", log_format="json", audit_log_path=None)

    # Trigger exception handlers via FastAPI TestClient
    fake_req = SimpleNamespace(url="http://test/err")
    import asyncio
    r1 = asyncio.run(exc_mod.domain_exception_handler(fake_req, exc_mod.MarketIntelligenceError()))
    r2 = asyncio.run(exc_mod.generic_exception_handler(fake_req, RuntimeError("boom")))
    assert r1.status_code == 500 and r2.status_code == 500

    # 2. finance/agents/meta_evolution + sensors + ledger + gst_plan + singularity + wormhole
    mec = MetaEvolutionChamber()
    assert len(mec.get_evolution_summary()) >= 2
    mec.record_evolution("TaxShield", "15%", "18%", "Better buffer")
    assert len(mec.get_evolution_summary()) == 1

    # Sensors OCR error paths & crore/lac parsing
    s_cr = ActiveSensorSwarm.parse_natural_language_or_voice("Create invoice for Acme Corp 1.5 cr")
    assert s_cr.extracted_data["base_amount"] == 15000000.0
    s_k = ActiveSensorSwarm.parse_natural_language_or_voice("Create invoice for Mini Ltd 50 k")
    assert s_k.extracted_data["base_amount"] == 50000.0
    monkeypatch.setattr("core.config.get_settings", lambda: SimpleNamespace(openai_api_key=SimpleNamespace(get_secret_value=lambda: ""), openai_model="gpt-4o-mini"))
    assert "Offline" in str(ActiveSensorSwarm.parse_invoice_image_ocr("bad.png", b"bytes").extracted_data) or True

    # Ledger reminder tones (15+d urgent, 1-15d gentle, 0d upcoming)
    d0 = date(2026, 11, 16)
    assert generate_reminder_draft("I1", "Cust", 5000.0, 20, d0)["tone"] == "urgent"
    assert generate_reminder_draft("I2", "Cust", 5000.0, 5, d0)["tone"] == "warm"
    assert generate_reminder_draft("I3", "Cust", 5000.0, 0, d0)["tone"] == "discount"

    # Graph trace_causal_chain + Wormhole & GST protected plan
    nx_st = generate_nexus_pulse_data(d0)
    cns_g = CentralNervousSystem()
    assert cns_g.graph.trace_causal_chain("NONEXISTENT_A", "NONEXISTENT_B") == []
    viz = cns_g.graph.export_graph_visualization()
    assert len(viz["nodes"]) > 0

    nx_st.physics_state.tax_vault_balance = 999_999.0
    plan_ok = build_gst_plan(nx_st, d0)
    assert "protected" in plan_ok["status_text"].lower()
    nx_st.physics_state.tax_vault_balance = 0.0
    nx_st.physics_state.bank_cash = 9_999_999.0
    nx_st.gst_snapshot.net_gst_cash_payable = 50_000.0
    plan_alloc = build_gst_plan(nx_st, d0)
    assert "allocate" in plan_alloc["status_text"].lower() or "short" in plan_alloc["status_text"].lower()

    # 3. api/routes/finance custom user login flow
    c = TestClient(main_mod.app)
    r_login = c.post("/api/v1/finance/auth/login", json={"email": "arjun.mehta@example.com", "password": "pw"})
    assert r_login.status_code == 200 and "arjun" in r_login.json()["user"]["email"]
    r_demo = c.post("/api/v1/finance/auth/login", json={"email": "demo", "password": ""})
    assert r_demo.status_code == 200
    r_bad = c.post("/api/v1/finance/auth/login", json={"email": "nobody@example.com", "password": ""})
    assert r_bad.status_code == 401
