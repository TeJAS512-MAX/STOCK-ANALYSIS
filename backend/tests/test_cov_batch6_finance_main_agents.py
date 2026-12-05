"""Batch 6 coverage suite: decision_engine, exit_engine, online_learner, meta_agent, options, ingestion, main lifespan, finance."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from io import BytesIO

import fakeredis
import httpx
import pandas as pd


async def test_decision_engine_cache_fallback_and_question_answering(tmp_path, monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import decision_engine as de_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import event_radar as er_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import options_regime_agent as opt_mod
    from intelligence import readiness as rd_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod

    # 1. _daily_cache_features_fallback missing, valid, ZOMATO alias
    missing_d = tmp_path / "no_daily.json"
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", missing_d)
    assert de_mod._daily_cache_features_fallback("TCS")["ltp"] == 0.0

    daily_p = tmp_path / "daily.json"
    dts = pd.date_range("2026-09-01", periods=60, freq="B", tz="Asia/Kolkata")
    bars = [{"timestamp": dt.isoformat(), "open": 100.0 + i * 0.4 + (1.0 if i % 3 == 0 else -0.5), "high": 102.0 + i * 0.4, "low": 98.5 + i * 0.4, "close": 101.0 + i * 0.4 + (1.0 if i % 3 == 0 else -0.5), "volume": 10000 + i * 10} for i, dt in enumerate(dts)]
    daily_p.write_text(json.dumps({"TCS": bars, "ZOMATO": bars}), encoding="utf-8")
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", daily_p)

    fb_tcs = de_mod._daily_cache_features_fallback("TCS")
    assert fb_tcs["ltp"] > 120.0 and fb_tcs["rsi"] > 50.0
    assert de_mod._daily_cache_features_fallback("ETERNAL")["ltp"] > 120.0

    # 2. resolve_stock_query short token / BSE / unknown
    assert de_mod.resolve_stock_query("What about LT on BSE")[0] == "LT"
    assert de_mod.resolve_stock_query("Infosys setup NSE")[0] == "INFY"

    # 3. answer_stock_question with online feature error fallback + ml_batch + llm synthesis
    async def _err_f(*a, **kw):
        raise RuntimeError("offline")

    async def _zero_q(sym: str):
        return {"ltp": 0.0}

    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"status": "ok", "as_of": "2026-12-04", "nifty_above_sma200": True, "all_ranked": [{"symbol": "TCS", "sector": "IT", "last_close": 3800.0, "predicted_15d_net_pct": 2.4, "predicted_15d_gross_pct": 2.72, "sharpe_20": 1.2, "rsi14": 54.0, "rank": 1}], "recommendations": [{"symbol": "TCS", "sector": "IT", "last_close": 3800.0, "predicted_15d_net_pct": 2.4, "predicted_15d_gross_pct": 2.72, "sharpe_20": 1.2, "rsi14": 54.0, "rank": 1, "suggested_budget_inr": 5000.0}]})
    monkeypatch.setattr(umd_mod, "compute_features", _err_f)
    monkeypatch.setattr(umd_mod, "get_live_quote", _zero_q)
    monkeypatch.setattr(mf_mod.ml_filter, "is_loaded", True)
    monkeypatch.setattr(mf_mod.ml_filter, "predict_batch", lambda df: [0.68])
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {"TCS": {"symbol": "TCS", "deep_pred_15d_pct": 2.1, "conformal_low_90_pct": 0.1, "conformal_high_90_pct": 4.1, "conformal_width_90_pct": 4.0, "uncertainty_abstain": False}})
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [])
    monkeypatch.setattr(ad_mod.ai_debate_engine, "generate_text", lambda *a, **kw: "Grounded TCS summary.")
    monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", lambda **kw: asyncio.sleep(0, result={"fusion": {"decision": "BUY", "final_score": 0.5, "confidence": 0.8}, "specialists": {"microstructure": {"signal": "BUY", "score": 0.4}, "options_regime": {"vix": 14.0}}}))
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"paper_ready": True, "swing_oos_ready": True, "intraday_oos_ready": True})
    monkeypatch.setattr(sa_mod, "get_swing_status", lambda: {"swing_oos_ready": True})
    monkeypatch.setattr(sd_mod_import := __import__("intelligence.stock_direction", fromlist=["get_candidate_status"]), "get_candidate_status", lambda: {"state": "qualified_research"})

    ans_auto = await de_mod.answer_stock_question("", use_llm=True)
    assert ans_auto["symbol"] == "TCS" and ans_auto["auto_selected_top_pick"] is True

    ans = await de_mod.answer_stock_question("Should I buy TCS today?", use_llm=True)
    assert ans["symbol"] == "TCS"
    assert ans["exact_answer"] == "Grounded TCS summary."


async def test_exit_online_learner_meta_options_ingestion_and_main_lifespan(tmp_path, monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod
    from intelligence import exit_engine as ee
    from intelligence import meta_agent as meta
    from intelligence import online_learner as ol
    from intelligence import options_regime_agent as opt
    from services import ingestion as ing
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker
    import main as main_mod

    # 1. exit_engine HARD_STOP, ATR_STOP, ATR_TP, TIME_STOP, EMA_INVALIDATION (SHORT & LONG)
    t_old = datetime.now(timezone.utc) - timedelta(minutes=200)
    t_now = datetime.now(timezone.utc)
    exits_short = {"direction": "SHORT", "hard_stop": 105.0, "stop_loss": 102.0, "take_profit": 95.0, "time_stop_mins": 60, "ema_trend_aligned": True}
    assert "HARD_STOP" in ee.should_exit({"pnl_pct": -5.0}, 106.0, exits_short, entry_time=t_now)["reason"]
    assert "ATR_STOP" in ee.should_exit({"pnl_pct": -3.0}, 103.0, exits_short, entry_time=t_now)["reason"]
    assert "ATR_TP" in ee.should_exit({"pnl_pct": 5.0}, 94.0, exits_short, entry_time=t_now)["reason"]
    assert "TIME_STOP" in ee.should_exit({"pnl_pct": 0.1}, 100.0, exits_short, entry_time=t_old)["reason"]
    assert "EMA_INVALIDATION" in ee.should_exit({"pnl_pct": 2.0}, 98.0, exits_short, current_features={"ema9": 101.0, "ema21": 100.0}, entry_time=t_now)["reason"]
    exits_long = {"direction": "LONG", "hard_stop": 95.0, "stop_loss": 98.0, "take_profit": 105.0, "time_stop_mins": 60, "ema_trend_aligned": True}
    assert "HARD_STOP" in ee.should_exit({"pnl_pct": -5.0}, 94.0, exits_long, entry_time=t_now)["reason"]
    assert "EMA_INVALIDATION" in ee.should_exit({"pnl_pct": 1.0}, 101.0, exits_long, current_features={"ema9": 99.0, "ema21": 100.0}, entry_time=t_now)["reason"]

    # 2. online_learner LLM post-mortem with mocked generate_text + recent_lessons_prompt_block
    learner = ol.OnlineLearner(persist=False)
    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    monkeypatch.setattr(ad_mod.ai_debate_engine, "generate_text", lambda *a, **kw: json.dumps({"mistake_category": "overextended_entry", "root_cause": "Overextended entry", "actionable_rule": "Skip RSI > 68", "block_reentry": False}))
    lesson = await learner.run_llm_post_mortem({"symbol": "TCS", "realized_pct": -1.8, "realized_pnl": -250.0, "reason": "STOP_LOSS"}, {"rsi14": 71.0})
    assert lesson is not None and "Skip RSI > 68" in learner.recent_lessons_prompt_block()

    # 3. meta_agent drift triggers + run_nightly_meta_check auto-retrain
    monkeypatch.setattr(meta, "evaluate_agent_drift", lambda **kw: {"needs_retrain": True, "retrain_triggers": ["swing_profit_factor_drop"], "agents": {"swing_15d_ensemble": {}}})
    monkeypatch.setattr(meta, "snapshot_model_artifacts", lambda **kw: {"version_tag": "snap-1", "files_backed_up": 1})
    import intelligence.training_pipeline as tp_mod
    monkeypatch.setattr(tp_mod, "run_live_training_pipeline", lambda **kw: asyncio.sleep(0, result={"status": "retrained"}))
    monkeypatch.setattr(meta, "META_AUDIT_REPORT_PATH", tmp_path / "meta_audit.json")
    nm = await meta.run_nightly_meta_check(trigger_retrain_if_needed=True, days_back=15)
    assert nm["retrained"] is True and (tmp_path / "meta_audit.json").is_file()

    # 4. options_regime_agent HTTP fetch India VIX + NIFTY option chain
    opt._OPTIONS_CACHE.clear()

    class _OptHttp:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url: str, headers=None, params=None):
            if "option/contract" in url:
                return type("_R", (), {"status_code": 200, "json": lambda s: {"data": [{"expiry": "2026-12-10"}]}})()
            if "option/chain" in url:
                return type("_R", (), {"status_code": 200, "json": lambda s: {"data": [{"strike_price": 25000, "underlying_spot_price": 25010, "call_options": {"market_data": {"oi": 100000, "prev_oi": 90000}, "option_greeks": {"iv": 13.5}}, "put_options": {"market_data": {"oi": 150000, "prev_oi": 120000}, "option_greeks": {"iv": 14.0}}}]}})()
            if "market-quote" in url:
                return type("_R", (), {"status_code": 200, "json": lambda s: {"data": {"NSE_INDEX:India VIX": {"last_price": 13.8}}}})()
            return type("_R", (), {"status_code": 200, "json": lambda s: {"data": {"candles": [["2026-12-04T00:00:00+05:30", 14.0, 14.5, 13.5, 13.8, 0]]}}})()

    monkeypatch.setattr(opt, "_get_headers", lambda: {"Authorization": "Bearer test"})
    monkeypatch.setattr(opt, "_upstox_client", _OptHttp)
    reg = await opt.fetch_live_options_regime()
    assert reg["india_vix"] == 13.8 and reg["pcr"] == 1.5
    assert opt.compute_options_score(pcr=0.65, call_oi_change_pct=25.0, put_oi_change_pct=5.0, india_vix=26.0)[0] == 0.4
    assert opt.compute_options_score(pcr=1.45, call_oi_change_pct=5.0, put_oi_change_pct=25.0, india_vix=15.0)[0] == -0.8
    assert opt.compute_options_score(pcr=1.20, call_oi_change_pct=5.0, put_oi_change_pct=10.0)[0] == 0.25
    assert opt.compute_options_score(pcr=0.60, call_oi_change_pct=10.0, put_oi_change_pct=5.0)[0] == -0.25

    # 5. services.ingestion LiveFeed poll_symbols (Upstox quote + error fallback)
    q_ing = ing.KafkaReadyQueue()
    feed_live = ing.LiveFeed(queue=q_ing, redis_client=fakeredis.FakeRedis(decode_responses=True), mock=False)
    feed_live.connect()
    import services.providers.upstox_market_data as umd_mod
    monkeypatch.setattr(umd_mod, "get_live_quote", lambda s: asyncio.sleep(0, result={"symbol": s, "ltp": 1410.0, "volume": 1000, "bid": 1409.5, "ask": 1410.5}))
    polled = await feed_live.poll_symbols(["RELIANCE"])
    assert len(polled) == 1 and feed_live.get_latest_price("RELIANCE") == 1410.0

    # 6. main.py lifespan non-pytest path with mocked heavy warmup & background scheduler
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    orig_b = be_mod.engine.broker
    try:
        be_mod.engine.broker = PaperBroker(initial_capital=50_000.0, state_path=None)
        import intelligence.swing_alpha as sa_mod
        import intelligence.deep_quant_net as dq_mod
        import api.routes.signals as sig_mod
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"recommendations": []})
        monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {})
        monkeypatch.setattr(sig_mod, "list_signals", lambda: asyncio.sleep(0, result={"signals": []}))
        monkeypatch.setattr(be_mod, "load_bot_runtime_state", lambda: {"should_run": False})

        async with main_mod.lifespan(main_mod.app):
            await asyncio.sleep(0.05)
    finally:
        be_mod.engine.broker = orig_b


def test_finance_cns_sensors_wormhole_state_estimator_and_archetypes(tmp_path, monkeypatch) -> None:
    from data.finance_archetypes import create_user_custom_business, generate_nexus_pulse_data
    from finance.agents.sensors import ActiveSensorSwarm
    from finance.causal.wormhole_forger import LiquidityWormholeForger
    from finance.cns import CentralNervousSystem
    from finance.physics.singularity import SingularityPrediction
    from finance.physics.state_estimator import StateEstimator

    # 1. Custom business & Nexus Pulse archetype
    nx = generate_nexus_pulse_data(date(2026, 11, 16))
    cb = create_user_custom_business("Alpha Traders", "Arjun", "Manufacturing", "Pune", "27AAACA1234A1Z1", 100000.0, 10000.0, 50000.0, date(2026, 11, 25))
    assert nx.business.archetype == "DIGITAL_AGENCY" and cb.business.city == "Pune"

    # 2. StateEstimator across customer profiles & overdue/critical status
    cns = CentralNervousSystem()
    cust_map = {c.id: c for c in cns.state.customers}
    if cns.state.invoices:
        inv0 = cns.state.invoices[0]
        inv0.due_date = date(2026, 8, 1)
        inv0.status = "ISSUED"
    StateEstimator.update_all_invoices(cns.state.invoices, cust_map, date(2026, 11, 16))
    assert any(i.status == "CRITICAL_TRAP" for i in cns.state.invoices)

    # 3. Sensors OCR via mocked OpenAI Vision PNG magic header
    monkeypatch.setattr(
        "core.config.get_settings",
        lambda: type("_S", (), {"openai_api_key": type("_K", (), {"get_secret_value": lambda s: "sk-live-test-key"})(), "openai_model": "gpt-4o-mini"})(),
    )
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: type("_R", (), {"status_code": 200, "json": lambda s: {"choices": [{"message": {"content": json.dumps({"customer_name": "Vision Steel", "base_amount": 42000.0, "gst_rate": 0.18, "invoice_number": "VS-1"})}}]}})(),
    )
    ocr_vis = ActiveSensorSwarm.parse_invoice_image_ocr("inv.png", b"\x89PNG\r\n\x1a\nfakebytes")
    assert ocr_vis.extracted_data["customer_name"] == "Vision Steel"

    # 4. CNS direct sensor intents (bypass assistant.try_answer) -> covers lines 331..850!
    monkeypatch.setattr(cns.assistant, "try_answer", lambda *a, **kw: None)
    for msg in [
        "create invoice for Zenith Infra 2.5 lakh",
        "activate liquidity wormhole now",
        "simulate customer delay",
        "who owes me money",
        "who do i owe money to",
        "can i afford a 5 lakh machine",
        "what is gst accrual wormhole",
        "hello",
        "give me an executive financial summary",
        "how is my money today",
    ]:
        out = cns.process_user_message(msg)
        assert "plain_language_summary" in out

    # Also test LiquidityWormholeForger Step 4 EMI rescheduling
    sing = SingularityPrediction(
        is_singularity_imminent=True,
        singularity_depth=9_999_999.0,
        severity="CRITICAL",
        event_horizon_date=date(2026, 11, 20),
        days_to_event_horizon=4,
        probability_of_default=0.85,
        gst_accrual_trap_component=5_000_000.0,
        causal_root_chains=["Overdue customer receivables"],
        immediate_systemic_consequences=["GST cash deficit"],
        tax_vault_deficit=1_000_000.0,
        explanation="Severe tax gap",
    )
    for o in cns.state.obligations:
        o.is_negotiable = True
    wf = LiquidityWormholeForger.forge_wormhole(
        current_date=date(2026, 11, 16),
        singularity=sing,
        bank_cash=10000.0,
        tax_vault_balance=0.0,
        invoices=cns.state.invoices,
        customers=cns.state.customers,
        obligations=cns.state.obligations,
        gst_snapshot=cns.state.gst_snapshot,
    )
    assert wf is not None and any(s.action_type == "EMI_BALLOON_RESCHEDULING" for s in wf.steps)
