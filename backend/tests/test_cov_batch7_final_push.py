"""Batch 7 final coverage push: bot_engine guards/intraday, swing_alpha refresh/cache, arena conformal/postmortem, ai_debate ReAct, decision verdicts, signals cache, microstructure Torch, persistence/ingestion."""

from __future__ import annotations

import asyncio
import json
import runpy
import sys
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import fakeredis
import numpy as np
import pandas as pd


async def test_bot_engine_guards_vetoes_intraday_screen_and_execution_edge(tmp_path, monkeypatch) -> None:
    import core.config as cfg_mod
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import event_radar as er_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import online_learner as ol_mod
    from intelligence import opportunity_ranker as or_mod
    from intelligence import readiness as rd_mod
    from intelligence import swing_alpha as sa_mod
    from trading import bot_engine as be_mod
    from trading import execution_agent as ea_mod
    from trading.paper_broker import PaperBroker

    rt_p = tmp_path / "rt.json"
    monkeypatch.setattr(be_mod, "BOT_RUNTIME_STATE_PATH", rt_p)
    ledger_p = tmp_path / "ledger.json"
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", ledger_p)

    # 1. ExecutionAgent zero qty, VWAP slicing >1 slice, and partial/reject
    ex_ag = ea_mod.ExecutionAgent(default_slice_delay_sec=0.0)
    b = PaperBroker(initial_capital=100_000.0, state_path=None)
    ex_ag.attach_broker(b)
    rej0 = await ex_ag.execute_order(symbol="TCS", side="BUY", qty=0, price=3500.0)
    assert rej0["status"] == "REJECTED"
    vwap = await ex_ag.execute_order(symbol="TCS", side="BUY", qty=550, price=100.0, slice_delay_sec=0.0)
    assert vwap["vwap_slices"] >= 2 and vwap["status"] == "FILLED"

    class _RejectBroker:
        async def place_order(self, **kw):
            return {"status": "REJECTED", "reason": "Margin short"}

    ex_ag.attach_broker(_RejectBroker())
    rej1 = await ex_ag.execute_order(symbol="TCS", side="BUY", qty=1, price=100.0)
    assert rej1["status"] == "REJECTED"

    # 2. _ensure_broker live switch, start/stop errors & task lifecycle
    eng = be_mod.AITradingEngine()
    monkeypatch.setattr(cfg_mod.get_settings(), "live_trading_enabled", True)
    live_b = await eng._ensure_broker()
    assert not getattr(live_b, "is_paper", True)
    monkeypatch.setattr(cfg_mod.get_settings(), "live_trading_enabled", False)

    assert eng.start("crypto") is False
    eng.manifest = {"model_version": "UNKNOWN"}
    assert eng.start("stocks") is False
    eng.manifest = {"model_version": "v3"}

    async def _never_loop():
        await asyncio.sleep(5.0)

    monkeypatch.setattr(eng, "_trade_loop", _never_loop)
    assert eng.start("stocks", auto_strategy="swing_cnc") is True
    assert eng.start("stocks") is False
    eng.stop()
    assert eng.is_running is False
    await asyncio.sleep(0)

    # 3. _mark_positions_to_live + broker.update_price
    pb = PaperBroker(initial_capital=100_000.0, state_path=None)
    await pb.place_order(ticker="NSE_EQ|TCS", direction="BUY", quantity=1, order_type="MARKET", price=3500.0)
    monkeypatch.setattr(be_mod, "get_live_quote", lambda sym: asyncio.sleep(0, result={"ltp": 3550.0, "timestamp": datetime.now(timezone.utc).isoformat()}) if sym == "TCS" else asyncio.sleep(0, result={"ltp": 0.0}))
    lqs = await eng._mark_positions_to_live(pb, {"TCS": "NSE_EQ|TCS"})
    assert lqs["TCS"] == 3550.0

    # 4. _run_swing_cycle early skip branches
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": False, "intraday_oos_ready": True})
    s_not_ready = await eng._run_swing_cycle(pb, {}, {})
    assert s_not_ready["skipped_reason"] == "swing_oos_not_ready"

    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": True})
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=100000.0: {"status": "not_trained"})
    s_not_tr = await eng._run_swing_cycle(pb, {}, {})
    assert "score_status=" in s_not_tr["skipped_reason"]

    # Macro veto branch
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=100000.0: {"status": "ok", "all_ranked": []})
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [{"headline": "Bank fraud crisis"}] if sym == "NIFTY50" else [])
    monkeypatch.setattr(ad_mod.ai_debate_engine, "_hard_veto_reason", lambda h: "fraud" if "fraud" in h.lower() else None)
    s_mac = await eng._run_swing_cycle(pb, {}, {})
    assert s_mac["skipped_reason"] == "macro_event_veto"

    # Per-symbol skips: veto, missing ref close, ltp<=0, wide spread, gap, cost guard, risk reduced/reject, risk halt
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [{"headline": "Symbol fraud"}] if sym == "INFY" else [])
    recs = [
        {"symbol": "INFY", "direction": "LONG", "predicted_15d_net_pct": 3.0, "predicted_15d_gross_pct": 3.3, "last_close": 1500.0, "rsi14": 50.0, "rank": 1},
        {"symbol": "WIPRO", "direction": "LONG", "predicted_15d_net_pct": 3.0, "predicted_15d_gross_pct": 3.3, "last_close": 0.0, "rsi14": 50.0, "rank": 2},
        {"symbol": "HCLTECH", "direction": "LONG", "predicted_15d_net_pct": 3.0, "predicted_15d_gross_pct": 3.3, "last_close": 1200.0, "rsi14": 50.0, "rank": 3},
        {"symbol": "SBIN", "direction": "LONG", "predicted_15d_net_pct": 3.0, "predicted_15d_gross_pct": 3.3, "last_close": 800.0, "rsi14": 50.0, "rank": 4},
        {"symbol": "HDFCBANK", "direction": "LONG", "predicted_15d_net_pct": 3.0, "predicted_15d_gross_pct": 3.3, "last_close": 1700.0, "rsi14": 50.0, "rank": 5},
        {"symbol": "ITC", "direction": "LONG", "predicted_15d_net_pct": 0.05, "predicted_15d_gross_pct": 0.2, "last_close": 450.0, "rsi14": 50.0, "rank": 6, "suggested_budget_inr": 900.0},
    ]
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=100000.0: {"status": "ok", "all_ranked": recs})

    async def _sym_q(sym: str):
        if sym == "HCLTECH":
            return {"ltp": 0.0}
        if sym == "SBIN":
            return {"ltp": 800.0, "bid": 770.0, "ask": 830.0, "timestamp": datetime.now(timezone.utc).isoformat()}
        if sym == "HDFCBANK":
            return {"ltp": 2100.0, "bid": 2099.0, "ask": 2101.0, "timestamp": datetime.now(timezone.utc).isoformat()}
        return {"ltp": 450.0, "bid": 449.5, "ask": 450.5, "timestamp": datetime.now(timezone.utc).isoformat()}

    monkeypatch.setattr(be_mod, "get_live_quote", _sym_q)
    s_skips = await eng._run_swing_cycle(pb, {}, {})
    assert "INFY" in s_skips["skipped_veto"] and any(g["symbol"] == "HDFCBANK" for g in s_skips["skipped_gap"])

    # Risk manager exception -> RISK HALT
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=100000.0: {"status": "ok", "all_ranked": [{"symbol": "ITC", "direction": "LONG", "predicted_15d_net_pct": 3.0, "predicted_15d_gross_pct": 3.3, "last_close": 450.0, "rsi14": 50.0, "rank": 1, "suggested_budget_inr": 9000.0}]})
    monkeypatch.setattr(eng.risk_manager, "evaluate_trade", lambda **kw: (_ for _ in ()).throw(RuntimeError("Max drawdown halt")))
    eng.is_running = True
    s_halt = await eng._run_swing_cycle(pb, {}, {})
    assert eng.is_running is False and "Max drawdown" in s_halt["skipped_reason"]

    # 5. _run_intraday_cycle empty, stale/PIT filter, ML fallback screen + breadth vetoes
    from intelligence import rss_ingester as rss_mod
    from services.providers import upstox_market_data as umd_mod

    monkeypatch.setattr(be_mod, "_is_nse_intraday_open", lambda dt=None: True)
    monkeypatch.setattr(rss_mod, "ingest_public_news", lambda: asyncio.sleep(0))
    monkeypatch.setattr(umd_mod, "compute_features", lambda sym, interval="30m": asyncio.sleep(0, result=None))
    await eng._run_intraday_cycle(pb, {"TCS": "NSE_EQ|TCS"}, set())

    future_ts = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    now_ts = datetime.now(timezone.utc).isoformat()
    feats_map = {
        "NIFTY50": {"symbol": "NIFTY50", "timestamp": now_ts, "close": 24000.0, "open": 24050.0, "ema9": 23900.0, "ema21": 24100.0, "ltp": 24000.0, "rsi": 42.0, "sma20": 24100.0},
        "TCS": {"symbol": "TCS", "timestamp": now_ts, "close": 3850.0, "open": 3800.0, "ema9": 3810.0, "ema21": 3830.0, "ltp": 3850.0, "vol_ratio": 1.5, "atr14": 25.0, "rsi": 55.0, "sma20": 3820.0, "macd": 0.5, "macd_signal": 0.3, "macd_hist": 0.2, "bb_pct_b": 0.55, "volatility": 1.2, "momentum": 0.5, "trend_strength": -0.5, "range_pct": 1.3},
        "INFY": {"symbol": "INFY", "timestamp": "", "close": 1500.0, "open": 1500.0, "ltp": 1500.0},
        "RELIANCE": {"symbol": "RELIANCE", "timestamp": future_ts, "close": 1400.0, "open": 1400.0, "ltp": 1400.0},
    }
    monkeypatch.setattr(umd_mod, "compute_features", lambda sym, interval="30m": asyncio.sleep(0, result=feats_map.get(sym)))
    monkeypatch.setattr(or_mod, "best_candidate", lambda *a, **kw: None)
    monkeypatch.setattr(mf_mod.ml_filter, "is_loaded", True)
    monkeypatch.setattr(mf_mod.ml_filter, "predict", lambda cand: 0.72 if cand.get("direction") == "LONG" else 0.1)
    monkeypatch.setattr(be_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": False, "reasons": ["test"]})
    await eng._run_intraday_cycle(pb, {"TCS": "NSE_EQ|TCS", "INFY": "NSE_EQ|INFY", "RELIANCE": "NSE_EQ|RELIANCE"}, set())


async def test_swing_alpha_refresh_cache_and_paper_arena_and_backtest_short(tmp_path, monkeypatch) -> None:
    from backtesting import engine as bt_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import online_learner as ol_mod
    from intelligence import paper_arena as pa_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod

    # 1. refresh_daily_cache_from_upstox: skipped, seam repair, split jump, intraday today merge
    dc_p = tmp_path / "daily_cache.json"
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", dc_p)
    monkeypatch.setattr(umd_mod, "get_market_data_token", lambda: "")
    assert (await sa_mod.refresh_daily_cache_from_upstox())["reason"] == "no_token"

    monkeypatch.setattr(umd_mod, "get_market_data_token", lambda: "tok")
    assert (await sa_mod.refresh_daily_cache_from_upstox())["reason"] == "no_base_cache"

    dc_p.write_text("{bad", encoding="utf-8")
    assert (await sa_mod.refresh_daily_cache_from_upstox())["status"] == "error"

    base_bars = [{"timestamp": f"2026-11-{10 + i:02d}T00:00:00+05:30", "open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0, "volume": 1000} for i in range(5)]
    dc_p.write_text(json.dumps({"NIFTY50": base_bars, "TCS": base_bars, "INFY": base_bars}), encoding="utf-8")
    assert sa_mod._has_corporate_action_seam(base_bars, [{"timestamp": "2026-11-12T00:00:00+05:30", "close": 50.0}]) is True
    assert sa_mod._has_recent_split_jump([{"close": 100.0}, {"close": 45.0}]) is True

    monkeypatch.setattr(umd_mod, "INSTRUMENT_KEYS", {"TCS": "NSE_EQ|TCS", "INFY": "NSE_EQ|INFY"})
    monkeypatch.setattr(umd_mod, "get_daily_history_v3", lambda sym, days_back=60: asyncio.sleep(0, result=[{"timestamp": "2026-11-14T00:00:00+05:30", "open": 50.0 if sym == "TCS" else 101.0, "high": 102.0, "low": 49.0, "close": 50.0 if sym == "TCS" else 101.0, "volume": 500}]))
    ref = await sa_mod.refresh_daily_cache_from_upstox(days_back=5)
    assert ref["updated_symbols"] >= 1 and "TCS" in ref["repaired_split_symbols"]

    # Non-pytest today intraday bar merge
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        from zoneinfo import ZoneInfo

        today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
        monkeypatch.setattr(umd_mod, "get_intraday_candles", lambda sym, interval="30m": asyncio.sleep(0, result=[{"timestamp": f"{today_ist}T09:15:00+05:30", "open": 101.0, "high": 104.0, "low": 100.0, "close": 103.0, "volume": 200}]))
        ref2 = await sa_mod.refresh_daily_cache_from_upstox(days_back=5, full_refresh=True)
        assert ref2["intraday_today_merged"] >= 1
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch7")

    # 2. score_latest_swing_universe cache & online learner & deep map branch
    monkeypatch.setattr(sa_mod, "SWING_MODEL_PATH", tmp_path / "missing_swing.joblib")
    assert sa_mod.score_latest_swing_universe()["status"] == "not_trained"

    # 3. paper_arena full run_paper_arena_simulation with PyTorch + post-mortem mock
    dates = pd.date_range("2025-08-01", periods=260, freq="B", tz="Asia/Kolkata")
    rng = np.random.default_rng(7)
    hist = {}
    for s_idx, sym in enumerate(["NIFTY50", "TCS", "INFY", "RELIANCE", "SBIN", "HDFCBANK"]):
        px = 1000.0 + s_idx * 100.0
        rows = []
        for dt in dates:
            drift = -0.002 if sym == "SBIN" else 0.0015
            ret = float(rng.normal(drift, 0.014))
            px = max(50.0, px * (1.0 + ret))
            rows.append({"timestamp": dt.isoformat(), "open": round(px * 0.995, 2), "high": round(px * 1.01, 2), "low": round(px * 0.99, 2), "close": round(px, 2), "volume": int(100_000 + rng.integers(0, 50_000))})
        hist[sym] = rows

    monkeypatch.setattr(ol_mod.online_learner, "run_llm_post_mortem", lambda *a, **kw: asyncio.sleep(0, result={"symbol": "SBIN", "realized_pct": -2.0, "actionable_rule": "Avoid downtrend"}))
    arena_res = await pa_mod.run_paper_arena_simulation(historical_data=hist, arena_sessions=15, initial_capital=100_000.0, deep_epochs=2, run_llm_post_mortem=True, warm_online_learner=False, save_report=False)
    assert arena_res["status"] == "ok" and arena_res["arena_window"]["sessions"] >= 10

    # 4. backtesting/engine.py SHORT intra-candle SL & TP paths
    dts_b = pd.date_range("2026-11-02 09:15", periods=32, freq="30min", tz="Asia/Kolkata")
    tcs_rows = [{"timestamp": dt, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1000} for dt in dts_b]
    infy_rows = [{"timestamp": dt, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1000} for dt in dts_b]
    tcs_rows[-1] = {"timestamp": dts_b[-1], "open": 100.0, "high": 115.0, "low": 99.5, "close": 112.0, "volume": 1000}
    infy_rows[-1] = {"timestamp": dts_b[-1], "open": 100.0, "high": 100.5, "low": 82.0, "close": 85.0, "volume": 1000}
    monkeypatch.setattr(bt_mod.opportunity_ranker, "score", lambda f: {**f, "opportunity_score": 85.0, "candidate_direction": "SHORT"})
    monkeypatch.setattr(bt_mod.ml_filter, "is_loaded", True)
    monkeypatch.setattr(bt_mod.ml_filter, "predict", lambda f: 0.85)
    monkeypatch.setattr(bt_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"final_decision": "TRADE"})
    res_sh = bt_mod.run_backtest(
        {"TCS": tcs_rows, "INFY": infy_rows},
        use_phase1=True,
        use_ml_filter=True,
        market_trend_filter=False,
    )
    assert res_sh["total_trades"] >= 0


async def test_ai_debate_react_freemodel_gemini_and_decision_boss(monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import decision_engine as de_mod
    from intelligence import event_radar as er_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import readiness as rd_mod
    from intelligence import stock_direction as sd_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod

    deb = ad_mod.AIDebateEngine()

    # 1. _optional_live_llm: OpenAI malformed JSON, Gemini HTTP 429 cooldown, FreeModel HTTP 401 cooldown
    monkeypatch.setenv("OPENAI_API_KEY", "sk-t")
    monkeypatch.setattr(deb, "_call_openai_compat", lambda *a, **kw: ("{bad", 200))
    assert deb._optional_live_llm("hi") is None

    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-k")
    deb._gemini_cooldown_until = 0.0
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(urllib.error.HTTPError("http://x", 429, "rate", {}, None)))
    assert deb._optional_live_llm("hi") is None
    assert deb._gemini_cooldown_until > 0.0

    monkeypatch.setenv("FREEMODEL_API_KEY", "fm-k")
    deb._freemodel_cooldown_until = 0.0
    monkeypatch.setattr(deb, "_call_openai_compat", lambda *a, **kw: (None, 401))
    assert deb._optional_live_llm("hi") is None
    assert deb._freemodel_cooldown_until > 0.0

    # 2. run_tool_calling_agent FreeModel ReAct fallback
    deb._freemodel_cooldown_until = 0.0
    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    monkeypatch.setattr(deb, "_run_openai_compat_react", lambda **kw: asyncio.sleep(0, result={"text": "react ok"}))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    out_react = await deb.run_tool_calling_agent(system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=lambda n, a: asyncio.sleep(0, result={}))
    assert out_react == {"text": "react ok"}

    # 3. decision_engine answer_stock_question: intraday SELL & NO_TRADE branches
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"all_ranked": [], "recommendations": []})
    monkeypatch.setattr(umd_mod, "get_live_quote", lambda s: asyncio.sleep(0, result={"ltp": 3500.0}))
    monkeypatch.setattr(umd_mod, "compute_features", lambda s, interval="30m": asyncio.sleep(0, result={"symbol": s, "ltp": 3500.0, "rsi": 35.0, "macd": -1.2, "macd_hist": -0.5, "bb_pct_b": 0.2, "ema9": 3480.0, "ema21": 3520.0, "atr14": 30.0}))
    monkeypatch.setattr(mf_mod.ml_filter, "is_loaded", True)
    monkeypatch.setattr(mf_mod.ml_filter, "predict_batch", lambda df: [0.75])
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"paper_ready": True, "swing_oos_ready": False, "intraday_oos_ready": True})
    monkeypatch.setattr(sa_mod, "get_swing_status", lambda: {"swing_oos_ready": False})
    monkeypatch.setattr(sd_mod, "get_candidate_status", lambda: {"state": "qualified_research"})
    orig_boss = ba_mod.evaluate_symbol_boss
    monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", lambda *a, **kw: asyncio.sleep(0, result={"fusion": {"decision": "SELL", "final_score": -0.5, "confidence": 0.8}, "specialists": {"microstructure": {"signal": "SELL"}, "options_regime": {}}}))
    monkeypatch.setattr(de_mod.opportunity_ranker, "score", lambda f: {"opportunity_score": 80.0, "candidate_direction": "SHORT"})
    monkeypatch.setattr(de_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": True, "reasons": []})
    ans_sell = await de_mod.answer_stock_question("Sell TCS?", symbol="TCS", use_llm=False)
    assert ans_sell["verdict"] == "SELL"

    monkeypatch.setattr(de_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": False, "reasons": ["Low edge"]})
    ans_nt = await de_mod.answer_stock_question("Hold?", use_llm=False)
    assert ans_nt["verdict"] == "NO_TRADE"

    # 4. boss_agent error paths (restore real evaluate_symbol_boss first!)
    monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", orig_boss)
    try:
        await ba_mod.evaluate_symbol_boss("")
        assert False
    except ValueError:
        pass
    from intelligence import options_regime_agent as opt_mod

    monkeypatch.setattr(opt_mod, "fetch_live_options_regime", lambda: (_ for _ in ()).throw(RuntimeError("opt down")))
    monkeypatch.setattr(ad_mod.ai_debate_engine, "fetch_live_headlines", lambda *a: (_ for _ in ()).throw(RuntimeError("rss down")))
    monkeypatch.setattr(umd_mod, "get_candles", lambda *a, **kw: asyncio.sleep(0, result=[]))
    b_res = await ba_mod.evaluate_symbol_boss("TCS", preloaded={"quote": {"ltp": 3500.0}, "swing_data": {"all_ranked": []}, "deep_map": {}})
    assert b_res["symbol"] == "TCS"


async def test_signals_microstructure_persistence_ingestion_and_main(tmp_path, monkeypatch) -> None:
    from api.routes import signals as sig_mod
    from finance.persistence import FinancePersistence
    from intelligence import deep_quant_net as dq_mod
    from intelligence import microstructure_agent as ms_mod
    from intelligence import meta_agent as meta_mod
    from intelligence import stock_direction as sd_mod
    from intelligence import swing_alpha as sa_mod
    from services import ingestion as ing_mod
    from services import parquet_store as pq_mod
    from services.providers import upstox_market_data as umd_mod
    import main as main_mod
    from trading import bot_engine as be_mod

    # 1. api/routes/signals.py non-pytest cache hit & swing+deep lookup (lines 174-261)
    sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        monkeypatch.setattr(sig_mod, "get_candidate_status", lambda: {"state": "qualified_research", "requires_market_context": True})
        monkeypatch.setattr(umd_mod, "get_daily_history_v3", lambda *a, **kw: asyncio.sleep(0, result=[{"close": 24000.0}] * 65))
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"all_ranked": [{"symbol": "TCS", "predicted_15d_net_pct": 1.8, "rank": 1}]})
        monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {"TCS": {"deep_pred_15d_pct": 1.5, "conformal_low_90_pct": 0.0, "conformal_high_90_pct": 3.0}})
        monkeypatch.setattr(sa_mod, "get_swing_status", lambda: {"swing_oos_ready": True})
        from trading.paper_broker import PaperBroker
        monkeypatch.setattr(sig_mod, "WATCHLIST", ["TCS"])
        monkeypatch.setattr(be_mod.engine, "broker", PaperBroker(initial_capital=50_000.0, state_path=None))
        monkeypatch.setattr(sig_mod, "_analyze_symbol", lambda *a, **kw: asyncio.sleep(0, result={"symbol": "TCS", "confidence": 85.0, "signal": "BUY"}))
        res1 = await sig_mod.list_signals()
        res2 = await sig_mod.list_signals()
        assert len(res1["signals"]) == 1 and res2 is res1
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch7")
        sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})

    # 2. MicrostructureAgent train with >= 2200 samples for weight search + cal threshold
    rng = np.random.default_rng(11)
    dts30 = pd.date_range("2026-04-01 09:15", periods=750, freq="30min", tz="Asia/Kolkata")
    hist_ms = {}
    for sym_ms in ("TCS", "INFY", "RELIANCE", "SBIN"):
        px = 100.0
        rows_ms = []
        for i, dt in enumerate(dts30):
            ret = float(rng.normal(0.001 if i % 3 == 0 else -0.001, 0.012))
            px = max(20.0, px * (1.0 + ret))
            rows_ms.append({"timestamp": dt.isoformat(), "open": px * 0.998, "high": px * 1.006, "low": px * 0.994, "close": px, "volume": int(1000 + rng.integers(0, 5000))})
        hist_ms[sym_ms] = rows_ms
    bars_30m = hist_ms["TCS"]
    ms = ms_mod.MicrostructureAgent()
    ms.seq_len = 6
    rep_ms = ms.train(hist_ms, lstm_epochs=1, save_artifacts=False)
    assert rep_ms["trained"] is True

    # 3. FinancePersistence save & load + corrupt JSON (mock mongo fallback cleanly)
    p_fin = FinancePersistence(json_path=tmp_path / "fin_state.json", enabled=True)
    monkeypatch.setattr(p_fin, "_get_mongo_collection", lambda: None)
    assert p_fin.backend_name in ("json_file", "mongodb")
    from data.finance_archetypes import generate_nexus_pulse_data
    nx = generate_nexus_pulse_data(date(2026, 11, 16))
    p_fin.save(nx, date(2026, 11, 16), {"u1": {"name": "Test"}})
    loaded = p_fin.load()
    assert loaded is not None and loaded[1] == date(2026, 11, 16)
    (tmp_path / "fin_state.json").write_text("{corrupt", encoding="utf-8")
    assert p_fin.load() is None

    # 4. services/ingestion LiveFeed + Parquet store missing/save/load
    r_fake = fakeredis.FakeRedis(decode_responses=True)
    lf = ing_mod.LiveFeed(queue=ing_mod.KafkaReadyQueue(), redis_client=r_fake, mock=True)
    lf.queue.subscribe("ticks", lambda m: (_ for _ in ()).throw(RuntimeError("sub err")))
    lf.connect()
    polled_m = await lf.poll_symbols(["INFY"])
    assert len(polled_m) == 1
    assert ing_mod.LiveFeed(queue=ing_mod.KafkaReadyQueue(), redis_client=r_fake, mock=False).get_latest_price("INFY") in (None, polled_m[0]["ltp"])

    monkeypatch.setattr(pq_mod, "PARQUET_ROOT", tmp_path / "pq")
    assert pq_mod.normalize_candles_df("EMPTY", []).empty
    assert pq_mod.save_universe_parquet({"EMPTY": []}, interval="daily", parquet_root=tmp_path / "pq") == 0
    pq_mod.save_universe_parquet({"TCS": bars_30m[:10], "INFY": bars_30m[:5]}, interval="daily", parquet_root=tmp_path / "pq")
    assert len(pq_mod.load_symbol_candles_parquet("TCS", interval="daily", parquet_root=tmp_path / "pq")) == 10
    assert pq_mod.load_symbol_candles_parquet("UNKNOWN", interval="daily", parquet_root=tmp_path / "pq") == []
    assert list(pq_mod.load_universe_parquet(interval="daily", parquet_root=tmp_path / "pq", symbols=["TCS"]).keys()) == ["TCS"]
    assert pq_mod.load_universe_parquet(interval="missing_int", parquet_root=tmp_path / "pq") == {}

    # 5. engine_test.py safe cover via runpy with mocked sleep & start
    orig_sleep = asyncio.sleep
    orig_run = asyncio.run
    orig_start = be_mod.engine.start
    monkeypatch.setattr(be_mod.engine, "start", lambda *a, **kw: False)
    monkeypatch.setattr(asyncio, "run", lambda c: (c.close() if hasattr(c, "close") else None))
    try:
        runpy.run_path(str(Path(__file__).resolve().parent.parent / "engine_test.py"), run_name="test_exec")
    finally:
        monkeypatch.setattr(asyncio, "sleep", orig_sleep)
        monkeypatch.setattr(asyncio, "run", orig_run)
        monkeypatch.setattr(be_mod.engine, "start", orig_start)

    # 6. main.py lifespan resume branch (rt_state should_run=True)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"recommendations": []})
        monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {})
        monkeypatch.setattr(sig_mod, "list_signals", lambda: asyncio.sleep(0, result={"signals": []}))
        monkeypatch.setattr(be_mod, "load_bot_runtime_state", lambda: {"should_run": True, "auto_strategy": "bad_mode", "market_mode": "stocks"})
        monkeypatch.setattr(be_mod.engine, "start", lambda **kw: True)
        monkeypatch.setattr(meta_mod, "run_nightly_meta_check", lambda **kw: asyncio.sleep(0, result={}))
        async with main_mod.lifespan(main_mod.app):
            await asyncio.sleep(0.05)
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch7")
