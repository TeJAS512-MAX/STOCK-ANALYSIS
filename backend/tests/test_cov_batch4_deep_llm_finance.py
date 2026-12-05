"""Batch 4 coverage suite: ai_debate, nlp_chat_agent, deep_quant_net, microstructure, swing_alpha, finance."""

from __future__ import annotations

import asyncio
import json
import sys
import types
import urllib.error
from datetime import date, timedelta
from io import BytesIO

import fakeredis
import httpx
import numpy as np
import pandas as pd


async def test_ai_debate_llm_react_news_and_deterministic_branches(monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod

    eng = ad_mod.AIDebateEngine()
    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("OPENAI_API_KEY", "o-key")
    monkeypatch.setenv("FREEMODEL_API_KEY", "fm-key")

    # 1. _call_openai_compat: 200, HTTPError, OSError
    def _urlopen_ok(req, timeout=8.0):
        raw = json.dumps({"choices": [{"message": {"content": "OpenAI reply"}}]}).encode()
        return type("_U", (), {"status": 200, "read": lambda s: raw, "__enter__": lambda s: s, "__exit__": lambda s, *a: False})()

    monkeypatch.setattr(ad_mod.urllib.request, "urlopen", _urlopen_ok)
    txt, st = eng._call_openai_compat("hi", api_key="k", base_url="https://x", model="m", json_mode=True)
    assert txt == "OpenAI reply" and st == 200

    def _urlopen_http_err(req, timeout=8.0):
        raise urllib.error.HTTPError(req.full_url, 429, "rate", {}, BytesIO(b""))

    monkeypatch.setattr(ad_mod.urllib.request, "urlopen", _urlopen_http_err)
    assert eng._call_openai_compat("hi", api_key="k", base_url="https://x", model="m")[1] == 429

    def _urlopen_os_err(req, timeout=8.0):
        raise OSError("conn refused")

    monkeypatch.setattr(ad_mod.urllib.request, "urlopen", _urlopen_os_err)
    assert eng._call_openai_compat("hi", api_key="k", base_url="https://x", model="m") == (None, None)

    # 2. generate_text: Gemini ok, then Gemini 429 cooldown -> FreeModel fallback
    eng._gemini_cooldown_until = 0.0
    eng._freemodel_cooldown_until = 0.0

    def _urlopen_gem_ok(req, timeout=8.0):
        if "generativelanguage" in req.full_url:
            raw = json.dumps({"candidates": [{"content": {"parts": [{"text": "Gemini synthesis"}]}}]}).encode()
            return type("_U", (), {"status": 200, "read": lambda s: raw, "__enter__": lambda s: s, "__exit__": lambda s, *a: False})()
        raw = json.dumps({"choices": [{"message": {"content": "FreeModel text"}}]}).encode()
        return type("_U", (), {"status": 200, "read": lambda s: raw, "__enter__": lambda s: s, "__exit__": lambda s, *a: False})()

    monkeypatch.setattr(ad_mod.urllib.request, "urlopen", _urlopen_gem_ok)
    assert eng.generate_text("hello") == "Gemini synthesis"

    def _urlopen_gem_429_fm_ok(req, timeout=8.0):
        if "generativelanguage" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 429, "limit", {}, BytesIO(b""))
        raw = json.dumps({"choices": [{"message": {"content": "FM fallback text"}}]}).encode()
        return type("_U", (), {"status": 200, "read": lambda s: raw, "__enter__": lambda s: s, "__exit__": lambda s, *a: False})()

    monkeypatch.setattr(ad_mod.urllib.request, "urlopen", _urlopen_gem_429_fm_ok)
    assert eng.generate_text("hello") == "FM fallback text"

    # 3. _lowercase_json_types
    lowered = eng._lowercase_json_types({"type": "OBJECT", "properties": {"a": [{"type": "STRING"}]}})
    assert lowered["type"] == "object"
    assert lowered["properties"]["a"][0]["type"] == "string"

    # 4. _run_gemini_react & _run_openai_compat_react & run_tool_calling_agent
    eng._gemini_cooldown_until = 0.0
    eng._freemodel_cooldown_until = 0.0

    async def _tool_exec(name: str, args: dict):
        return {"tool": name, "args": args, "ok": True}

    gem_step = {"n": 0}

    class _ReactHttpClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url: str, json: dict | None = None, headers: dict | None = None):
            if "generativelanguage" in url:
                gem_step["n"] += 1
                if gem_step["n"] <= 2:
                    # Spend max_steps calling tools so final synthesis branch is hit
                    return type("_R", (), {"status_code": 200, "text": "", "json": lambda s: {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "get_live_nse_quote", "args": {"symbol": "TCS"}}}]}}]}})()
                return type("_R", (), {"status_code": 200, "text": "", "json": lambda s: {"candidates": [{"content": {"parts": [{"text": "Final Gemini synthesis"}]}}]}})()
            return type("_R", (), {"status_code": 401, "text": "unauth", "json": lambda s: {}})()

    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", _ReactHttpClient)
    res_react = await eng.run_tool_calling_agent(
        system_prompt="sys",
        user_message="check tcs",
        history=[{"role": "assistant", "text": "prev"}, {"role": "user", "text": "u"}],
        tool_declarations=[{"name": "get_live_nse_quote", "parameters": {"type": "OBJECT", "properties": {}}}],
        tool_executor=_tool_exec,
        max_steps=2,
    )
    assert res_react["reply"] == "Final Gemini synthesis"

    # Now exercise OpenAI-compat ReAct loop (bad JSON args -> tool call -> text reply)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    oai_step = {"n": 0}

    class _OAIHttpClient(_ReactHttpClient):
        async def post(self, url: str, json: dict | None = None, headers: dict | None = None):
            oai_step["n"] += 1
            if oai_step["n"] == 1:
                msg = {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_live_nse_quote", "arguments": "{bad json"}}]}
                return type("_R", (), {"status_code": 200, "text": "", "json": lambda s: {"choices": [{"message": msg}]}})()
            return type("_R", (), {"status_code": 200, "text": "", "json": lambda s: {"choices": [{"message": {"content": "OpenAI ReAct done"}}]}})()

    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", _OAIHttpClient)
    res_oai = await eng.run_tool_calling_agent(
        system_prompt="sys",
        user_message="check infy",
        history=[{"role": "user", "text": "hi"}],
        tool_declarations=[{"name": "get_live_nse_quote", "parameters": {"type": "OBJECT", "properties": {}}}],
        tool_executor=_tool_exec,
        max_steps=3,
    )
    assert res_oai["provider"] == "openai_react_tool_agent"

    # 5. _optional_live_llm + analyze_event cache & live_mode + fetch_live_headlines Redis + Yahoo/Google RSS
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    valid_cat_json = json.dumps({
        "what_changed": "Order win",
        "is_material": True,
        "expectation_gap": "HIGH",
        "priced_in": "NOT_PRICED_IN",
        "bull_case": "Strong orderbook",
        "bear_case": "Margin lag",
        "invalidation_risk": "Delay",
        "meta_confidence": 0.78,
        "quant_alignment": "SUPPORTS",
        "sentiment_label": "POSITIVE",
        "impact_score": 0.7,
        "edge_exceeds_costs": True,
        "final_decision": "TRADE",
    })
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(
        ad_mod.urllib.request,
        "urlopen",
        lambda req, timeout=12.0: type("_U", (), {"status": 200, "read": lambda s: json.dumps({"candidates": [{"content": {"parts": [{"text": valid_cat_json}]}}]}).encode(), "__enter__": lambda s: s, "__exit__": lambda s, *a: False})(),
    )
    a1 = eng.analyze_event({"symbol": "TCS", "headline": "TCS wins huge $1B deal"}, {"candidate_direction": "LONG", "rsi": 50.0}, ml_probability=0.65)
    a2 = eng.analyze_event({"symbol": "TCS", "headline": "TCS wins huge $1B deal"}, {"candidate_direction": "LONG", "rsi": 50.0}, ml_probability=0.65)
    assert a1["final_decision"] == "TRADE" and a2["final_decision"] == "TRADE"
    assert eng.analyze_event({"symbol": "TCS", "headline": "NO_CATALYST", "live_mode": True}, {})["final_decision"] == "NO_TRADE"

    # Deterministic catalyst branches (LONG vs SHORT vs NEUTRAL vs unmatched)
    assert eng.analyze_catalyst_deterministic({"headline": "Some neutral blurb xyz"}, {"candidate_direction": "LONG"}, 0.7)["final_decision"] == "NO_TRADE"
    assert eng.analyze_catalyst_deterministic({"headline": "Company beats estimates and profit jumps"}, {"candidate_direction": "LONG", "rsi": 72.0}, 0.62)["priced_in"] == "HIGHLY"
    assert eng.analyze_catalyst_deterministic({"headline": "Profit plunges and slashes guidance"}, {"candidate_direction": "SHORT", "rsi": 55.0}, 0.65)["quant_alignment"] == "SUPPORTS"

    # fetch_live_headlines with mocked Yahoo Search + RSS XML + Redis cache
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(eng, "_get_cache_client", lambda: fake_r)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    def _news_urlopen(req, timeout=4.0):
        u = req.full_url
        if "search" in u:
            raw = json.dumps({"news": [{"title": "Tata Consultancy Services expands AI center", "publisher": "ET", "providerPublishTime": 1764900000}]}).encode()
        else:
            raw = b'<rss><channel><item><title>Tata Consultancy Services Q3 deal win</title><pubDate>Fri, 05 Dec 2026 09:00:00 GMT</pubDate><source>Moneycontrol</source></item></channel></rss>'
        return type("_U", (), {"status": 200, "read": lambda s: raw, "__enter__": lambda s: s, "__exit__": lambda s, *a: False})()

    monkeypatch.setattr(ad_mod.urllib.request, "urlopen", _news_urlopen)
    hl_res = eng.fetch_live_headlines("TCS", limit=2)
    assert len(hl_res) == 2
    assert eng.fetch_live_headlines("TCS", limit=2)[0]["headline"] == hl_res[0]["headline"]  # cached in FakeRedis


async def test_nlp_chat_agent_all_tools_and_deterministic_intents(monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod
    from intelligence import decision_engine as de_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import event_radar as er_mod
    from intelligence import nlp_chat_agent as chat_mod
    from intelligence import readiness as rd_mod
    from intelligence import stock_trading_agent as sta_mod
    from intelligence import swing_alpha as sa_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    ag = chat_mod.TradingChatAgent()
    orig_broker = be_mod.engine.broker
    try:
        be_mod.engine.broker = PaperBroker(initial_capital=50_000.0, state_path=None)

        async def _fake_ask(q, *, symbol=None, exchange="NSE", capital=50000.0, use_llm=False):
            sym = symbol or "RELIANCE"
            return {
                "symbol": sym,
                "exchange": exchange,
                "verdict": "BUY" if sym == "TCS" else "NO_TRADE",
                "strategy": "swing_15d",
                "levels": {"entry_price_inr": 1400.0, "stop_loss_inr": 1320.0, "target_price_inr": 1520.0, "suggested_qty": 3, "risk_reward_ratio": 1.5, "suggested_capital_inr": 4200.0},
                "models": {
                    "swing_15d": {"rank": 1, "predicted_15d_net_pct": 2.4},
                    "intraday_ml": {"raw_probability": 0.62, "approval_threshold": 0.55},
                    "news_debate": {"decision": "TRADE", "sentiment_label": "POSITIVE"},
                    "microstructure_30m": {"signal": "BUY", "confidence": 0.6},
                    "options_regime": {"vix": 14.0},
                    "boss_consensus": {"decision": "BUY"},
                },
                "ensemble": {"pillar_votes": {"swing": "BUY"}},
                "technicals": {"rsi": 52.0},
                "top_recommendations": [{"rank": 1, "symbol": "TCS", "predicted_15d_net_pct": 2.4, "last_close": 3800.0}],
            }

        monkeypatch.setattr(de_mod, "answer_stock_question", _fake_ask)
        monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {"RELIANCE": {"symbol": "RELIANCE", "deep_pred_15d_pct": 1.9, "conformal_low_90_pct": -0.5, "conformal_high_90_pct": 4.0, "conformal_width_90_pct": 4.5, "uncertainty_abstain": False}})
        monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "ready"})
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"recommendations": [{"symbol": "TCS", "predicted_15d_net_pct": 2.4}], "all_ranked": [{"symbol": "TCS"}, {"symbol": "INFY"}, {"symbol": "WIPRO"}]})
        monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"paper_ready": True, "swing_oos_ready": True, "intraday_oos_ready": True, "recommended_strategy": "swing_15d", "blocking_reasons": []})
        monkeypatch.setattr(chat_mod, "_optional_gemini_chat_synthesis", lambda *a, **kw: None)
        monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [{"headline": f"{sym} order win", "source": "NSE", "published_at": "2026-12-05T10:00:00Z"}])

        # 1. ReAct loop exercising EVERY single tool_executor branch in _execute_agent_tool
        async def _fake_tool_caller(*, system_prompt, user_message, history, tool_declarations, tool_executor, **kw):
            for name, args in [
                ("get_live_nse_quote", {"symbol": "TCS"}),
                ("analyze_nse_stock_setup", {"symbol": "TCS"}),
                ("get_pytorch_conformal_prediction", {"symbol": "RELIANCE"}),
                ("get_pytorch_conformal_prediction", {}),
                ("get_top_swing_opportunities", {"limit": 3}),
                ("compare_nse_stocks", {"symbols": ["TCS", "RELIANCE"]}),
                ("fetch_live_news_and_sentiment", {"symbol": "TCS"}),
                ("get_portfolio_and_performance", {}),
                ("get_system_readiness_and_oos_gates", {}),
                ("get_learning_and_mistakes_report", {}),
                ("reset_paper_portfolio", {"initial_capital": 30000.0}),
                ("run_paper_money_arena_training", {"arena_sessions": 45}),
                ("nonexistent_tool", {}),
            ]:
                await tool_executor(name, args)
            return {"reply": "All tools synthesized cleanly.", "provider": "gemini_react_tool_agent", "tool_calls_trace": []}

        monkeypatch.setattr(sta_mod.stock_trading_agent, "get_live_quote", lambda s: asyncio.sleep(0, result={"symbol": s, "ltp": 3800.0}))
        monkeypatch.setattr(sta_mod.stock_trading_agent, "reset_paper_portfolio", lambda **kw: asyncio.sleep(0, result={"status": "reset"}))
        monkeypatch.setattr(sta_mod.stock_trading_agent, "run_paper_arena", lambda **kw: asyncio.sleep(0, result={"status": "ok"}))
        monkeypatch.setattr(ad_mod.ai_debate_engine, "run_tool_calling_agent", _fake_tool_caller)

        r_tools = await ag.chat("Run full portfolio, news, readiness, arena audit on TCS and RELIANCE", session_id="cov_react")
        assert r_tools["agent_mode"] == "autonomous_tool_calling"
        assert len(r_tools["tools_run"]) >= 8

        # 2. Deterministic offline fallback across compare, counterfactual, portfolio, news, readiness
        async def _none_react(**kw):
            return None

        monkeypatch.setattr(ad_mod.ai_debate_engine, "run_tool_calling_agent", _none_react)
        r_cmp = await ag.chat("Compare TCS vs INFY news portfolio readiness risk", session_id="cov_det")
        assert r_cmp["agent_mode"] == "deterministic_fallback"
        r_one = await ag.chat("Why not buy RELIANCE what confidence", session_id="cov_det2")
        assert "counterfactual" in r_one["cards"]
    finally:
        be_mod.engine.broker = orig_broker


def test_deep_quant_microstructure_and_swing_alpha_helpers(tmp_path, monkeypatch) -> None:
    from intelligence import deep_quant_net as dq_mod
    from intelligence import microstructure_agent as ma_mod
    from intelligence import swing_alpha as sa_mod

    # 1. DeepQuantNet train + conformal + save/load + inference on synthetic fast slice
    n_seq, seq_len, n_feat = 48, dq_mod.SEQ_LOOKBACK, len(dq_mod.SEQ_FEATURE_COLS)
    rng = np.random.default_rng(17)
    X_seq = rng.normal(0.0, 1.0, size=(n_seq, seq_len, n_feat)).astype(np.float32)
    y_all = rng.normal(0.5, 2.0, size=n_seq).astype(np.float32)
    dates_seq = pd.date_range("2025-01-01", periods=n_seq // 2, freq="B")
    meta_rows = []
    for i in range(n_seq):
        dt_i = dates_seq[i // 2]
        meta_rows.append({"dt": dt_i, "symbol": "TCS" if i % 2 == 0 else "INFY", "sector": "IT", "close": 1500.0, "fwd_15d": float(y_all[i]), "fwd_15d_excess": float(y_all[i] - 0.1), "rsi14": 55.0, "sma20_dist": 1.0})
    meta_df = pd.DataFrame(meta_rows)

    # Expand dates_seq for train_and_evaluate_deep_swing_net check >= 410 dates
    long_dates = pd.date_range("2024-01-01", periods=450, freq="B")
    X_long = rng.normal(0.0, 1.0, size=(900, seq_len, n_feat)).astype(np.float32)
    y_long = rng.normal(1.0, 1.5, size=900).astype(np.float32)
    meta_long = pd.DataFrame([
        {"dt": long_dates[i // 2], "symbol": f"S{i % 10}", "sector": "IT", "close": 1500.0, "fwd_15d": float(y_long[i]), "fwd_15d_excess": float(y_long[i]), "rsi14": 55.0, "sma20_dist": 1.0}
        for i in range(900)
    ])

    pt_file = tmp_path / "deep.pt"
    rep_file = tmp_path / "deep.json"
    monkeypatch.setattr(dq_mod, "DEEP_SWING_MODEL_PATH", pt_file)
    monkeypatch.setattr(dq_mod, "DEEP_SWING_REPORT_PATH", rep_file)
    monkeypatch.setattr(dq_mod, "_CACHED_DEEP_SWING", None)
    monkeypatch.setattr(sa_mod, "build_swing_panel", lambda *a, **kw: pd.DataFrame([
        {"dt": long_dates[k // 2], "symbol": "TCS" if k % 2 == 0 else "INFY", **{c: 0.2 for c in dq_mod.SEQ_FEATURE_COLS}, **{c: 0.2 for c in sa_mod.SWING_FEATURE_COLUMNS}}
        for k in range(60)
    ]))
    monkeypatch.setattr(dq_mod, "build_swing_sequence_dataset", lambda *a, **kw: (X_long, y_long, meta_long))
    monkeypatch.setattr(sa_mod, "_simulate_swing_partition_all_offsets", lambda *a, **kw: {"mean_net_profit": 1500.0, "min_offset_net_profit": 400.0, "max_offset_net_profit": 2100.0, "mean_daily_spearman_ic": 0.03, "worst_offset_max_drawdown_pct": 2.5})

    dq_rep = dq_mod.train_and_evaluate_deep_swing_net({"TCS": []}, holdout_sessions=20, epochs=2, save_artifacts=True)
    assert dq_rep["passed_blind_holdout"] is True
    assert dq_mod.get_deep_quant_status()["state"] == "ready"
    preds_map = dq_mod.predict_deep_swing_for_universe(historical_data={"TCS": []})
    assert len(preds_map) == 2

    # 2. MicrostructureAgent train + save + load + predict (temp artifacts)
    monkeypatch.setattr(ma_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ma_mod, "MICRO_LGBM_PATH", tmp_path / "micro_lgbm.joblib")
    monkeypatch.setattr(ma_mod, "MICRO_LSTM_PATH", tmp_path / "micro_lstm.pt")
    monkeypatch.setattr(ma_mod, "MICRO_REPORT_PATH", tmp_path / "micro_rep.json")

    bars_30m = []
    px = 1000.0
    dts_30 = pd.date_range("2025-06-01 09:15", periods=450, freq="30min", tz="Asia/Kolkata")
    for idx_b, dt_b in enumerate(dts_30):
        px *= 1.0 + (0.004 * np.sin(idx_b / 3.0))
        bars_30m.append({"timestamp": dt_b.isoformat(), "open": px * 0.999, "high": px * 1.005, "low": px * 0.995, "close": px, "volume": 10000 + idx_b * 5})

    agent_m = ma_mod.MicrostructureAgent()
    assert agent_m.predict({})["model_loaded"] is False
    m_res = agent_m.train({"RELIANCE": bars_30m, "TCS": bars_30m}, lstm_epochs=1, max_rows=5000, save_artifacts=True)
    assert m_res["trained"] is True
    reloaded = ma_mod.MicrostructureAgent()
    assert reloaded.is_loaded is True
    seq_df = ma_mod.build_microstructure_frame(bars_30m[-80:], include_targets=False)
    p_seq = reloaded.predict(seq_df.iloc[-1].to_dict(), sequence_df=seq_df)
    p_tab = reloaded.predict(seq_df.iloc[-1].to_dict())
    assert p_seq["model_loaded"] is True and p_tab["model_loaded"] is True

    # 3. SwingAlpha ledger + split seam repair + refresh branches
    led_path = tmp_path / "swing_ledger.json"
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", led_path)
    sa_mod.record_swing_paper_tranche(
        recommendations=[
            {"symbol": "TCS", "sector": "IT", "last_close": 3800.0, "suggested_qty": 2, "suggested_budget_inr": 7600.0},
            {"symbol": "INFY", "sector": "IT", "last_close": 1500.0, "suggested_qty": 2, "suggested_budget_inr": 3000.0},
            {"symbol": "ZERO", "sector": "IT", "last_close": 0.0, "suggested_qty": 0, "suggested_budget_inr": 0.0},
        ],
        as_of="2026-12-01",
        capital=50_000.0,
    )
    ledger = sa_mod._load_ledger()
    tid = ledger["tranches"][0]["tranche_id"]
    resolved = sa_mod.resolve_swing_paper_tranche(tid, {"TCS": 3950.0, "INFY": 1400.0, "ZERO": 10.0})
    assert resolved["summary"]["wins"] == 1
    assert sa_mod.get_swing_paper_ledger_stats()["aggregate"]["resolved_tranches"] == 1
    assert sa_mod._has_recent_split_jump([{"close": 100.0}, {"close": 25.0}]) is True
    assert sa_mod._has_recent_split_jump([{"close": 100.0}, {"close": 102.0}]) is False
    assert sa_mod._has_corporate_action_seam([{"timestamp": "2026-01-01", "close": 1000.0}], [{"timestamp": "2026-01-01", "close": 500.0}]) is True


def test_finance_persistence_cns_assistant_sensors_and_specialists(tmp_path, monkeypatch) -> None:
    from finance.agents.sensors import ActiveSensorSwarm
    from finance.agents.specialists import CollectionPsychologist, GSTAccrualGuardian, TaxVaultKeeper
    from finance.assistant import FinanceAssistant
    from finance.cns import CentralNervousSystem, Customer, Invoice
    from finance.persistence import FinancePersistence

    # 1. FinancePersistence JSON + mocked PyMongo paths
    json_f = tmp_path / "fin_state.json"
    fp = FinancePersistence(json_path=json_f, enabled=True)
    cns = CentralNervousSystem()
    assert fp.backend_name == "json_file"
    fp.save(cns.state, cns.current_date, {"u": {"name": "a"}})
    loaded = fp.load()
    assert loaded is not None and loaded[1] == cns.current_date

    # PyMongo path mock
    fake_col = type("_Col", (), {
        "replace_one": lambda s, *a, **kw: None,
        "find_one": lambda s, *a, **kw: {"current_date": cns.current_date.isoformat(), "state": cns.state.model_dump(mode="json"), "users": {}},
    })()

    class _FakeMongoClient:
        def __init__(self, *a, **kw):
            self.admin = type("_Adm", (), {"command": lambda s, c: {"ok": 1}})()

        def __getitem__(self, dbn):
            return {"sme_finance": fake_col}

    monkeypatch.setitem(sys.modules, "pymongo", types.SimpleNamespace(MongoClient=_FakeMongoClient))
    fp_mongo = FinancePersistence(json_path=json_f, enabled=True)
    fp_mongo.save(cns.state, cns.current_date, {})
    assert fp_mongo.backend_name == "mongodb"
    assert fp_mongo.load() is not None

    # 2. CNS intents + Assistant intents + Sensors OCR + Specialists
    for msg in [
        "who owes me money",
        "who do i owe money to",
        "can i afford a 5 lakh machine",
        "explain liquidity wormholes",
        "hello there",
        "summarize my overall business performance please",
        "how is my money looking",
    ]:
        resp = cns.process_user_message(msg)
        assert "plain_language_summary" in resp

    assist = FinanceAssistant(cns)
    for q in [
        "what gst do i owe this month",
        "show my cashflow forecast",
        "what if customers pay 15 days late",
        "draft a payment reminder",
        "how is my profit margin",
        "what is input tax credit",
        "tell me something completely unrelated",
    ]:
        out_a = assist.try_answer(q) or assist._fallback_reply(q)
        assert isinstance(out_a, dict)

    ocr = ActiveSensorSwarm.parse_invoice_image_ocr(
        "bill.txt",
        b"Customer: Bharat Forge Ltd\nInvoice No: BF-2026-88\nBase Amount: Rs. 125000\n18% GST",
    )
    assert ocr.extracted_data["customer_name"] == "Bharat Forge Ltd"
    assert ocr.extracted_data["base_amount"] == 125000.0

    invs = cns.state.invoices
    assert "warning" in GSTAccrualGuardian.audit_gst_exposure(invs, cns.current_date)
    for prof in ("BUREAUCRATIC_ENTERPRISE", "SEASONAL_SLACKER", "CHRONIC_DEFENDER", "PROMPT_PAYER"):
        cust = Customer(id="c1", name="Test Buyer", gstin="27AAACT1234A1Z1", industry="Manufacturing", payment_behavior_score=0.7, psychological_profile=prof, discount_sensitivity=0.8)
        msg_p = CollectionPsychologist.craft_chasing_payload(cust, invs[0])
        assert "message" in msg_p
    assert TaxVaultKeeper.calculate_incoming_tax_sweep(10000.0, 5000.0) == 1800.0
