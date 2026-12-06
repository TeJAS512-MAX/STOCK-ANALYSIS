"""Batch 9 coverage suite: ai_debate ReAct/RSS/LLM, decision_engine, ml_filter, finance calculators/forecast/persistence/assistant."""

from __future__ import annotations

import asyncio
import json
import urllib.request
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path

import fakeredis
import httpx
import numpy as np
import pandas as pd


async def test_ai_debate_react_loops_rss_cache_and_catalyst_branches(monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod

    deb = ad_mod.AIDebateEngine()

    # 1. _run_gemini_react: tool call step -> final synthesis + HTTP 429 + HTTP 500 + HTTPError
    g_calls = {"n": 0}

    class _MockAsyncClient:
        def __init__(self, responses):
            self._resps = responses

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url: str, json=None, headers=None):
            item = self._resps.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    def _resp(code: int, body: dict):
        return type("_R", (), {"status_code": code, "text": json.dumps(body), "json": lambda s: body})()

    tool_calls = []

    async def _exec_tool(name: str, args: dict):
        tool_calls.append((name, args))
        return {"ok": True}

    g_resps = [
        _resp(200, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_quote", "args": {"sym": "TCS"}}}]}}]}),
        _resp(200, {"candidates": [{"content": {"parts": [{"text": "Buy TCS target 3900."}]}}]}),
    ]
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient(g_resps))
    g_out = await deb._run_gemini_react(
        gemini_key="k",
        system_prompt="sys",
        user_message="Check TCS",
        history=[{"role": "assistant", "text": "prev"}, {"role": "user", "text": "u"}],
        tool_declarations=[{"name": "get_quote", "description": "quote", "parameters": {"type": "OBJECT", "properties": {"sym": {"type": "STRING"}}}}],
        tool_executor=_exec_tool,
        max_steps=3,
        temperature=0.1,
        max_output_tokens=200,
    )
    assert g_out is not None and g_out["provider"] == "gemini_react_tool_agent" and len(tool_calls) == 1

    # Step limit exhausted -> final synthesis pass
    g_exhaust = [
        _resp(200, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_quote", "args": {}}}]}}]}),
        _resp(200, {"candidates": [{"content": {"parts": [{"text": "Final pass reply"}]}}]}),
    ]
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient(g_exhaust))
    g_out2 = await deb._run_gemini_react(
        gemini_key="k", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=100
    )
    assert g_out2["reply"] == "Final pass reply"

    # Gemini error branches: 429 cooldown, 500, empty candidates, HTTPError
    deb._gemini_cooldown_until = 0.0
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([_resp(429, {})]))
    assert await deb._run_gemini_react(gemini_key="k", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50) is None
    assert deb._gemini_cooldown_until > 0.0
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([_resp(500, {})]))
    assert await deb._run_gemini_react(gemini_key="k", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50) is None
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([_resp(200, {"candidates": []})]))
    assert await deb._run_gemini_react(gemini_key="k", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50) is None
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([httpx.ConnectError("net err")]))
    assert await deb._run_gemini_react(gemini_key="k", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50) is None

    # 2. _run_openai_compat_react: tool_calls + bad JSON args -> final reply + 401 cooldown + 500 + HTTPError
    oa_resps = [
        _resp(200, {"choices": [{"message": {"tool_calls": [{"id": "c1", "function": {"name": "get_quote", "arguments": "{badjson"}}]}}]}),
        _resp(200, {"choices": [{"message": {"content": "OpenAI Done"}}]}),
    ]
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient(oa_resps))
    oa_out = await deb._run_openai_compat_react(
        api_key="k", base_url="http://x", model="m", provider_name="openai_react_tool_agent", system_prompt="s", user_message="u", history=[{"role": "assistant", "text": "h"}], tool_declarations=[{"name": "get_quote"}], tool_executor=_exec_tool, max_steps=3, temperature=0.1, max_output_tokens=100, cooldown_on_auth_fail=True
    )
    assert oa_out["reply"] == "OpenAI Done"

    deb._freemodel_cooldown_until = 0.0
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([_resp(401, {})]))
    assert await deb._run_openai_compat_react(api_key="k", base_url="http://x", model="m", provider_name="fm", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50, cooldown_on_auth_fail=True) is None
    assert deb._freemodel_cooldown_until > 0.0
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([_resp(502, {})]))
    assert await deb._run_openai_compat_react(api_key="k", base_url="http://x", model="m", provider_name="fm", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50) is None
    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", lambda timeout=14.0: _MockAsyncClient([httpx.ConnectError("down")]))
    assert await deb._run_openai_compat_react(api_key="k", base_url="http://x", model="m", provider_name="fm", system_prompt="s", user_message="u", history=[], tool_declarations=[], tool_executor=_exec_tool, max_steps=1, temperature=0.1, max_output_tokens=50) is None

    # 3. analyze_catalyst_deterministic SHORT + priced_in + NEGATIVE branches
    s_pos = deb.analyze_catalyst_deterministic({"headline": "Company announces record profit and dividend bonus"}, {"rsi": 74.0, "ret_20": 15.0, "vol_ratio": 2.0, "candidate_direction": "LONG"}, ml_probability=0.55)
    assert s_pos["priced_in"] == "HIGHLY" and s_pos["final_decision"] == "NO_TRADE"
    s_short_neg = deb.analyze_catalyst_deterministic({"headline": "Margin contraction and profit drops sharply", "sentiment": "NEGATIVE"}, {"rsi": 60.0, "ret_20": 1.0, "candidate_direction": "SHORT"}, ml_probability=0.62)
    assert s_short_neg["final_decision"] == "TRADE" and s_short_neg["quant_alignment"] == "SUPPORTS"
    s_short_low = deb.analyze_catalyst_deterministic({"headline": "Margin contraction and target cut announced"}, {"rsi": 28.0, "ret_20": -12.0, "candidate_direction": "SHORT"}, ml_probability=0.45)
    assert s_short_low["priced_in"] == "HIGHLY" and s_short_low["final_decision"] == "NO_TRADE"
    s_short_contra = deb.analyze_catalyst_deterministic({"headline": "Record profit and order win announced"}, {"rsi": 50.0, "candidate_direction": "SHORT"}, ml_probability=0.60)
    assert s_short_contra["quant_alignment"] == "CONTRADICTS" and s_short_contra["final_decision"] == "NO_TRADE"

    # 4. fetch_live_headlines non-pytest FakeRedis cache write & hit + Yahoo Search JSON + RSS XML fallback
    r_fake = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(deb, "_get_cache_client", lambda: r_fake)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        def _fake_urlopen(req, timeout=4.0):
            url = getattr(req, "full_url", str(req))
            if "finance/search" in url:
                return BytesIO(json.dumps({"news": [{"title": "Tata Consultancy Services wins billion-dollar deal", "publisher": "YF", "providerPublishTime": 1700000000}, {"title": "Casino jackpot spam", "publisher": "X"}]}).encode())
            return BytesIO(b"<rss><channel><item><title>Tata Consultancy Services Q3 beat estimates</title><pubDate>InvalidDate</pubDate></item></channel></rss>")

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        hl1 = deb.fetch_live_headlines("TCS", limit=3)
        hl2 = deb.fetch_live_headlines("TCS", limit=3)
        assert len(hl1) >= 1 and hl2 == hl1

        # score_headlines_sentiment with empty list and blank items + FakeRedis history update
        sc0 = deb.score_headlines_sentiment([], symbol="TCS")
        sc1 = deb.score_headlines_sentiment([{"headline": "   "}], symbol="TCS")
        assert sc0["sentiment"] == "NEUTRAL" and sc1["sentiment"] == "NEUTRAL"

        # analyze_event with live_mode, macro veto, LLM cache hit & invalid fallback
        assert deb.analyze_event({"headline": "NO_CATALYST", "live_mode": True, "symbol": "NONE"}, {})["final_decision"] == "NO_TRADE"
        assert deb.analyze_event({"headline": "TCS strong quarter"}, {"macro_headline": "SEBI fraud ban on broker"})["final_decision"] == "NO_TRADE"
        monkeypatch.setenv("OPENAI_API_KEY", "sk-live")
        monkeypatch.setattr(deb, "_optional_live_llm", lambda p: {"what_changed": "Q3", "is_material": True, "expectation_gap": "HIGH", "priced_in": "NOT_PRICED_IN", "bull_case": "b", "bear_case": "r", "invalidation_risk": "i", "meta_confidence": 0.8, "quant_alignment": "SUPPORTS", "sentiment_label": "POSITIVE", "impact_score": 0.6, "edge_exceeds_costs": True, "final_decision": "TRADE"})
        res_l1 = deb.analyze_event({"headline": "TCS Q3 beat", "symbol": "TCS"}, {"candidate_direction": "LONG"}, ml_probability=0.7)
        res_l2 = deb.analyze_event({"headline": "TCS Q3 beat", "symbol": "TCS"}, {"candidate_direction": "LONG"}, ml_probability=0.7)
        res_q1 = deb.analyze_event({"headline": "NO_CATALYST", "symbol": "TCS"}, {"candidate_direction": "LONG", "predicted_15d_net_pct": 2.1, "rsi": 55.0}, ml_probability=0.7, allow_llm_without_headline=True)
        res_q2 = deb.analyze_event({"headline": "NO_CATALYST", "symbol": "TCS"}, {"candidate_direction": "LONG", "predicted_15d_net_pct": 2.1, "rsi": 55.0}, ml_probability=0.7, allow_llm_without_headline=True)
        assert res_l1["final_decision"] == "TRADE" and res_l2 == res_l1 and res_q1 == res_q2
        monkeypatch.setattr(deb, "_optional_live_llm", lambda p: None)
        assert deb.analyze_event({"headline": "Uncached headline", "symbol": "INFY"}, {"candidate_direction": "LONG"})["final_decision"] == "NO_TRADE"
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch9")


async def test_decision_engine_ml_filter_and_finance_modules(tmp_path, monkeypatch) -> None:
    from data.finance_archetypes import generate_nexus_pulse_data
    from finance import calculators as calc
    from finance.cns import CentralNervousSystem
    from finance.forecast import Scenario, run_forecast
    from finance.persistence import FinancePersistence
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import decision_engine as de_mod
    from intelligence import event_radar as er_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import online_learner as ol_mod
    from intelligence import readiness as rd_mod
    from intelligence import stock_direction as sd_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod

    # 1. decision_engine consensus SHORT/VETO + analyze_setup(include_debate=False) + non-pytest answer_stock_question
    v_short = de_mod.evaluate_ensemble_consensus(technical_score=80.0, candidate_direction="SHORT", ml_probability=0.40, ml_threshold=0.60, quant_net_return_pct=1.0, macd_hist=0.5, bb_pct_b=-0.3)
    assert v_short["action"] == "NO_TRADE" and len(v_short["reasons"]) >= 3
    v_long = de_mod.evaluate_ensemble_consensus(technical_score=80.0, candidate_direction="LONG", ml_probability=0.70, ml_threshold=0.60, quant_net_return_pct=-0.5, macd_hist=-0.2, bb_pct_b=1.25)
    assert v_long["action"] == "NO_TRADE"

    monkeypatch.setattr(de_mod.opportunity_ranker, "score", lambda f: {**f, "opportunity_score": 80.0, "candidate_direction": "LONG"})
    monkeypatch.setattr(mf_mod.ml_filter, "is_loaded", True)
    monkeypatch.setattr(mf_mod.ml_filter, "predict", lambda f: 0.78)
    monkeypatch.setattr(mf_mod.ml_filter, "approval_threshold", 0.55)
    no_deb = de_mod.analyze_setup({"symbol": "TCS", "macd_hist": 0.2, "bb_pct_b": 0.5}, min_score=40.0, include_debate=False)
    assert no_deb["decision"] == "TRADE"

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"all_ranked": [], "recommendations": []})
        monkeypatch.setattr(umd_mod, "get_live_quote", lambda s: (_ for _ in ()).throw(RuntimeError("q down")))
        monkeypatch.setattr(umd_mod, "compute_features", lambda s, interval="30m": asyncio.sleep(0, result={"symbol": s, "ltp": 1400.0, "rsi": 55.0, "macd": 0.1, "macd_hist": 0.1, "bb_pct_b": 0.5, "ema9": 1410.0, "ema21": 1390.0, "atr14": 15.0, "volatility": 2.5}))
        monkeypatch.setattr(mf_mod.ml_filter, "predict_batch", lambda df: (_ for _ in ()).throw(RuntimeError("ml err")))
        monkeypatch.setattr(ol_mod.online_learner, "adjust_prediction", lambda **kw: {"adjustment_pct": 0.1, "size_multiplier": 1.0, "cooldown_veto": False, "veto_reason": None})
        monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda s, include_simulated=False: [])
        monkeypatch.setattr(ad_mod.ai_debate_engine, "fetch_live_news", lambda s: "RELIANCE order win")
        monkeypatch.setattr(ad_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"final_decision": "TRADE", "sentiment_label": "POSITIVE", "is_material": True})
        monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"paper_ready": True, "swing_oos_ready": False, "intraday_oos_ready": False})
        monkeypatch.setattr(sa_mod, "get_swing_status", lambda: {"swing_oos_ready": False})
        monkeypatch.setattr(sd_mod, "get_candidate_status", lambda: {"state": "research"})
        monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", lambda *a, **kw: asyncio.sleep(0, result={"fusion": {"decision": "HOLD", "final_score": 0.0}, "specialists": {"microstructure": {}, "options_regime": {}}}))
        ans_def = await de_mod.answer_stock_question("Should I invest?", use_llm=False)
        assert ans_def["symbol"] == "RELIANCE" and ans_def["auto_selected_top_pick"] is True
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch9")

    # 2. ml_filter edge cases & n>=550 PyTorch ResNet companion path
    fl = mf_mod.MLQualityFilter(model_prefix="missing_cov9")
    assert fl.predict({"rsi": 50.0}) == 0.0 and len(fl.predict_batch(pd.DataFrame())) == 0
    try:
        fl.train_on_backtest_data(pd.DataFrame(), mode="bad")
        assert False
    except ValueError:
        pass
    try:
        fl.train_on_backtest_data(pd.DataFrame(), validation_fraction=0.8)
        assert False
    except ValueError:
        pass
    assert fl.train_on_backtest_data(pd.DataFrame({"close": [100.0] * 10, "target": [1] * 10})) is False

    # Build 620-row dataset so n_samples >= 500 trains PyTorch ResNet + standard threshold calibration
    rng = np.random.default_rng(3)
    dts = pd.date_range("2026-01-01 09:15", periods=620, freq="30min", tz="Asia/Kolkata")
    df_ml = pd.DataFrame({col: rng.normal(0.0, 1.0, size=620) for col in mf_mod.SCALE_INVARIANT_FEATURE_COLS})
    df_ml["close"] = 100.0 + rng.normal(0.0, 2.0, size=620)
    df_ml["timestamp"] = dts
    df_ml["target"] = (rng.random(620) > 0.5).astype(int)
    fl2 = mf_mod.MLQualityFilter(model_prefix="candidate_cov9")
    fl2.model_dir = tmp_path
    assert fl2.train_on_backtest_data(df_ml, mode="standard", validation_fraction=0.2) is True
    fl2.models = {}
    fl2._load_if_exists()
    assert fl2.is_loaded is True
    assert fl2.predict({"rsi": "bad_float"}) >= 0.0

    # 3. finance calculators, forecast & persistence (including Mongo mock + enabled=False)
    assert calc.calculate_emi(0.0, 10.0, 12) == 0.0 and calc.calculate_emi(12000.0, 0.0, 12) == 1000.0
    assert calc.amortization_by_year(0.0, 10.0, 12) == []
    assert calc.debt_service_verdict(1000.0, -50.0)["verdict"] == "heavy"
    assert calc.debt_service_verdict(3000.0, 10000.0)["verdict"] == "comfortable"
    assert calc.debt_service_verdict(5000.0, 10000.0)["verdict"] == "stretched"
    assert calc.gst_split(1000.0, 18.0, is_inclusive=False)["total"] == 1180.0
    assert calc.fmt_compact(25000000.0).endswith("Cr") and calc.fmt_compact(250.0) == "₹250"
    assert len(calc.extract_amounts("1.5 cr and 50k and 2000")) == 3 and calc.extract_tenure_months("18 months") == 18

    nx = generate_nexus_pulse_data(date(2026, 11, 16))
    for arch in ("GARMENT_MANUFACTURER", "DIGITAL_AGENCY", "OTHER"):
        nx.business.archetype = arch
        nx.business.monthly_burn_rate = 120000.0 if arch == "OTHER" else 0.0
        for inv in nx.invoices[:1]:
            inv.due_date = date(2026, 9, 1)
        f_res = run_forecast(nx, date(2026, 11, 16), Scenario(prompt_discount_pct=2.0, custom_running_cost=50000.0 if arch == "DIGITAL_AGENCY" else None))
        assert len(f_res["daily"]) >= 14
    assert len(run_forecast(nx, date(2026, 11, 16), None)["daily"]) >= 14

    cns = CentralNervousSystem()
    target_cust = cns.state.customers[0].name if cns.state.customers else "Growth"
    r_cust = cns.process_user_message(f"draft payment reminder for {target_cust}")
    assert "plain_language_summary" in r_cust

    p_off = FinancePersistence(json_path=tmp_path / "off.json", enabled=False)
    assert p_off.backend_name == "memory" and p_off.load() is None
    p_off.save(nx, date(2026, 11, 16), {})

    class _FakeCol:
        def __init__(self, fail: bool = False):
            self._fail = fail
            self.doc = None

        def replace_one(self, *a, **kw):
            if self._fail:
                raise RuntimeError("mongo write err")
            self.doc = a[1]

        def find_one(self, *a, **kw):
            if self._fail:
                raise RuntimeError("mongo read err")
            return self.doc

    p_on = FinancePersistence(json_path=tmp_path / "fin_cov9.json", enabled=True)
    col_ok = _FakeCol()
    p_on._mongo_available = True
    monkeypatch.setattr(p_on, "_get_mongo_collection", lambda: col_ok)
    p_on.save(nx, date(2026, 11, 16), {"u1": {}})
    assert p_on.backend_name == "mongodb" and p_on.load() is not None
    col_bad = _FakeCol(fail=True)
    monkeypatch.setattr(p_on, "_get_mongo_collection", lambda: col_bad)
    p_on.save(nx, date(2026, 11, 16), {})
    assert p_on.load() is not None
    (tmp_path / "fin_cov9.json").write_text(json.dumps({"state": "not_valid_schema"}), encoding="utf-8")
    assert p_on.load() is None
