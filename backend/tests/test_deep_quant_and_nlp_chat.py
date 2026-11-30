"""Tests for PyTorch TemporalAlphaPatchNet, Conformal Uncertainty, Financial NLP, and Multi-Turn Chat."""
from __future__ import annotations

import numpy as np
import torch
from fastapi.testclient import TestClient


def test_pytorch_temporal_alpha_patch_net_and_ic_loss():
    from intelligence.deep_quant_net import (
        CrossSectionalICQuantileLoss,
        DeepIntradayResNet,
        SEQ_FEATURE_COLS,
        SEQ_LOOKBACK,
        TemporalAlphaPatchNet,
    )

    net = TemporalAlphaPatchNet(n_features=len(SEQ_FEATURE_COLS))
    x = torch.randn(16, SEQ_LOOKBACK, len(SEQ_FEATURE_COLS))
    y = torch.randn(16) * 2.0
    out = net(x)
    assert out.shape == (16, 3)
    # Monotonic quantiles q10 <= q50 <= q90 strictly enforced
    assert torch.all(out[:, 0] <= out[:, 1] + 1e-6)
    assert torch.all(out[:, 1] <= out[:, 2] + 1e-6)

    loss_fn = CrossSectionalICQuantileLoss()
    loss = loss_fn(out, y)
    assert torch.isfinite(loss)
    loss.backward()

    intra = DeepIntradayResNet(n_features=23)
    logits = intra(torch.randn(12, 23))
    assert logits.shape == (12,)
    assert torch.isfinite(logits).all()


def test_financial_nlp_entity_sentiment_capital_and_intents():
    from intelligence.nlp_chat_agent import (
        extract_all_symbols,
        parse_financial_nlp,
        score_financial_text_nlp,
    )

    syms = extract_all_symbols("Compare Reliance Industries vs Tata Consultancy Services and HDFC Bank")
    assert syms[:3] == ["RELIANCE", "TCS", "HDFCBANK"]

    parsed = parse_financial_nlp("Invest 2.5 lakh in HAL vs COFORGE for 15 days and show conformal range")
    assert "COMPARE_STOCKS" in parsed["intents"]
    assert "CONFORMAL_UNCERTAINTY" in parsed["intents"]
    assert parsed["capital"] == 250_000.0
    assert parsed["symbols"] == ["HAL", "COFORGE"]

    follow_up = parse_financial_nlp(
        "What about its stop loss and why was it blocked?",
        session_ctx={"last_symbols": ["TCS"], "last_exchange": "BSE", "last_capital": 75000.0},
    )
    assert follow_up["symbols"] == ["TCS"]
    assert follow_up["used_context_memory"] is True
    assert follow_up["exchange"] == "BSE"
    assert "COUNTERFACTUAL" in follow_up["intents"]

    pos_nlp = score_financial_text_nlp("Infosys beats estimates with record profit and order win")
    assert pos_nlp["sentiment"] == "BULLISH"
    assert pos_nlp["polarity"] > 0

    veto_nlp = score_financial_text_nlp("SEBI issues penalty and investigation notice over accounting fraud")
    assert veto_nlp["sentiment"] == "BEARISH"
    assert veto_nlp["hard_veto"] is True
    assert veto_nlp["category"] in ("REGULATORY", "GOVERNANCE")


def test_multi_turn_chat_api_and_deep_quant_endpoint(monkeypatch):
    from intelligence import (
        decision_engine as de_mod,
        deep_quant_net as dq_mod,
        event_radar as er_mod,
        nlp_chat_agent as chat_mod,
        readiness as r_mod,
        swing_alpha as sa_mod,
    )
    from services.providers import upstox_market_data as umd
    from main import app

    monkeypatch.setattr(er_mod.event_radar, "events_db", [])
    monkeypatch.setattr(chat_mod, "_optional_gemini_chat_synthesis", lambda q, h, t: None)
    monkeypatch.setattr(de_mod, "_optional_gemini_qa_answer", lambda q, c: None)

    async def fake_quote(sym: str):
        px = 1400.0 if sym == "RELIANCE" else 2070.0
        return {"symbol": sym, "ltp": px, "close": px}

    async def fake_features(sym: str, interval: str = "30m"):
        px = 1400.0 if sym == "RELIANCE" else 2070.0
        return {
            "symbol": sym, "ltp": px, "close": px, "rsi": 55.0, "prev_rsi": 52.0,
            "macd": 2.0, "macd_signal": 1.2, "macd_hist": 0.8,
            "bb_upper": px * 1.03, "bb_lower": px * 0.97, "bb_pct_b": 0.55, "bb_width": 6.0,
            "ema9": px, "ema21": px * 0.99, "vwap": px, "atr14": px * 0.015, "vol_ratio": 1.2,
            "momentum": 1.5, "volatility": 1.5, "trend_strength": 1.0, "range_pct": 1.5,
            "return_1": 0.5, "return_5": 1.5, "return_20": 3.0, "frac_diff_pct": 0.2,
            "cusum_event": 1.0, "body_pct": 0.4, "hour_ist": 11.0, "source": "mock",
        }

    ranked = {
        "status": "ok",
        "as_of": "2026-11-28",
        "nifty_above_sma200": True,
        "nifty_above_sma50": True,
        "recommendations": [
            {"rank": 1, "symbol": "COFORGE", "sector": "IT", "last_close": 2070.0, "predicted_15d_gross_pct": 2.6, "predicted_15d_net_pct": 2.28, "suggested_budget_inr": 3500.0, "suggested_qty": 1},
            {"rank": 2, "symbol": "RELIANCE", "sector": "ENERGY_POWER", "last_close": 1400.0, "predicted_15d_gross_pct": 1.8, "predicted_15d_net_pct": 1.48, "suggested_budget_inr": 3500.0, "suggested_qty": 2},
        ],
        "all_ranked": [
            {"rank": 1, "symbol": "COFORGE", "sector": "IT", "last_close": 2070.0, "predicted_15d_gross_pct": 2.6, "predicted_15d_net_pct": 2.28},
            {"rank": 2, "symbol": "RELIANCE", "sector": "ENERGY_POWER", "last_close": 1400.0, "predicted_15d_gross_pct": 1.8, "predicted_15d_net_pct": 1.48},
        ],
    }
    mock_deep = {
        "COFORGE": {"symbol": "COFORGE", "deep_pred_15d_pct": 2.1, "q10_raw_pct": -1.2, "q90_raw_pct": 5.4, "conformal_low_90_pct": -3.1, "conformal_high_90_pct": 7.3, "conformal_width_90_pct": 10.4, "uncertainty_abstain": False},
        "RELIANCE": {"symbol": "RELIANCE", "deep_pred_15d_pct": 1.4, "q10_raw_pct": -1.5, "q90_raw_pct": 4.2, "conformal_low_90_pct": -3.4, "conformal_high_90_pct": 6.1, "conformal_width_90_pct": 9.5, "uncertainty_abstain": False},
    }

    monkeypatch.setattr(umd, "get_live_quote", fake_quote)
    monkeypatch.setattr(umd, "compute_features", fake_features)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda historical_data=None, capital=50_000.0: ranked)
    monkeypatch.setattr(r_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": False, "recommended_strategy": "swing_15d_cnc_delivery", "blocking_reasons": ["trading_access_token_valid"]})
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda historical_data=None: mock_deep)
    monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "ready", "torch_installed": True, "torch_version": torch.__version__})

    with TestClient(app) as client:
        dq_res = client.get("/api/v1/signals/deep-quant")
        assert dq_res.status_code == 200
        assert len(dq_res.json()["ranked_predictions"]) == 2

        t1 = client.post("/api/v1/chat", json={"message": "Should I buy COFORGE with 50k?", "session_id": "test_conv_1"})
        assert t1.status_code == 200
        d1 = t1.json()
        assert d1["cards"]["trade_plan"]["symbol"] == "COFORGE"
        assert d1["cards"]["trade_plan"]["verdict"] == "BUY"
        assert d1["cards"]["deep_quant_conformal"]["conformal_high_90_pct"] == 7.3
        assert "pytorch_temporal_conformal_net" in d1["tools_run"]

        # Follow-up uses session memory automatically ("its counterfactual & conformal")
        t2 = client.post("/api/v1/chat", json={"message": "What is its stop loss and counterfactual?", "session_id": "test_conv_1"})
        assert t2.status_code == 200
        d2 = t2.json()
        assert d2["nlp"]["used_context_memory"] is True
        assert d2["cards"]["trade_plan"]["symbol"] == "COFORGE"
        assert "counterfactual" in d2["cards"]

        # Comparison turn
        t3 = client.post("/api/v1/chat", json={"message": "Compare RELIANCE vs COFORGE", "session_id": "test_conv_1"})
        assert t3.status_code == 200
        d3 = t3.json()
        assert len(d3["cards"]["comparison_table"]) == 2

        hist = client.get("/api/v1/chat/history/test_conv_1")
        assert hist.status_code == 200
        assert len(hist.json()["history"]) == 6


def test_freemodel_openai_compat_fallback_and_cooldown(monkeypatch):
    from intelligence.ai_debate import AIDebateEngine

    eng = AIDebateEngine()
    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_AI_API_KEY", raising=False)
    monkeypatch.setenv("FREEMODEL_API_KEY", "fe_oa_test_token")
    monkeypatch.setenv("FREEMODEL_BASE_URL", "https://api.freemodel.dev/v1/chat/completions")
    monkeypatch.setenv("FREEMODEL_MODEL", "gpt-6.1-terra")

    calls = []

    def fake_ok(prompt, **kwargs):
        calls.append(kwargs["model"])
        return "Grounded FreeModel reply", 200

    monkeypatch.setattr(eng, "_call_openai_compat", fake_ok)
    assert eng.generate_text("Analyze TCS") == "Grounded FreeModel reply"
    assert calls == ["gpt-6.1-terra"]

    # On HTTP 401 (e.g., Insufficient balance), enter cooldown cleanly without retrying
    calls.clear()

    def fake_401(prompt, **kwargs):
        calls.append(kwargs["model"])
        return None, 401

    monkeypatch.setattr(eng, "_call_openai_compat", fake_401)
    assert eng.generate_text("Analyze TCS") is None
    assert eng.generate_text("Analyze INFY") is None
    assert len(calls) == 1


def test_autonomous_react_tool_calling_agent_executes_tools_and_populates_cards(monkeypatch):
    from intelligence import (
        ai_debate as ad_mod,
        decision_engine as de_mod,
        deep_quant_net as dq_mod,
        event_radar as er_mod,
        readiness as r_mod,
        swing_alpha as sa_mod,
    )
    from services.providers import upstox_market_data as umd
    from main import app

    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(er_mod.event_radar, "events_db", [])

    async def fake_quote(sym: str):
        return {"symbol": sym, "ltp": 1390.5, "close": 1390.5}

    async def fake_features(sym: str, interval: str = "30m"):
        return {
            "symbol": sym, "ltp": 1390.5, "close": 1390.5, "rsi": 48.0, "prev_rsi": 46.0,
            "macd": 1.2, "macd_signal": 0.9, "macd_hist": 0.3,
            "bb_upper": 1430.0, "bb_lower": 1350.0, "bb_pct_b": 0.5, "bb_width": 5.7,
            "ema9": 1388.0, "ema21": 1380.0, "vwap": 1389.0, "atr14": 20.0, "vol_ratio": 1.3,
            "momentum": 1.1, "volatility": 1.4, "trend_strength": 0.8, "range_pct": 1.4,
            "return_1": 0.4, "return_5": 1.1, "return_20": 2.2, "frac_diff_pct": 0.1,
            "cusum_event": 1.0, "body_pct": 0.3, "hour_ist": 11.0, "source": "mock",
        }

    ranked = {
        "status": "ok",
        "as_of": "2026-11-30",
        "nifty_above_sma200": True,
        "nifty_above_sma50": True,
        "recommendations": [
            {"rank": 1, "symbol": "RELIANCE", "sector": "ENERGY_POWER", "last_close": 1390.5, "predicted_15d_gross_pct": 2.2, "predicted_15d_net_pct": 1.88, "suggested_budget_inr": 3500.0, "suggested_qty": 2},
        ],
        "all_ranked": [
            {"rank": 1, "symbol": "RELIANCE", "sector": "ENERGY_POWER", "last_close": 1390.5, "predicted_15d_gross_pct": 2.2, "predicted_15d_net_pct": 1.88},
        ],
    }
    mock_deep = {
        "RELIANCE": {"symbol": "RELIANCE", "deep_pred_15d_pct": 1.9, "q10_raw_pct": -1.1, "q90_raw_pct": 4.9, "conformal_low_90_pct": -2.8, "conformal_high_90_pct": 6.8, "conformal_width_90_pct": 9.6, "uncertainty_abstain": False},
    }

    monkeypatch.setattr(umd, "get_live_quote", fake_quote)
    monkeypatch.setattr(umd, "compute_features", fake_features)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda historical_data=None, capital=50_000.0: ranked)
    monkeypatch.setattr(r_mod, "get_readiness_snapshot", lambda: {"paper_ready": True, "swing_oos_ready": True, "intraday_oos_ready": False, "live_capital_ready": False, "recommended_strategy": "swing_15d_cnc_delivery", "blocking_reasons": []})
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda historical_data=None: mock_deep)
    monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "ready", "torch_installed": True})
    monkeypatch.setattr(ad_mod.ai_debate_engine, "fetch_live_headlines", lambda sym, limit=3: [])
    monkeypatch.setattr(de_mod.ai_debate_engine, "fetch_live_news", lambda sym: "NO_CATALYST")

    gemini_turns = []

    class _FakeHttpResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict:
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, json: dict | None = None):
            gemini_turns.append(json)
            if len(gemini_turns) == 1:
                return _FakeHttpResp(200, {
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [{
                                "functionCall": {"name": "analyze_nse_stock_setup", "args": {"symbol": "RELIANCE", "capital": 50000}},
                                "thoughtSignature": "sig_step_1",
                            }],
                        }
                    }]
                })
            # Second turn: verify tool output returned in functionResponse & emit grounded natural language
            last_parts = (json or {}).get("contents", [])[-1].get("parts", [])
            assert last_parts[0]["functionResponse"]["name"] == "analyze_nse_stock_setup"
            assert last_parts[0]["functionResponse"]["response"]["result"]["verdict"] == "BUY"
            return _FakeHttpResp(200, {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{"text": "RELIANCE passes the 15d Swing CNC setup (BUY at ₹1390.5, +1.88% net)."}],
                    }
                }]
            })

    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", _FakeAsyncClient)

    with TestClient(app) as client:
        res = client.post("/api/v1/chat", json={"message": "Should I take a swing position in RELIANCE?", "session_id": "react_test"})
        assert res.status_code == 200
        body = res.json()
        assert body["agent_mode"] == "autonomous_tool_calling"
        assert body["answer_source"] == "gemini_react_tool_agent"
        assert body["tool_calls_trace"][0]["tool"] == "analyze_nse_stock_setup"
        assert "unified_quant_oracle" in body["tools_run"]
        assert body["cards"]["trade_plan"]["symbol"] == "RELIANCE"
        assert body["cards"]["deep_quant_conformal"]["conformal_high_90_pct"] == 6.8


def test_sme_finance_responses_reflect_actual_state_without_hardcoded_companies(monkeypatch):
    from finance.agents.parliament import AdversarialDebateParliament
    from finance.cns import CentralNervousSystem

    cns = CentralNervousSystem()
    cns.reset_user_business(
        company_name="Mehta Components Pvt Ltd",
        bank_cash=20_000.0,
        tax_vault=0.0,
        monthly_burn=150_000.0,
        use_live_date=False,
    )
    cns.add_custom_invoice("Zebra Motors", 500_000.0, gst_rate=0.18, due_days=30)
    monkeypatch.setattr(cns.assistant, "try_answer", lambda msg, history=None: None)

    health_res = cns.process_user_message("General liquidity review")
    assert "Mehta Components Pvt Ltd" in health_res["plain_language_summary"]
    assert "Reliance Infra" not in health_res["causal_explanation"]

    res = cns.process_user_message("activate wormhole")
    assert "Zebra Motors" in " ".join(res["top_recommended_actions"])
    assert "Reliance" not in " ".join(res["top_recommended_actions"])
    assert "debate_transcript" in res
    transcript = AdversarialDebateParliament.deliberate(
        cns.state.active_wormholes[0], cns.predict_current_singularity(), cns.state.physics_state
    )
    assert len(transcript.arguments) == 5
    assert "88% behavioral compliance" not in transcript.arguments[-1].argument
