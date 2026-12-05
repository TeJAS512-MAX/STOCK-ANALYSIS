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


def test_refresh_daily_cache_repairs_corporate_split_seam(tmp_path, monkeypatch):
    import asyncio
    import json
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd

    cache_file = tmp_path / "historical_candles_upstox_daily.json"
    seeded = {
        "TECHM": [
            {"timestamp": "2026-10-28T00:00:00+05:30", "open": 1770.0, "high": 1785.0, "low": 1765.0, "close": 1776.6, "volume": 1000},
            {"timestamp": "2026-10-29T00:00:00+05:30", "open": 1776.0, "high": 1780.0, "low": 1760.0, "close": 1769.6, "volume": 1100},
            {"timestamp": "2026-10-30T00:00:00+05:30", "open": 1772.0, "high": 1795.0, "low": 1768.0, "close": 1790.8, "volume": 1200},
            {"timestamp": "2026-11-02T00:00:00+05:30", "open": 890.0, "high": 898.0, "low": 885.0, "close": 893.4, "volume": 2400},
        ],
        "INFY": [
            {"timestamp": "2026-10-30T00:00:00+05:30", "open": 1495.0, "high": 1505.0, "low": 1490.0, "close": 1500.0, "volume": 1000},
            {"timestamp": "2026-11-02T00:00:00+05:30", "open": 1502.0, "high": 1515.0, "low": 1498.0, "close": 1510.0, "volume": 1050},
        ],
    }
    cache_file.write_text(json.dumps(seeded), encoding="utf-8")
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", cache_file)
    monkeypatch.setattr(umd, "get_market_data_token", lambda: "valid_dummy_token")

    fetch_days_seen: list[tuple[str, int]] = []

    async def fake_history_v3(sym: str, days_back: int = 30):
        fetch_days_seen.append((sym, days_back))
        if sym == "TECHM":
            recent = [
                {"timestamp": "2026-10-28T00:00:00+05:30", "open": 885.0, "high": 892.5, "low": 882.5, "close": 888.3, "volume": 2000},
                {"timestamp": "2026-10-29T00:00:00+05:30", "open": 888.0, "high": 890.0, "low": 880.0, "close": 884.8, "volume": 2200},
                {"timestamp": "2026-10-30T00:00:00+05:30", "open": 886.0, "high": 897.5, "low": 884.0, "close": 895.4, "volume": 2400},
                {"timestamp": "2026-11-02T00:00:00+05:30", "open": 890.0, "high": 898.0, "low": 885.0, "close": 893.4, "volume": 2400},
            ]
            if days_back >= 3650:
                return [
                    {"timestamp": "2026-10-27T00:00:00+05:30", "open": 875.0, "high": 884.0, "low": 872.0, "close": 880.0, "volume": 1900},
                    *recent,
                ]
            return recent
        return seeded["INFY"]

    monkeypatch.setattr(umd, "get_daily_history_v3", fake_history_v3)

    res = asyncio.run(sa_mod.refresh_daily_cache_from_upstox(days_back=30, full_refresh=False))
    assert res["status"] == "ok"
    assert res["repaired_split_symbols"] == ["TECHM"]
    assert ("TECHM", 3650) in fetch_days_seen
    assert ("INFY", 3650) not in fetch_days_seen

    updated = json.loads(cache_file.read_text(encoding="utf-8"))
    techm_by_date = {b["timestamp"][:10]: b["close"] for b in updated["TECHM"]}
    assert techm_by_date["2026-10-30"] == 895.4
    assert techm_by_date["2026-10-27"] == 880.0


def test_bot_train_endpoint_and_react_agent_training_tools(tmp_path, monkeypatch):
    import asyncio
    import json
    from main import app
    from core import config as cfg_mod
    from intelligence import ai_debate as ad_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import meta_agent as meta_mod
    from intelligence import monte_carlo_agent as mc_mod
    from intelligence import readiness as r_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from backtesting import historical_fetcher as hf_mod
    from backtesting import metrics as bm_mod
    from services import parquet_store as pq_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    monkeypatch.setenv("ALLOW_LIVE_LLM_IN_TESTS", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "test_key_react")
    monkeypatch.delenv("FREEMODEL_API_KEY", raising=False)
    monkeypatch.setattr(cfg_mod.get_settings(), "live_trading_enabled", False)

    cache_file = tmp_path / "daily_cache.json"
    cache_file.write_text(
        json.dumps({"RELIANCE": [{"timestamp": "2026-11-30T00:00:00+05:30", "close": 1400.0}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", cache_file)

    async def fake_refresh(days_back: int = 45, full_refresh: bool = False):
        return {"status": "ok", "updated_symbols": 1, "repaired_split_symbols": ["TECHM"]}

    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", fake_refresh)
    monkeypatch.setattr(
        sa_mod,
        "train_and_evaluate_swing_alpha",
        lambda historical_data, **kwargs: {
            "swing_oos_ready": True,
            "data_through": "2026-11-30T00:00:00+05:30",
            "symbols_count": 66,
            "labeled_samples": 148000,
            "gates": {"blind_holdout_net_profit_positive": True},
            "summary": {"combined_net_profit": 35100.5, "combined_profit_factor": 1.56, "combined_outperformance_vs_benchmark": 8200.0},
            "blind_holdout": {"mean_net_profit": 1450.25, "min_offset_net_profit": 840.0, "max_offset_net_profit": 1910.0, "mean_daily_spearman_ic": 0.028, "worst_offset_max_drawdown_pct": 8.1},
        },
    )
    monkeypatch.setattr(
        dq_mod,
        "train_and_evaluate_deep_swing_net",
        lambda historical_data, **kwargs: {
            "passed_blind_holdout": True,
            "data_through": "2026-11-30T00:00:00+05:30",
            "symbols_count": 66,
            "total_sequence_samples": 146000,
            "conformal_calibration": {"prod_conformal_q90_pct": 2.75, "blind_holdout_empirical_coverage_pct": 84.5},
            "blind_holdout": {"mean_net_profit": 1180.4, "min_offset_net_profit": 850.0, "max_offset_net_profit": 1620.0, "mean_daily_spearman_ic": 0.011},
        },
    )
    monkeypatch.setattr(
        r_mod,
        "get_readiness_snapshot",
        lambda: {
            "paper_ready": True,
            "swing_oos_ready": True,
            "intraday_oos_ready": False,
            "live_capital_ready": False,
            "live_trading_enabled": False,
            "recommended_strategy": "swing_15d_cnc_delivery",
            "blocking_reasons": ["daily_model_qualified"],
        },
    )
    monkeypatch.setattr(
        sa_mod,
        "score_latest_swing_universe",
        lambda capital=50_000.0: {
            "recommendations": [
                {"rank": 1, "symbol": "INFY", "sector": "IT", "last_close": 1520.0, "predicted_15d_net_pct": 2.1, "predicted_15d_gross_pct": 2.42, "suggested_budget_inr": 4900.0, "suggested_qty": 3},
            ]
        },
    )

    async def fake_fetch_30m(**kwargs):
        return {"RELIANCE": [{"timestamp": "2026-11-30T00:00:00+05:30", "open": 1400.0, "high": 1410.0, "low": 1390.0, "close": 1400.0, "volume": 1000}]}

    monkeypatch.setattr(hf_mod, "fetch_historical_data", fake_fetch_30m)
    monkeypatch.setattr(pq_mod, "save_universe_parquet", lambda *args, **kwargs: 1)
    monkeypatch.setattr(tp_mod, "_train_microstructure_bundle", lambda data: {"status": "ok", "trained": True, "validation_metrics": {"roc_auc": 0.62}})
    monkeypatch.setattr(mc_mod, "evaluate_live_swing_stress", lambda **kwargs: {"stress_gate_passed": True})
    monkeypatch.setattr(r_mod, "evaluate_system_readiness", lambda **kwargs: r_mod.get_readiness_snapshot())
    monkeypatch.setattr(bm_mod, "generate_backtest_html_report", lambda **kwargs: "<html>mock</html>")
    monkeypatch.setattr(meta_mod, "snapshot_model_artifacts", lambda **kwargs: {"version_tag": "mock-test", "files_backed_up": 0})

    paper = PaperBroker(initial_capital=50_000.0, state_path=None)

    async def fake_ensure_broker():
        return paper

    async def fake_run_cycle(auto_strategy="swing_cnc"):
        return {
            "cycle": 7,
            "auto_strategy": auto_strategy or "swing_cnc",
            "timestamp": "2026-11-30T04:30:00+00:00",
            "quotes_refreshed": 1,
            "protected_swing_symbols": [],
            "swing_summary": {"status": "evaluated", "orders_placed": 0},
            "account": await paper.get_account(),
        }

    monkeypatch.setattr(be_mod.engine, "_ensure_broker", fake_ensure_broker)
    monkeypatch.setattr(be_mod.engine, "run_single_cycle", fake_run_cycle)

    with TestClient(app) as client:
        train_resp = client.post(
            "/api/v1/bot/train",
            json={"days_back": 45, "epochs": 2, "run_paper_cycle": True, "auto_strategy": "swing_cnc", "target_profit_inr": 1000.0},
        )
        assert train_resp.status_code == 200
        tb = train_resp.json()
        assert tb["status"] == "ok"
        assert tb["cache_refresh"]["repaired_split_symbols"] == ["TECHM"]
        assert tb["swing_model"]["blind_holdout_net_profit_inr"] == 1450.25
        assert tb["pytorch_model"]["blind_holdout_net_profit_inr"] == 1180.4
        assert tb["top_swing_candidates"][0]["symbol"] == "INFY"
        assert tb["paper_cycle"]["cycle"] == 7
        assert tb["paper_cycle"]["target_profit_inr"] == 1000.0
        assert tb["paper_cycle"]["remaining_to_target_inr"] == 1000.0

    # Fail-closed guard: live non-paper broker cannot be executed via paper-trading step
    class _LiveGuardBroker:
        is_paper = False

    async def fake_live_broker():
        return _LiveGuardBroker()

    monkeypatch.setattr(be_mod.engine, "_ensure_broker", fake_live_broker)
    blocked = asyncio.run(tp_mod.run_live_paper_trading_step(auto_strategy="swing_cnc", target_profit_inr=1000.0))
    assert blocked["status"] == "blocked"
    monkeypatch.setattr(be_mod.engine, "_ensure_broker", fake_ensure_broker)

    # Verify ReAct AI Agent calls both live training and live paper cycle tools
    turns = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self.status_code = 200
            self._payload = payload
            self.text = str(payload)

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, json: dict | None = None):
            turns.append(json)
            if len(turns) == 1:
                return _FakeResp({"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "train_models_with_live_upstox_data", "args": {"days_back": 45, "epochs": 2}}}]}}]})
            if len(turns) == 2:
                return _FakeResp({"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "execute_live_paper_trading_cycle", "args": {"auto_strategy": "swing_cnc", "target_profit_inr": 1000}}}]}}]})
            return _FakeResp({"candidates": [{"content": {"role": "model", "parts": [{"text": "Retrained Swing (+1450.25 blind OOS) and PyTorch (+1180.4), repaired TECHM split seam, ran Paper Cycle #7 (remaining gap Rs.1000)."}]}}]})

    monkeypatch.setattr(ad_mod.httpx, "AsyncClient", _FakeClient)

    with TestClient(app) as client:
        chat_resp = client.post(
            "/api/v1/chat",
            json={"message": "Train the model live and run a paper cycle for 1000 profit", "session_id": "train_react_test"},
        )
        assert chat_resp.status_code == 200
        cb = chat_resp.json()
        assert cb["agent_mode"] == "autonomous_tool_calling"
        assert "live_training_pipeline" in cb["tools_run"]
        assert "live_paper_trading_cycle" in cb["tools_run"]
        assert cb["cards"]["training_report"]["swing_model"]["blind_holdout_net_profit_inr"] == 1450.25
        assert cb["cards"]["paper_cycle"]["cycle"] == 7
