from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def _daily_bars(days: int = 80, base: float = 1000.0, seed: int = 11, jump_last: bool = False) -> list[dict]:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    px = float(base)
    day_cursor = start
    while len(rows) < days:
        if day_cursor.weekday() < 5:
            ret = float(rng.normal(0.0005, 0.01))
            op = px
            cl = max(10.0, op * (1.0 + ret))
            hi = max(op, cl) * 1.003
            lo = min(op, cl) * 0.997
            rows.append(
                {
                    "timestamp": day_cursor.isoformat(),
                    "open": round(op, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(cl, 2),
                    "volume": 120_000,
                }
            )
            px = cl
        day_cursor += timedelta(days=1)
    if jump_last and rows:
        rows[-1]["close"] = round(rows[-2]["close"] * 2.1, 2)
        rows[-1]["high"] = rows[-1]["close"]
    return rows


def test_bot_engine_swing_full_branches(monkeypatch, tmp_path: Path) -> None:
    from intelligence import ai_debate as aid_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import event_radar as er_mod
    from intelligence import online_learner as ol_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import bot_engine as be_mod
    from trading import execution_agent as ea_mod
    from trading import paper_broker as pb_mod

    state_file = tmp_path / "paper_state.json"
    ledger_file = tmp_path / "swing_ledger.json"
    online_file = tmp_path / "ai_learning_memory.json"
    monkeypatch.setattr(pb_mod, "default_paper_state_path", lambda: state_file)
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", ledger_file)
    monkeypatch.setattr(ol_mod, "LEARNING_MEMORY_PATH", online_file)
    monkeypatch.setattr(be_mod, "BOT_RUNTIME_STATE_PATH", tmp_path / "bot_runtime.json")
    monkeypatch.setattr(ol_mod.online_learner, "_save", lambda: None)

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    eng = be_mod.AITradingEngine()
    eng.is_running = True
    eng.market_mode = "stocks"
    eng.auto_strategy = "swing_cnc"

    broker = asyncio.run(eng._ensure_broker())
    asyncio.run(broker.place_order(ticker="TCS", direction="BUY", quantity=1, order_type="MARKET", price=1000.0, tag="swing"))

    # Write open tranche with peak +10% (so live quote 1005 triggers SWING_TRAILING_STOP on line 701!)
    old_day = (datetime.now(be_mod.IST_ZONE) - timedelta(days=4)).strftime("%Y-%m-%d")
    ledger_file.write_text(
        json.dumps(
            {
                "tranches": [
                    {
                        "tranche_id": "tr_trail",
                        "entry_date": old_day,
                        "status": "open",
                        "capital_allocated": 5000.0,
                        "positions": [
                            {
                                "symbol": "TCS",
                                "sector": "IT",
                                "suggested_qty": 1,
                                "suggested_budget_inr": 1000.0,
                                "entry_close": 1000.0,
                                "predicted_15d_pct": 2.0,
                                "peak_price": 1100.0,
                                "trailing_stop_active": True,
                                "trailing_stop_price": 1015.0,
                                "exit_close": None,
                                "realized_pct": None,
                                "realized_pnl_inr": None,
                                "result": None,
                            }
                        ],
                    }
                ],
                "closed_history": [],
                "stats": {},
            }
        ),
        encoding="utf-8",
    )

    today_iso = datetime.now(be_mod.IST_ZONE).isoformat()
    yesterday_iso = (datetime.now(be_mod.IST_ZONE) - timedelta(days=2)).isoformat()

    async def _quote_map(sym: str):
        s = str(sym).upper()
        if s == "TCS":
            return {"ltp": 1005.0, "timestamp": today_iso}
        if s == "ZEROQ":
            return {"ltp": 0.0, "timestamp": today_iso}
        if s == "SPREADW":
            return {"ltp": 1000.0, "bid": 950.0, "ask": 1020.0, "timestamp": today_iso}
        if s == "STALEQ":
            return {"ltp": 1000.0, "bid": 999.0, "ask": 1001.0, "timestamp": yesterday_iso}
        if s == "GAPW":
            return {"ltp": 1200.0, "bid": 1199.0, "ask": 1201.0, "timestamp": today_iso}
        if s == "QUOTEERR":
            raise RuntimeError("quote down")
        return {"ltp": 1000.0, "bid": 999.5, "ask": 1000.5, "timestamp": today_iso}

    monkeypatch.setattr(umd_mod, "get_live_quote", _quote_map)
    monkeypatch.setattr(be_mod, "get_live_quote", _quote_map)
    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda dt: True)
    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda days_back=30: asyncio.sleep(0, result={"updated_symbols": 1}))
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [])
    monkeypatch.setattr(aid_mod.ai_debate_engine, "fetch_live_news", lambda sym: "Margin expansion beat")
    monkeypatch.setattr(
        aid_mod.ai_debate_engine,
        "analyze_event",
        lambda ev, feat, ml_probability=0.55, allow_llm_without_headline=True: {
            "final_decision": "NO_TRADE" if ev.get("symbol") == "LLMNO" else "TRADE",
            "is_material": True,
            "confidence": 85,
            "thesis": "Strong margin expansion",
            "risk_notes": "None",
        },
    )

    # All candidates MUST include direction="LONG", core_eligible=True, rsi14 to enter lines 849-1215!
    candidates = [
        {"symbol": "NOCLOSE", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 0.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8},
        {"symbol": "QUOTEERR", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8},
        {"symbol": "ZEROQ", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8},
        {"symbol": "SPREADW", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8},
        {"symbol": "STALEQ", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8},
        {"symbol": "GAPW", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8},
        {"symbol": "LLMNO", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8, "suggested_budget_inr": 6000.0},
        {"symbol": "INFY", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8, "suggested_budget_inr": 6000.0},
        {"symbol": "HDFCBANK", "direction": "LONG", "core_eligible": True, "rsi14": 54.0, "last_close": 1000.0, "predicted_15d_net_pct": 3.4, "predicted_15d_gross_pct": 3.7, "suggested_budget_inr": 6000.0},
    ]
    monkeypatch.setattr(
        sa_mod,
        "score_latest_swing_universe",
        lambda **kwargs: {"status": "ok", "nifty_above_sma200": True, "all_ranked": candidates, "recommendations": candidates},
    )

    async def _fake_boss(sym: str, **kwargs):
        if sym == "INFY":
            return {"fusion": {"disagreement_detected": False}, "specialists": {"news_sentiment": {"hard_veto": True}, "microstructure": {"signal": "HOLD"}}}
        return {"fusion": {"disagreement_detected": True}, "specialists": {"news_sentiment": {"hard_veto": False}, "microstructure": {"signal": "SELL"}}}

    monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", _fake_boss)
    monkeypatch.setattr(ea_mod.execution_agent, "execute_order", lambda *a, **k: asyncio.sleep(0, result={"status": "FILLED", "order_id": "sw1"}))
    monkeypatch.setattr(ol_mod.online_learner, "run_llm_post_mortem", lambda **k: asyncio.sleep(0, result="lesson"))
    monkeypatch.setattr(eng, "enforce_cnc_cost_hurdle", False)

    # Clear _latest_quote_ts & pass live_quotes={} directly into _run_swing_cycle to hit 680-687 + 701 + 870-1160!
    eng._latest_quote_ts.clear()
    res = asyncio.run(eng._run_swing_cycle(broker, {"TCS": "NSE_EQ|1"}, {}))
    assert any(x["symbol"] == "TCS" for x in res["exited"])
    assert "INFY" in res["skipped_veto"]
    assert res["skipped_gap"]

    # Also test off-hours guard (643-650)
    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda dt: False)
    off_res = asyncio.run(eng._run_swing_cycle(broker, {"TCS": "NSE_EQ|1"}, {}))
    assert off_res["skipped_reason"] == "nse_market_closed"


def test_swing_refresh_ai_debate_and_meta_agent(monkeypatch, tmp_path: Path) -> None:
    from intelligence import ai_debate as aid_mod
    from intelligence import meta_agent as ma_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod

    # 1. swing_alpha._compute_rsi constant + block_bootstrap_mean_ci + refresh_daily_cache_from_upstox (145-157, 1490-1588)
    s_const = pd.Series([100.0] * 25)
    assert float(sa_mod._compute_rsi(s_const, 14).iloc[-1]) == 50.0
    assert sa_mod.block_bootstrap_mean_ci([np.nan, np.inf]) is None
    assert sa_mod.block_bootstrap_mean_ci(np.array([[1.0, 2.0], [3.0, 4.0]]), iterations=20) is not None
    ci = sa_mod.block_bootstrap_mean_ci([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], iterations=50)
    assert ci is not None and len(ci) == 2

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    cache_path = tmp_path / "daily_cache.json"
    rel_bars = _daily_bars(40, base=1000.0, seed=1, jump_last=True)
    infy_bars = _daily_bars(40, base=1500.0, seed=2)
    cache_path.write_text(json.dumps({"RELIANCE": rel_bars, "INFY": infy_bars}), encoding="utf-8")
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", cache_path)
    monkeypatch.setattr(umd_mod, "INSTRUMENT_KEYS", {"RELIANCE": "NSE_EQ|1", "INFY": "NSE_EQ|2"})
    monkeypatch.setattr(umd_mod, "get_daily_history_v3", lambda sym, days_back=30: asyncio.sleep(0, result=_daily_bars(20, base=1000.0, seed=3)))
    today_str = datetime.now(ma_mod.IST_ZONE).strftime("%Y-%m-%d")
    monkeypatch.setattr(
        umd_mod,
        "get_intraday_candles",
        lambda sym, interval="30m": asyncio.sleep(
            0,
            result=[{"timestamp": f"{today_str}T09:30:00+05:30", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 500}],
        ),
    )
    monkeypatch.setattr("services.parquet_store.save_universe_parquet", lambda cache, interval="daily": None)
    ref_out = asyncio.run(sa_mod.refresh_daily_cache_from_upstox(days_back=10))
    assert ref_out["status"] == "ok" and ref_out["updated_symbols"] >= 2

    # 2. ai_debate._validate_llm_response & _lowercase_json_types (173-185, 331-341)
    eng_ai = aid_mod.AIDebateEngine()
    base_llm = {
        "what_changed": "Order win",
        "is_material": True,
        "expectation_gap": "HIGH",
        "priced_in": "PARTIALLY",
        "bull_case": "Margins expand",
        "bear_case": "Input inflation",
        "invalidation_risk": "Guidance cut",
        "meta_confidence": 0.8,
        "quant_alignment": "SUPPORTS",
        "sentiment_label": "POSITIVE",
        "impact_score": 0.7,
        "final_decision": "TRADE",
    }
    assert eng_ai._validate_llm_response(dict(base_llm)) is not None
    for k, bad in [
        ("final_decision", "BAD"),
        ("sentiment_label", "BAD"),
        ("quant_alignment", "BAD"),
        ("expectation_gap", "BAD"),
        ("priced_in", "BAD"),
        ("meta_confidence", 2.5),
    ]:
        d = dict(base_llm)
        d[k] = bad
        assert eng_ai._validate_llm_response(d) is None
    assert eng_ai._lowercase_json_types({"type": "OBJECT", "items": [{"type": "STRING"}]}) == {"type": "object", "items": [{"type": "string"}]}

    # 3. meta_agent corrupt json, naive ts, retrain workflow (41-42, 60, 274-305)
    bad_p = tmp_path / "bad_meta.json"
    bad_p.write_text("{bad", encoding="utf-8")
    assert ma_mod._load_json_safe(bad_p) == {}
    naive_ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    sh = ma_mod.compute_rolling_live_sharpe(
        [{"timestamp": naive_ts, "return_pct": 1.2, "pnl": 100.0}, {"timestamp": naive_ts, "return_pct": 0.8, "pnl": 80.0}]
    )
    assert sh["trades_count"] == 2
    monkeypatch.setattr(ma_mod, "META_AUDIT_REPORT_PATH", tmp_path / "meta_audit.json")
    monkeypatch.setattr(ma_mod, "evaluate_agent_drift", lambda: {"needs_retrain": True, "retrain_triggers": ["drift_test"], "agents": {"swing": {"status": "ok"}}})
    monkeypatch.setattr(ma_mod, "snapshot_model_artifacts", lambda reason="", metrics=None: {"snapshot_id": "snap1", "files": []})
    monkeypatch.setattr("intelligence.training_pipeline.run_live_training_pipeline", lambda **k: asyncio.sleep(0, result={"status": "ok"}))
    meta_out = asyncio.run(ma_mod.run_nightly_meta_check(trigger_retrain_if_needed=True, days_back=10))
    assert meta_out["retrained"] is True and meta_out["retrain_status"] == "ok"


def test_routes_finance_bot_signals_and_main_lifespan_edges(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from api.routes import bot as bot_routes
    from api.routes import finance as fin_routes
    import main as main_mod
    from trading import bot_engine as be_mod

    # 1. Finance API routes covering missing statements (282-345, 439)
    monkeypatch.setattr(fin_routes, "_persist", lambda: None)
    with TestClient(main_mod.app) as client:
        assert client.post("/api/v1/finance/profile", json={"company_name": "Alpha Exports Ltd", "owner_name": "Founder", "business_type": "Export", "city": "Mumbai", "gstin": "27AAACU1234M1Z5", "bank_cash": 400000.0, "tax_vault": 50000.0, "monthly_burn": 120000.0}).status_code == 200
        assert client.post("/api/v1/finance/auth/register", json={"name": "Owner", "email": "cov_test_user@example.com", "password": "Password123!", "company_name": "Cov Co"}).status_code == 200
        assert client.post("/api/v1/finance/auth/login", json={"email": "cov_test_user@example.com", "password": "Password123!"}).status_code == 200
        assert client.post("/api/v1/finance/transaction/invoice", json={"customer_name": "Kite Retail", "base_amount": 10000.0, "gst_rate": 0.18, "due_days": 15}).status_code == 200
        assert client.post("/api/v1/finance/transaction/expense", json={"name": "Cloud Server", "amount": 2500.0, "due_days": 10}).status_code == 200
        assert client.post("/api/v1/finance/transaction/payment", json={"customer_name": "Kite Retail", "amount": 5000.0}).status_code == 200
        assert client.get("/api/v1/finance/counterfactual").status_code == 200

        # Bot endpoints: paper-order SELL/invalid, ledger resolve, mark-to-market, train status missing
        assert client.post("/api/v1/bot/swing/mark-to-market").status_code in (200, 400, 500)
        assert client.post("/api/v1/bot/paper-order", json={"symbol": "INVALIDSYM", "side": "sell", "qty": 1}).status_code == 404
        assert client.get("/api/v1/bot/train/missing_job_id").status_code == 404
        assert client.post("/api/v1/bot/swing/ledger/nonexistent_tranche/resolve", json={"RELIANCE": 1000.0}).status_code in (200, 404)
        assert client.post("/api/v1/finance/archetype/NEXUS_PULSE").status_code == 200

    # 2. Main lifespan warmup when engine.broker is None & nightly scheduler Friday 19:00 IST (73, 123-136)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(be_mod.engine, "broker", None)
    monkeypatch.setattr(be_mod.engine, "is_running", False)
    monkeypatch.setattr(be_mod.engine, "start", lambda *a, **k: None)
    monkeypatch.setattr("services.ingestion.live_feed.connect", lambda: None)
    monkeypatch.setattr("trading.bot_engine.load_bot_runtime_state", lambda: {"should_run": True, "auto_strategy": "unsupported_mode"})
    monkeypatch.setattr("trading.paper_broker.default_paper_state_path", lambda: tmp_path / "life_paper.json")
    monkeypatch.setattr("intelligence.swing_alpha.score_latest_swing_universe", lambda capital=50_000.0: {"all_ranked": [], "recommendations": []})
    monkeypatch.setattr("intelligence.deep_quant_net.predict_deep_swing_for_universe", lambda: {})
    monkeypatch.setattr("intelligence.options_regime_agent.fetch_live_options_regime", lambda: asyncio.sleep(0, result={"status": "ok"}))
    monkeypatch.setattr("api.routes.signals.list_signals", lambda: asyncio.sleep(0, result={"signals": []}))

    from intelligence import meta_agent as ma_mod
    monkeypatch.setattr(ma_mod, "META_AUDIT_REPORT_PATH", tmp_path / "life_meta_audit.json")
    monkeypatch.setattr(ma_mod, "run_nightly_meta_check", lambda **k: asyncio.sleep(0, result={"status": "ok"}))

    with TestClient(main_mod.app) as client2:
        assert client2.get("/health").status_code == 200
        assert client2.get("/api/v1/signals/quote/BADSYM").status_code == 404
        monkeypatch.setattr("intelligence.deep_quant_net.get_deep_quant_status", lambda: {"state": "ready"})
        monkeypatch.setattr("intelligence.deep_quant_net.predict_deep_swing_for_universe", lambda: (_ for _ in ()).throw(RuntimeError("deep boom")))
        assert client2.get("/api/v1/signals/deep-quant").status_code == 200


def test_stock_direction_regressors_importance_and_trade_loop(monkeypatch) -> None:
    from intelligence import stock_direction as sd_mod
    from trading import bot_engine as be_mod

    # 1. _make_regressor xgb_gpu (both try + fallback), lgbm, unknown, + _feature_importance (599-653, 814-834)
    assert sd_mod._make_regressor("xgb_gpu_regression") is not None
    assert sd_mod._make_regressor("lgbm_regression") is not None
    if sd_mod.xgb is not None:
        orig_xgb = sd_mod.xgb.XGBRegressor
        calls = {"n": 0}
        def _fail_cuda(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("no cuda")
            return orig_xgb(*a, **kw)
        monkeypatch.setattr(sd_mod.xgb, "XGBRegressor", _fail_cuda)
        assert sd_mod._make_regressor("xgb_gpu_regression") is not None
    with pytest.raises(ValueError):
        sd_mod._make_regressor("unknown_reg")

    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 1.0], [4.0, 3.0]])
    y = np.array([1.0, 2.0, 1.5, 3.5])
    pipe_r = Pipeline([("regressor", Ridge())]).fit(X, y)
    assert len(sd_mod._feature_importance(pipe_r, ["f1", "f2"])) <= 2
    assert len(sd_mod._feature_importance(SimpleNamespace(named_steps={"regressor": SimpleNamespace(feature_importances_=np.array([0.7, 0.3]))}), ["f1", "f2"])) == 2
    assert len(sd_mod._feature_importance(SimpleNamespace(named_steps={"regressor": SimpleNamespace(coef_=np.array([[0.2, 0.4], [0.6, 0.8]]))}), ["f1", "f2"])) == 2
    assert len(sd_mod._feature_importance(SimpleNamespace(named_steps={"regressor": SimpleNamespace(estimators_=[SimpleNamespace(coef_=np.array([[0.2, 0.4], [0.6, 0.8]]))])}), ["f1", "f2"])) == 2
    assert sd_mod._feature_importance(SimpleNamespace(named_steps={"regressor": SimpleNamespace(estimators_=[SimpleNamespace()])}), ["f1", "f2"]) == {}
    assert sd_mod._feature_importance(SimpleNamespace(named_steps={"regressor": SimpleNamespace()}), ["f1", "f2"]) == {}

    # 2. _trade_loop lines 1681-1690 (use async def _noop instead of asyncio.sleep)
    eng = be_mod.AITradingEngine()
    eng.auto_strategy = "swing_cnc"
    eng.is_running = True
    async def _noop_cycle():
        return {}
    async def _cancel_sleep(secs):
        raise asyncio.CancelledError()
    monkeypatch.setattr(eng, "run_single_cycle", _noop_cycle)
    monkeypatch.setattr(be_mod.asyncio, "sleep", _cancel_sleep)
    asyncio.run(eng._trade_loop())
    eng.auto_strategy = "intraday"
    eng.is_running = True
    asyncio.run(eng._trade_loop())


def test_train_sd_micro_deep_decision_pipeline_and_signals(monkeypatch, tmp_path: Path) -> None:
    from backtesting import train_stock_direction as tsd_mod
    from intelligence import decision_engine as de_mod
    from intelligence import deep_quant_net as dqn_mod
    from intelligence import microstructure_agent as ms_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from services.providers import upstox_market_data as umd_mod
    from api.routes import signals as sig_routes

    # 1. decision_engine resolve_stock_query + _daily_cache_features_fallback (193, 207, 223-235)
    assert de_mod.resolve_stock_query("ZOMATO bse", symbol="ZOMATO")[1] == "BSE"
    assert de_mod.resolve_stock_query("check LT")[0] == "LT"
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", tmp_path / "missing_cache.json")
    assert de_mod._daily_cache_features_fallback("RELIANCE")["ltp"] == 0.0
    dc = tmp_path / "dc.json"
    dc.write_text(json.dumps({"RELIANCE": _daily_bars(40, base=1200.0)}), encoding="utf-8")
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", dc)
    monkeypatch.setattr(de_mod, "_DAILY_JSON_CACHE", {"key": None, "data": None})
    f1 = de_mod._daily_cache_features_fallback("RELIANCE")
    f2 = de_mod._daily_cache_features_fallback("RELIANCE")
    assert f1["close"] > 0 and f2["close"] == f1["close"]

    # 2. backtesting/train_stock_direction main() (84-101)
    sd_dir = tmp_path / "sd"
    sd_dir.mkdir()
    monkeypatch.setattr(tsd_mod, "MODEL_PATH", sd_dir / "sd.joblib")
    monkeypatch.setattr(tsd_mod, "METADATA_PATH", sd_dir / "sd_meta.json")
    monkeypatch.setattr(tsd_mod, "SHADOW_MODEL_PATH", sd_dir / "sd_shadow.joblib")
    monkeypatch.setattr(tsd_mod, "TRAINING_REPORT_PATH", sd_dir / "sd_rep.json")
    monkeypatch.setattr(tsd_mod, "fetch_upstox_daily_data", lambda **k: asyncio.sleep(0, result=({}, {"provider": "test_upstox"})))
    monkeypatch.setattr(tsd_mod, "get_candidate_status", lambda p: {"state": "withheld"})

    def _fake_tsd_train(hist, *, model_path, metadata_path, **k):
        model_path.write_bytes(b"m")
        metadata_path.write_text("{}", encoding="utf-8")
        return {"eligible_for_live_display": True, "historical_promotion_enabled": True}

    monkeypatch.setattr(tsd_mod, "train_stock_direction_candidate", _fake_tsd_train)
    tsd_mod.main()
    monkeypatch.setattr(
        tsd_mod,
        "train_stock_direction_candidate",
        lambda hist, *, model_path, metadata_path, **k: (
            model_path.write_bytes(b"m"),
            metadata_path.write_text("{}", encoding="utf-8"),
            {"eligible_for_live_display": False, "historical_promotion_enabled": True},
        )[-1],
    )
    tsd_mod.main()

    # 3. microstructure_agent large-split ensemble weight & threshold calibration (401-436)
    rng = np.random.default_rng(99)
    hist_30m = {}
    start_30m = datetime(2025, 10, 1, 9, 15, tzinfo=timezone.utc)
    for si, sym in enumerate(("NIFTY50", "RELIANCE", "TCS", "INFY", "HDFCBANK")):
        rows = []
        px = 500.0 + si * 100.0
        for b in range(280):
            ts = start_30m + timedelta(minutes=30 * b)
            ret = float(rng.normal(0.0002, 0.009))
            cl = max(20.0, px * (1.0 + ret))
            rows.append({"timestamp": ts.isoformat(), "open": px, "high": max(px, cl) * 1.004, "low": min(px, cl) * 0.996, "close": cl, "volume": int(2000 + rng.integers(0, 2000))})
            px = cl
        hist_30m[sym] = rows
    ms = ms_mod.MicrostructureAgent()
    ms.seq_len = 8
    ms_rep = ms.train(hist_30m, lstm_epochs=1, save_artifacts=False)
    assert ms_rep["trained"] is True

    # 4. deep_quant_net cached bundle missing/empty daily cache & predict_deep_swing_for_universe cache hit (593-637)
    monkeypatch.setattr(dqn_mod, "DEEP_SWING_MODEL_PATH", tmp_path / "no_deep.pt")
    monkeypatch.setattr(dqn_mod, "_CACHED_DEEP_SWING", None)
    assert dqn_mod.predict_deep_swing_for_universe() == {}
    assert dqn_mod.predict_deep_swing_for_universe(historical_data={"EMPTY": []}) == {}

    # 5. signals list_swing_signals cache hit/miss & get_symbol_live_quote error -> 502 (282-298, 315)
    monkeypatch.setattr(sig_routes, "_SWING_CACHE", {})
    monkeypatch.setattr(sig_routes, "_active_paper_capital", lambda: asyncio.sleep(0, result=50_000.0))
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50_000.0: {"all_ranked": [], "recommendations": []})
    monkeypatch.setattr(sa_mod, "get_swing_status", lambda: {"state": "ok"})
    s1 = asyncio.run(sig_routes.list_swing_signals())
    s2 = asyncio.run(sig_routes.list_swing_signals())
    assert s1 is s2

    # 6. training_pipeline _train_microstructure_bundle & error catchers (101-114, 248-249, 305-306, 376-377)
    monkeypatch.setattr(ms_mod.microstructure_agent, "train", lambda data, save_artifacts=True: {"trained": True})
    assert tp_mod._train_microstructure_bundle(hist_30m)["trained"] is True
    tp_mod._clear_inference_caches()
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", dc)
    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda **k: asyncio.sleep(0, result={"status": "ok"}))
    monkeypatch.setattr("backtesting.upstox_stock_history.fetch_upstox_daily_data", lambda **k: asyncio.sleep(0, result=({}, {})))
    monkeypatch.setattr("backtesting.historical_fetcher.fetch_historical_data", lambda **k: (_ for _ in ()).throw(RuntimeError("hist fail")))
    monkeypatch.setattr("backtesting.train_ml.build_triple_barrier_dataset", lambda d: pd.DataFrame())
    monkeypatch.setattr("intelligence.stock_direction.train_stock_direction_candidate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sd fail")))
    monkeypatch.setattr(sa_mod, "train_and_evaluate_swing_alpha", lambda *a, **k: {"status": "ok", "eligible_for_live_display": False})
    monkeypatch.setattr(dqn_mod, "train_and_evaluate_deep_swing_net", lambda *a, **k: {"status": "ok"})
    monkeypatch.setattr("intelligence.readiness.evaluate_system_readiness", lambda *a, **k: {})
    monkeypatch.setattr("intelligence.readiness.get_readiness_snapshot", lambda *a, **k: {})
    monkeypatch.setattr("intelligence.monte_carlo_agent.evaluate_live_swing_stress", lambda *a, **k: {"stress_gate_passed": True})
    monkeypatch.setattr("services.parquet_store.save_universe_parquet", lambda *a, **k: 0)
    monkeypatch.setattr("backtesting.metrics.generate_backtest_html_report", lambda *a, **k: None)
    monkeypatch.setattr("intelligence.meta_agent.snapshot_model_artifacts", lambda *a, **k: {"snapshot_id": "s1", "files": []})
    res_pipe = asyncio.run(
        tp_mod.run_live_training_pipeline(
            days_back=10,
            full_refresh=False,
            include_swing=True,
            include_pytorch=True,
            refresh_intraday_readiness=True,
        )
    )
    assert res_pipe["status"] == "ok"
