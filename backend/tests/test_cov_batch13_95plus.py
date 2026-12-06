from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def _daily_bars(days: int = 420, base: float = 1000.0, drift: float = 0.0008, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    px = float(base)
    day_cursor = start
    while len(rows) < days:
        if day_cursor.weekday() < 5:
            ret = drift + float(rng.normal(0.0, 0.011))
            op = px
            cl = max(10.0, op * (1.0 + ret))
            hi = max(op, cl) * (1.0 + abs(float(rng.normal(0.0, 0.004))))
            lo = min(op, cl) * (1.0 - abs(float(rng.normal(0.0, 0.004))))
            rows.append(
                {
                    "timestamp": day_cursor.isoformat(),
                    "open": round(op, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(cl, 2),
                    "volume": int(100_000 + rng.integers(0, 50_000)),
                }
            )
            px = cl
        day_cursor += timedelta(days=1)
    return rows


def test_paper_arena_deep_conformal_and_warm_learner(monkeypatch, tmp_path: Path) -> None:
    from intelligence import online_learner as ol_mod
    from intelligence import paper_arena as pa_mod

    symbols = ["NIFTY50", "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "TITAN"]
    hist = {
        sym: _daily_bars(420, base=2000.0 if sym == "NIFTY50" else 900.0 + i * 110.0, drift=0.0005 + i * 0.00015, seed=10 + i)
        for i, sym in enumerate(symbols)
    }

    report_path = tmp_path / "paper_arena_report.json"
    online_path = tmp_path / "ai_learning_memory.json"
    monkeypatch.setattr(pa_mod, "ARENA_REPORT_PATH", report_path)
    monkeypatch.setattr(ol_mod, "LEARNING_MEMORY_PATH", online_path)
    import copy
    monkeypatch.setattr(ol_mod.online_learner, "_state", copy.deepcopy(ol_mod.online_learner._state))
    monkeypatch.setattr(ol_mod.online_learner, "_save", lambda: online_path.write_text("{}", encoding="utf-8"))

    # Temporarily unset PYTEST_CURRENT_TEST so warm_online_learner=True & save_report=True paths run into tmp_path
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(pa_mod, "DATA_DIR", tmp_path)

    # Also provide a stub intraday subprocess so line 765 runs without spawning a full heavy child
    (tmp_path / "historical_candles_90d.json").write_text("{}", encoding="utf-8")

    async def _fake_subproc(*args, **kwargs):
        return {"status": "ok", "verdict": "PROFITABLE", "sessions": 5}

    monkeypatch.setattr(pa_mod, "_run_intraday_arena_subprocess", _fake_subproc)

    res = asyncio.run(
        pa_mod.run_paper_arena_simulation(
            historical_data=hist,
            intraday_data=None,
            initial_capital=20_000.0,
            arena_sessions=30,
            deep_epochs=2,
            ml_mode="aggressive",
            warm_online_learner=True,
            save_report=True,
            run_llm_post_mortem=False,
        )
    )
    assert res["status"] == "ok"
    assert res["online_learner_warmed"] is True
    assert report_path.is_file()


def test_stock_direction_and_shadow_modules(monkeypatch, tmp_path: Path) -> None:
    from backtesting import stock_direction_cross_sectional_shadow as cs_mod
    from backtesting import stock_direction_shadow as sds_mod
    from intelligence import stock_direction as sd_mod

    bars = _daily_bars(80, base=500.0, seed=31)
    mkt = _daily_bars(80, base=24000.0, seed=32)

    # 1. build_direction_dataset settings fallback & validation errors
    with pytest.raises(ValueError):
        sd_mod.build_direction_dataset({"RELIANCE": bars}, commission_pct=120.0, slippage_pct=0.05)
    ds_default = sd_mod.build_direction_dataset({"NIFTY50": mkt, "RELIANCE": bars, "EMPTY": [], "SHORT": bars[:5]})
    assert not ds_default.empty

    # 2. predict_next_session guard branches (1220..1274)
    model_path = tmp_path / "sd_model.joblib"
    bundle_ok = {
        "model": SimpleNamespace(predict=lambda X: np.array([0.8])),
        "metadata": {
            "schema_version": sd_mod.MODEL_SCHEMA_VERSION,
            "eligible_for_live_display": True,
            "trained_symbols": ["RELIANCE"],
            "execution_costs": {"commission_pct": 0.03, "slippage_pct": 0.02},
            "market_context_symbols": ["NIFTY50"],
            "features": sd_mod.FEATURE_COLUMNS + sd_mod.MARKET_FEATURE_COLUMNS,
            "artifact_training": {"through": bars[-1]["timestamp"][:10]},
            "model_type": "stub",
            "data_source": "test",
        },
    }
    monkeypatch.setattr(sd_mod, "_load_bundle", lambda p=model_path: bundle_ok)
    monkeypatch.setattr(sd_mod, "_execution_costs_match", lambda meta: True)

    with pytest.raises(ValueError, match="older schema"):
        monkeypatch.setattr(sd_mod, "_load_bundle", lambda p=model_path: {**bundle_ok, "metadata": {**bundle_ok["metadata"], "schema_version": "old"}})
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, market_candles=mkt)

    monkeypatch.setattr(sd_mod, "_load_bundle", lambda p=model_path: {**bundle_ok, "metadata": {**bundle_ok["metadata"], "eligible_for_live_display": False}})
    with pytest.raises(ValueError, match="baseline gate"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, shadow_mode=False, market_candles=mkt)

    monkeypatch.setattr(sd_mod, "_load_bundle", lambda p=model_path: bundle_ok)
    with pytest.raises(ValueError, match="shadow mode"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, shadow_mode=False, market_candles=mkt, model_override=bundle_ok["model"])
    with pytest.raises(ValueError, match="No trained history"):
        sd_mod.predict_next_session("INFY", bars, model_path=model_path, market_candles=mkt)

    monkeypatch.setattr(sd_mod, "_execution_costs_match", lambda meta: False)
    with pytest.raises(ValueError, match="execution costs differ"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, market_candles=mkt)
    monkeypatch.setattr(sd_mod, "_execution_costs_match", lambda meta: True)

    with pytest.raises(ValueError, match="NIFTY50 market context is required"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, market_candles=None)
    with pytest.raises(ValueError, match="Insufficient NIFTY50"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, market_candles=[{"timestamp": "not_a_date", "open": 100.0, "high": 100.0, "low": 99.0, "close": -1.0, "volume": 0}])
    with pytest.raises(ValueError, match="Insufficient valid daily candles"):
        sd_mod.predict_next_session("RELIANCE", bars[:5], model_path=model_path, market_candles=mkt)

    misaligned_mkt = _daily_bars(120, base=24000.0, seed=99)
    with pytest.raises(ValueError, match="not aligned"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, market_candles=misaligned_mkt)

    stale_meta = {**bundle_ok["metadata"], "artifact_training": {"through": "2024-01-01"}}
    monkeypatch.setattr(sd_mod, "_load_bundle", lambda p=model_path: {**bundle_ok, "metadata": stale_meta})
    with pytest.raises(ValueError, match="stale"):
        sd_mod.predict_next_session("RELIANCE", bars, model_path=model_path, shadow_mode=False, market_candles=mkt)

    monkeypatch.setattr(sd_mod, "_load_bundle", lambda p=model_path: bundle_ok)
    with pytest.raises(ValueError, match="non-finite"):
        sd_mod.predict_next_session(
            "RELIANCE",
            bars,
            model_path=model_path,
            shadow_mode=True,
            market_candles=mkt,
            model_override=SimpleNamespace(predict=lambda X: np.array([np.nan])),
        )

    # 3. stock_direction_shadow & cross_sectional_shadow _read_log + resolve edges + main()
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not_a_list: 1}", encoding="utf-8")
    with pytest.raises(ValueError):
        sds_mod._read_log(bad_json)
    with pytest.raises(ValueError):
        cs_mod._read_log(bad_json)

    missing_keys = tmp_path / "missing_keys.json"
    missing_keys.write_text(json.dumps([{"symbol": "TCS"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        sds_mod._read_log(missing_keys)
    with pytest.raises(ValueError):
        cs_mod._read_log(missing_keys)

    entries = [
        {"symbol": "TCS", "as_of": bars[-1]["timestamp"], "candidate_id": "c1", "decision": "TRADE", "expected_net_return_pct": 0.4, "actual_net_return_pct": 0.2},
        {"symbol": "NOSYM", "as_of": bars[-1]["timestamp"], "candidate_id": "c1", "decision": "TRADE", "expected_net_return_pct": 0.4, "actual_net_return_pct": None},
        {"symbol": "RELIANCE", "as_of": "2099-01-01T00:00:00+00:00", "candidate_id": "c1", "decision": "TRADE", "expected_net_return_pct": 0.4, "actual_net_return_pct": None},
    ]
    assert sds_mod._resolve_pending_predictions(entries, {"RELIANCE": bars}, 0.03, 0.02) == 0

    cs_entries = [{**e, "rank_score": 0.5} for e in entries]
    assert cs_mod._resolve_pending(cs_entries, {"RELIANCE": bars}, 0.03, 0.02) == 0
    with pytest.raises(ValueError, match="NIFTY50"):
        cs_mod._latest_session_rows({"RELIANCE": bars}, ["RELIANCE"], "2024-01-01")
    assert cs_mod._latest_session_rows({"NIFTY50": mkt, "EMPTY": [], "SHORT": bars[:5]}, ["EMPTY", "SHORT"], "2024-01-01").empty

    cs_valid = [
        {"symbol": "RELIANCE", "as_of": bars[-2]["timestamp"], "target_date": bars[-1]["timestamp"], "next_open": 100.0, "next_close": 101.0, "candidate_id": "c1", "rank_score": 0.9, "decision": "TRADE", "expected_net_return_pct": 0.5, "actual_net_return_pct": 0.9},
        {"symbol": "TCS", "as_of": bars[-2]["timestamp"], "target_date": bars[-1]["timestamp"], "next_open": 200.0, "next_close": 199.0, "candidate_id": "c1", "rank_score": 0.1, "decision": "TRADE", "expected_net_return_pct": 0.2, "actual_net_return_pct": -0.5},
    ]
    assert cs_mod._candidate_metrics(cs_valid, "c1")["mean_session_spearman_correlation"] == 1.0

    # Run shadow CLI main() with mocked sync recorder + async fetcher
    async def _fake_fetch(*args, **kwargs):
        return ({}, {"provider": "test_upstox", "fetched_symbols": ["RELIANCE"], "failed_symbols": {}})

    def _fake_shadow_eval(*args, **kwargs):
        return {"status": "ok", "predictions": 1}

    monkeypatch.setattr(sds_mod, "fetch_upstox_daily_data", _fake_fetch)
    monkeypatch.setattr(cs_mod, "fetch_upstox_daily_data", _fake_fetch)
    monkeypatch.setattr(sds_mod, "record_shadow_predictions", _fake_shadow_eval)
    monkeypatch.setattr(cs_mod, "record_cross_sectional_shadow_predictions", _fake_shadow_eval)
    import sys
    monkeypatch.setattr(sys, "argv", ["prog"])
    sds_mod.main()
    cs_mod.main()


def test_bot_engine_boss_decision_and_intraday_non_pytest_paths(monkeypatch, tmp_path: Path) -> None:
    from intelligence import ai_debate as aid_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import decision_engine as de_mod
    from intelligence import event_radar as er_mod
    from intelligence import ml_filter as mlf_mod
    from intelligence import opportunity_ranker as or_mod
    from intelligence import online_learner as ol_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import bot_engine as be_mod
    from trading import execution_agent as ea_mod
    from trading import paper_broker as pb_mod

    state_file = tmp_path / "paper_state.json"
    ledger_file = tmp_path / "swing_ledger.json"
    online_file = tmp_path / "online.json"
    monkeypatch.setattr(pb_mod, "default_paper_state_path", lambda: state_file)
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", ledger_file)
    monkeypatch.setattr(ol_mod, "LEARNING_MEMORY_PATH", online_file)
    monkeypatch.setattr(be_mod, "BOT_RUNTIME_STATE_PATH", tmp_path / "bot_runtime_state.json")
    monkeypatch.setattr(ol_mod.online_learner, "_save", lambda: None)

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    eng = be_mod.AITradingEngine()
    eng.is_running = True
    eng.market_mode = "stocks"
    eng.auto_strategy = "swing_cnc"
    eng.broker = None
    eng.enforce_cnc_cost_hurdle = False

    # Open tranche in ledger to exercise get_live_quote + trailing stop exit in swing cycle (680-704)
    old_day = (datetime.now(be_mod.IST_ZONE) - timedelta(days=3)).strftime("%Y-%m-%d")
    ledger_file.write_text(
        json.dumps(
            {
                "tranches": [
                    {
                        "tranche_id": "tr_1",
                        "entry_date": old_day,
                        "status": "open",
                        "capital_allocated": 5000.0,
                        "positions": [
                            {
                                "symbol": "TCS",
                                "suggested_qty": 1,
                                "entry_close": 1000.0,
                                "peak_price": 1050.0,
                                "trailing_stop_active": True,
                                "trailing_stop_price": 1020.0,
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

    broker = asyncio.run(eng._ensure_broker())
    assert broker is not None
    asyncio.run(broker.place_order(ticker="TCS", direction="BUY", quantity=1, order_type="MARKET", price=1000.0, tag="swing_15d_cnc"))

    today_iso = datetime.now(be_mod.IST_ZONE).isoformat()
    yesterday_iso = (datetime.now(be_mod.IST_ZONE) - timedelta(days=2)).isoformat()

    async def _fake_quote(sym: str):
        s = str(sym).upper()
        if s == "TCS":
            return {"ltp": 1010.0, "timestamp": today_iso, "bid_qty": 200, "ask_qty": 100}
        if s == "INFY":
            return {"ltp": 1500.0, "timestamp": yesterday_iso, "bid_qty": 100, "ask_qty": 100}
        if s == "HDFCBANK":
            raise RuntimeError("quote error")
        return {"ltp": 1000.0, "timestamp": today_iso, "bid_qty": 300, "ask_qty": 150}

    monkeypatch.setattr(umd_mod, "get_live_quote", _fake_quote)
    monkeypatch.setattr(be_mod, "get_live_quote", _fake_quote)
    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda dt: True)
    monkeypatch.setattr(be_mod, "_is_nse_intraday_open", lambda dt: True)
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [])
    monkeypatch.setattr(aid_mod.ai_debate_engine, "fetch_live_news", lambda sym: "Strong earnings beat")
    monkeypatch.setattr(
        aid_mod.ai_debate_engine,
        "analyze_event",
        lambda ev, feat, ml_probability=0.55, allow_llm_without_headline=True: {
            "final_decision": "TRADE",
            "confidence": 82,
            "thesis": "Positive beat",
            "risk_notes": "None",
        },
    )
    monkeypatch.setattr(
        sa_mod,
        "score_latest_swing_universe",
        lambda **kwargs: {
            "status": "ok",
            "regime_filter_passed": True,
            "all_ranked": [
                {"symbol": "INFY", "rank": 1, "last_close": 1500.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8, "features": {"rsi14": 55}, "eligible_for_entry": True, "suggested_budget_inr": 6000.0},
                {"symbol": "HDFCBANK", "rank": 2, "last_close": 1600.0, "predicted_15d_net_pct": 3.4, "predicted_15d_gross_pct": 3.7, "features": {"rsi14": 54}, "eligible_for_entry": True, "suggested_budget_inr": 6000.0},
                {"symbol": "RELIANCE", "rank": 3, "last_close": 1000.0, "predicted_15d_net_pct": 3.3, "predicted_15d_gross_pct": 3.6, "features": {"rsi14": 53}, "eligible_for_entry": True, "suggested_budget_inr": 6000.0},
                {"symbol": "ICICIBANK", "rank": 4, "last_close": 1000.0, "predicted_15d_net_pct": 3.2, "predicted_15d_gross_pct": 3.5, "features": {"rsi14": 52}, "eligible_for_entry": True, "suggested_budget_inr": 6000.0},
            ],
            "recommendations": [
                {"symbol": "INFY", "rank": 1, "last_close": 1500.0, "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.8, "suggested_budget_inr": 6000.0},
                {"symbol": "HDFCBANK", "rank": 2, "last_close": 1600.0, "predicted_15d_net_pct": 3.4, "predicted_15d_gross_pct": 3.7, "suggested_budget_inr": 6000.0},
                {"symbol": "RELIANCE", "rank": 3, "last_close": 1000.0, "predicted_15d_net_pct": 3.3, "predicted_15d_gross_pct": 3.6, "suggested_budget_inr": 6000.0},
                {"symbol": "ICICIBANK", "rank": 4, "last_close": 1000.0, "predicted_15d_net_pct": 3.2, "predicted_15d_gross_pct": 3.5, "suggested_budget_inr": 6000.0},
            ],
        },
    )

    async def _fake_boss(sym: str, **kwargs):
        if sym == "RELIANCE":
            return {"fusion": {"disagreement_detected": True}, "specialists": {"news_sentiment": {"hard_veto": True}, "microstructure": {"signal": "HOLD"}}}
        return {"fusion": {"disagreement_detected": True, "approved": True, "score": 0.6}, "specialists": {"news_sentiment": {"hard_veto": False}, "microstructure": {"signal": "SELL"}}}

    monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", _fake_boss)
    monkeypatch.setattr(ea_mod.execution_agent, "execute_order", lambda *a, **k: asyncio.sleep(0, result={"status": "FILLED", "order_id": "ord_1"}))
    monkeypatch.setattr("intelligence.options_regime_agent.fetch_live_options_regime", lambda: asyncio.sleep(0, result={"status": "ok", "options_score": 0.1}))
    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda days_back=30: asyncio.sleep(0, result={"updated_symbols": 1}))
    monkeypatch.setattr(ol_mod.online_learner, "run_llm_post_mortem", lambda **k: asyncio.sleep(0, result="lesson saved"))

    # Trigger swing cycle (exits TCS via trailing stop, skips stale INFY & failed HDFCBANK, vetoes RELIANCE via boss hard_veto, halves ICICIBANK qty)
    res_swing = asyncio.run(eng.run_single_cycle("swing_cnc"))
    assert "exited" in res_swing["swing_summary"]

    # Also test BossAgent directly with missing 30m candles -> parquet fallback & feature_store update (165-169, 228-260)
    monkeypatch.setattr(umd_mod, "get_candles", lambda *a, **k: asyncio.sleep(0, result=[]))
    monkeypatch.setattr("services.parquet_store.load_symbol_candles_parquet", lambda sym, interval="30m": _daily_bars(45, base=1000.0))
    monkeypatch.setattr(aid_mod.ai_debate_engine, "fetch_live_headlines", lambda sym, n=6: [{"headline": f"{sym} wins contract", "source": "Test"}])
    boss_direct = asyncio.run(ba_mod.evaluate_symbol_boss("RELIANCE", capital=50_000.0, preloaded={"swing_data": {"all_ranked": []}, "deep_map": {}, "options_data": {"options_score": 0.1}}))
    assert "fusion" in boss_direct

    # Decision engine non-pytest boss path (565-582)
    monkeypatch.setattr(umd_mod, "compute_features", lambda sym, interval="30m": asyncio.sleep(0, result={"symbol": sym, "ltp": 1000.0, "close": 1000.0, "open": 995.0, "rsi": 55.0, "ema9": 1005.0, "ema21": 995.0, "atr14": 12.0, "vol_ratio": 1.4, "macd_hist": 1.2, "bb_pct_b": 0.6}))
    monkeypatch.setattr("services.providers.upstox_market_data.get_daily_history_v3", lambda sym, days_back=260: asyncio.sleep(0, result=_daily_bars(240, base=1000.0)))
    de_res = asyncio.run(de_mod.answer_stock_question("Should I buy RELIANCE?", symbol="RELIANCE", capital=50_000.0, use_llm=False))
    assert de_res["symbol"] == "RELIANCE"

    # Intraday cycle coverage: 1289-1292, 1315-1316, 1344, 1349, 1365-1370
    eng.auto_strategy = "intraday"
    monkeypatch.setattr(umd_mod, "compute_features", lambda sym, interval="30m": asyncio.sleep(0, result=None))
    asyncio.run(eng.run_single_cycle())

    # Only NIFTY50 returned -> no equity features (1315-1316)
    monkeypatch.setattr(
        umd_mod,
        "compute_features",
        lambda sym, interval="30m": asyncio.sleep(
            0,
            result={"symbol": sym, "timestamp": today_iso, "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "ltp": 101.0, "volume": 1000, "ema9": 102.0, "ema21": 99.0, "atr14": 1.0, "rsi": 55.0},
        )
        if sym == "NIFTY50"
        else asyncio.sleep(0, result=None),
    )
    asyncio.run(eng.run_single_cycle())

    # SHORT paper block (1349) then SHORT breadth veto (1365-1370)
    monkeypatch.setattr(
        umd_mod,
        "compute_features",
        lambda sym, interval="30m": asyncio.sleep(
            0,
            result={"symbol": sym, "timestamp": today_iso, "open": 105.0, "high": 105.0, "low": 99.0, "close": 100.0, "ltp": 100.0, "volume": 5000, "vol_ratio": 2.0, "ema9": 105.0, "ema21": 100.0, "atr14": 2.0, "rsi": 35.0, "prev_rsi": 42.0, "vwap": 100.2, "momentum": -2.0, "bb_pct_b": 0.2},
        ),
    )
    monkeypatch.setattr(or_mod, "best_candidate", lambda ranked, min_score=40.0: {"symbol": "INFY", "candidate_direction": "SHORT", "opportunity_score": 72.0, "open": 105.0, "close": 100.0, "ltp": 100.0, "ema9": 98.0, "ema21": 102.0, "atr14": 2.0, "rsi": 35.0})
    asyncio.run(eng.run_single_cycle())
    monkeypatch.setattr(pb_mod.PaperBroker, "is_paper", property(lambda self: False))
    asyncio.run(eng.run_single_cycle())

    # _trade_loop clean CancelledError on sleep (1681-1690)
    async def _run_loop_once():
        calls = {"n": 0}
        async def _fake_sleep(secs):
            calls["n"] += 1
            if calls["n"] >= 1:
                raise asyncio.CancelledError()
        monkeypatch.setattr(be_mod.asyncio, "sleep", _fake_sleep)
        monkeypatch.setattr(eng, "run_single_cycle", lambda: asyncio.sleep(0))
        eng.is_running = True
        await eng._trade_loop()

    asyncio.run(_run_loop_once())


def test_main_routes_signals_bot_and_finance_cns_edges(monkeypatch, tmp_path: Path) -> None:
    from api.routes import bot as bot_routes
    from api.routes import signals as sig_routes
    from finance.assistant import FinanceAssistant, extract_customer_name, extract_expense_name
    from finance.cns import CentralNervousSystem
    import main as main_mod
    from services.providers import upstox_market_data as umd_mod

    # 1. ManualPaperOrderRequest alias validators
    req_alias = bot_routes.ManualPaperOrderRequest(symbol="RELIANCE", side="buy", qty=2)
    assert req_alias.direction == "BUY" and req_alias.quantity == 2
    with pytest.raises(ValueError):
        bot_routes.ManualPaperOrderRequest(symbol="RELIANCE", side="invalid", qty=2)
    with pytest.raises(ValueError):
        bot_routes.ManualPaperOrderRequest(symbol="RELIANCE", direction="BUY", qty=0)

    # 2. Finance assistant helper & CNS remaining branches
    assert extract_customer_name("client acme labs worth 5000") == "Acme Labs"
    assert extract_customer_name("random words") == "Client"
    assert extract_expense_name("office rent") == "Office / Facility Rent"
    assert extract_expense_name("loan emi") == "Bank Loan EMI"
    assert extract_expense_name("staff salary") == "Employee Payroll"
    assert extract_expense_name("power bill") == "Electricity Bill"
    assert extract_expense_name("vendor Acme Corp amount 500") == "Acme Corp"
    assert extract_expense_name("misc") == "Operational Expense"

    cns = CentralNervousSystem()
    assert cns.set_archetype("Custom Micro Co").business.name
    assert cns.set_archetype("STEEL_TRADER").business.name
    assert cns.set_archetype("NEXUS_PULSE").business.name
    assert cns.set_archetype("VASTRAKALA").business.name
    cns.state.business.monthly_burn_rate = 0
    cns.recompute_physics_and_genome()
    # Record full payment to mark invoice PAID (201)
    unpaid = next(i for i in cns.state.invoices if i.status != "PAID")
    pay = cns.record_customer_payment(unpaid.customer_name, unpaid.unpaid_cash + 100.0)
    assert pay["new_bank_cash"] >= 0

    fa = FinanceAssistant(cns)
    assert fa.try_answer("draft reminder for Client") is not None
    assert fa.try_answer("can i afford 10 rupees") is not None

    # Query explanation & imminent singularity wormhole (707-726, 806-818)
    monkeypatch.setattr(cns.assistant, "try_answer", lambda msg: None)
    assert "exact_numbers" in cns.process_user_message("what is gst accrual wormhole?")
    cns.state.active_wormholes = []
    cns.state.physics_state.bank_cash = 1000.0
    cns.recompute_physics_and_genome()
    assert "exact_numbers" in cns.process_user_message("how is my money?")

    # 3. Signals non-pytest cache hit/miss & NIFTY50 context (175-182, 192-240, 259-260)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sig_routes, "_SIGNALS_CACHE", {"ts": 0.0, "payload": None})
    monkeypatch.setattr(sig_routes, "get_candidate_status", lambda: {"state": "qualified_research", "requires_market_context": True})
    monkeypatch.setattr(umd_mod, "get_daily_history_v3", lambda sym, days_back=90: asyncio.sleep(0, result=[]))
    monkeypatch.setattr(sig_routes, "_active_paper_capital", lambda: asyncio.sleep(0, result=50_000.0))
    monkeypatch.setattr("intelligence.swing_alpha.score_latest_swing_universe", lambda capital=50_000.0: {"all_ranked": [{"symbol": "RELIANCE", "predicted_15d_net_pct": 2.0}]})
    monkeypatch.setattr("intelligence.deep_quant_net.predict_deep_swing_for_universe", lambda: {"RELIANCE": {"deep_pred_15d_pct": 2.5}})
    monkeypatch.setattr(sig_routes, "_analyze_symbol", lambda sym, *a, **k: asyncio.sleep(0, result={"symbol": sym, "confidence": 80}))
    out1 = asyncio.run(sig_routes.list_signals())
    out2 = asyncio.run(sig_routes.list_signals())
    assert len(out1["signals"]) > 0 and out2 is out1

    # 4. Main lifespan warmup & nightly scheduler branches (73-141)
    monkeypatch.setattr("services.ingestion.live_feed.connect", lambda: None)
    monkeypatch.setattr(main_mod, "settings", SimpleNamespace(**{**main_mod.settings.__dict__, "live_trading_enabled": False, "paper_trading_initial_capital": 50_000.0}))
    monkeypatch.setattr("trading.bot_engine.load_bot_runtime_state", lambda: {"should_run": False})
    monkeypatch.setattr("trading.paper_broker.default_paper_state_path", lambda: tmp_path / "main_paper.json")
    monkeypatch.setattr("intelligence.options_regime_agent.fetch_live_options_regime", lambda: asyncio.sleep(0, result={"status": "ok", "options_score": 0.1}))

    from intelligence import meta_agent as ma_mod
    monkeypatch.setattr(ma_mod, "META_AUDIT_REPORT_PATH", tmp_path / "meta_audit.json")
    monkeypatch.setattr(ma_mod, "run_nightly_meta_check", lambda **k: asyncio.sleep(0, result={"status": "ok"}))

    from fastapi.testclient import TestClient
    with TestClient(main_mod.app) as client:
        r = client.get("/health")
        assert r.status_code == 200
