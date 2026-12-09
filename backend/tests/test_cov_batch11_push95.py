"""Batch 11 coverage push (>=95% target): bot_engine retries/exits/kill-switch, swing_alpha cache, training_pipeline fallbacks, paper_arena edge cases."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd


async def test_bot_engine_swing_risk_retry_stress_and_intraday_exits(tmp_path, monkeypatch) -> None:
    import core.config as cfg_mod
    from intelligence import ai_debate as ad_mod
    from intelligence import event_radar as er_mod
    from intelligence import exit_engine as ee_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import online_learner as ol_mod
    from intelligence import opportunity_ranker as or_mod
    from intelligence import options_regime_agent as opt_mod
    from intelligence import readiness as rd_mod
    from intelligence import rss_ingester as rss_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker
    import trading.paper_broker as pb_mod

    eng = be_mod.AITradingEngine()
    monkeypatch.setattr(be_mod, "BOT_RUNTIME_STATE_PATH", tmp_path / "rt.json")
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr(pb_mod, "default_paper_state_path", lambda: None)

    # 1. reset_paper_account with reset_learning=True
    eng.broker = PaperBroker(initial_capital=100_000.0, state_path=None)
    monkeypatch.setattr(ol_mod.online_learner, "reset", lambda keep_llm_lessons=True: None)
    r_ok = await eng.reset_paper_account(initial_capital=100_000.0, clear_ledger=False, reset_learning=True)
    assert r_ok["status"] == "ok"

    # 2. _run_swing_cycle: max_tranches_active (3/3), stress gate veto (non-pytest), capital_cap_reached
    tranches = [{"tranche_id": f"t{i}", "status": "open", "entry_date": "2026-11-01", "positions": []} for i in range(3)]
    (tmp_path / "ledger.json").write_text(json.dumps({"schema_version": 1, "tranches": tranches}), encoding="utf-8")
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": True})
    res_max = await eng._run_swing_cycle(eng.broker, {"TCS": "NSE_EQ|TCS"}, {})
    assert "max_tranches_active" in (res_max.get("skipped_reason") or "")

    # Empty ledger -> monte_carlo_stress_gate_failed (mock __file__ to tmp_path/trading/bot_engine.py)
    (tmp_path / "ledger.json").write_text(json.dumps({"schema_version": 1, "tranches": []}), encoding="utf-8")
    (tmp_path / "trading").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "monte_carlo_stress_report.json").write_text(json.dumps({"stress_gate_passed": False}), encoding="utf-8")
    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda days_back=30: asyncio.sleep(0, result={"updated_symbols": 0}))
    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda dt=None: True)
    monkeypatch.setattr(be_mod, "__file__", str(tmp_path / "trading" / "bot_engine.py"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        res_stress = await eng._run_swing_cycle(eng.broker, {}, {})
        assert res_stress["skipped_reason"] == "monte_carlo_stress_gate_failed"
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch11")

    # capital_cap_reached (deployed >= 50%)
    pb_full = PaperBroker(initial_capital=100_000.0, state_path=None)
    await pb_full.place_order(ticker="WIPRO", direction="BUY", quantity=100, order_type="MARKET", price=600.0)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=100000.0: {"status": "ok", "all_ranked": []})
    res_cap = await eng._run_swing_cycle(pb_full, {}, {})
    assert "capital_cap_reached" in (res_cap.get("skipped_reason") or "")

    # 3. _run_swing_cycle risk reduce-and-retry (success, then exception on retry), qty==0, quote error/missing timestamp
    pb_r = PaperBroker(initial_capital=100_000.0, state_path=None)
    eng.broker = pb_r
    monkeypatch.setattr(cfg_mod.get_settings(), "max_position_size_pct", 25.0)
    monkeypatch.setattr(
        sa_mod,
        "score_latest_swing_universe",
        lambda capital=100000.0: {
            "status": "ok",
            "all_ranked": [
                {"symbol": "ERRQ", "sector": "IT", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 3.0, "last_close": 100.0, "rsi14": 50.0, "rank": 1},
                {"symbol": "ZEROQ", "sector": "IT", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 3.0, "last_close": 100.0, "rsi14": 50.0, "suggested_budget_inr": 10.0, "rank": 2},
                {"symbol": "TCS", "sector": "IT", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.85, "last_close": 1000.0, "rsi14": 50.0, "suggested_budget_inr": 5000.0, "rank": 3},
                {"symbol": "INFY", "sector": "IT", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.85, "last_close": 1000.0, "rsi14": 50.0, "suggested_budget_inr": 5000.0, "rank": 4},
            ],
        },
    )
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda s, include_simulated=False: [])

    async def _rq(sym: str):
        if sym == "ERRQ":
            raise RuntimeError("quote error")
        return {"symbol": sym, "ltp": 1000.0, "bid": 999.0, "ask": 1001.0}  # notice no timestamp -> price_age=inf

    monkeypatch.setattr(be_mod, "get_live_quote", _rq)
    monkeypatch.setattr(be_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": True, "reasons": []})
    risk_calls = {"n": 0}

    def _risk_eval(**kw):
        risk_calls["n"] += 1
        sym_r = kw["ticker"]
        if sym_r == "TCS" and risk_calls["n"] == 1:
            return SimpleNamespace(approved=False, approved_quantity=2, reasons=["reduce"])
        if sym_r == "TCS":
            return SimpleNamespace(approved=True, approved_quantity=2, reasons=[])
        if risk_calls["n"] == 3:
            return SimpleNamespace(approved=False, approved_quantity=1, reasons=["reduce2"])
        raise RuntimeError("retry risk halt")

    monkeypatch.setattr(eng.risk_manager, "evaluate_trade", _risk_eval)
    eng.is_running = True
    res_ret = await eng._run_swing_cycle(pb_r, {}, {})
    assert "retry risk halt" in (res_ret.get("skipped_reason") or "") and eng.is_running is False

    # 4. _run_intraday_cycle: live gate block, news error, SHORT nifty uptrend veto, non-EOD exit before 15:15
    monkeypatch.setattr(be_mod, "_is_nse_intraday_open", lambda dt=None: True)
    fake_live_b = SimpleNamespace(is_paper=False)
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": False})
    await eng._run_intraday_cycle(fake_live_b, {"TCS": "NSE_EQ|TCS"}, set())

    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": True})
    monkeypatch.setattr(rss_mod, "ingest_public_news", lambda: (_ for _ in ()).throw(RuntimeError("rss err")))
    fixed_11am = datetime(2026, 12, 7, 11, 0, tzinfo=be_mod.IST_ZONE)
    fixed_11am_utc = fixed_11am.astimezone(timezone.utc)
    now_ts = (fixed_11am_utc - timedelta(minutes=5)).isoformat()
    feats_short = {
        "NIFTY50": {"symbol": "NIFTY50", "timestamp": now_ts, "close": 24100.0, "open": 24000.0, "ema9": 24120.0, "ema21": 24000.0, "ltp": 24100.0, "rsi": 55.0, "sma20": 24000.0},
        "TCS": {"symbol": "TCS", "timestamp": now_ts, "close": 3850.0, "open": 3800.0, "ema9": 3840.0, "ema21": 3810.0, "ltp": 3850.0, "vol_ratio": 1.6, "atr14": 25.0, "rsi": 72.0, "sma20": 3820.0, "macd": -0.5, "macd_signal": 0.0, "macd_hist": -0.5, "bb_pct_b": 0.9, "volatility": 1.2, "momentum": -0.5, "trend_strength": 0.5, "range_pct": 1.3},
    }
    monkeypatch.setattr(umd_mod, "compute_features", lambda sym, interval="30m": asyncio.sleep(0, result=feats_short.get(sym)))
    monkeypatch.setattr(or_mod, "score", lambda f: {**f, "opportunity_score": 82.0, "candidate_direction": "SHORT"})
    monkeypatch.setattr(or_mod, "rank", lambda xs: xs)
    monkeypatch.setattr(or_mod, "best_candidate", lambda xs, min_score=40.0: xs[0] if xs else None)
    monkeypatch.setattr(mf_mod.ml_filter, "predict", lambda c: 0.80)

    # Open position in pb_intraday + pre-15:15 clock so exit_engine.should_exit fires instead of EOD
    pb_int = PaperBroker(initial_capital=100_000.0, state_path=None)
    await pb_int.place_order(ticker="NSE_EQ|TCS", direction="BUY", quantity=1, order_type="MARKET", price=3850.0)
    eng._exit_plans = {"NSE_EQ|TCS": {"direction": "LONG", "stop_loss": 3900.0, "take_profit": 4100.0}}
    eng._entry_times = {"NSE_EQ|TCS": fixed_11am_utc - timedelta(minutes=10)}
    monkeypatch.setattr(be_mod, "datetime", type("_DT", (datetime,), {"now": classmethod(lambda cls, tz=None: fixed_11am if tz else fixed_11am.replace(tzinfo=None))}))
    await eng._run_intraday_cycle(pb_int, {"TCS": "NSE_EQ|TCS"}, set())
    assert "NSE_EQ|TCS" not in eng._exit_plans

    # 5. run_single_cycle non-pytest rapid drawdown kill + fetch_live_options_regime + _trade_loop CancelledError
    eng.is_running = True
    eng.broker = pb_int
    monkeypatch.setattr(eng.risk_manager, "check_rapid_drawdown", lambda eq: (True, 4.5))
    monkeypatch.setattr(opt_mod, "fetch_live_options_regime", lambda: asyncio.sleep(0, result={"status": "ok", "india_vix": 13.0}))
    monkeypatch.setattr(eng, "_mark_positions_to_live", lambda *a: asyncio.sleep(0, result={}))
    monkeypatch.setattr(eng, "_run_swing_cycle", lambda *a: asyncio.sleep(0, result={}))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        await eng.run_single_cycle(auto_strategy="swing_cnc")
        assert eng.is_running is False
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch11")

    eng.is_running = True
    monkeypatch.setattr(eng, "run_single_cycle", lambda *a, **kw: (_ for _ in ()).throw(asyncio.CancelledError()))
    try:
        await eng._trade_loop()
    except asyncio.CancelledError:
        pass


async def test_swing_alpha_training_pipeline_and_paper_arena_edges(tmp_path, monkeypatch) -> None:
    from intelligence import meta_agent as meta_mod
    from intelligence import online_learner as ol_mod
    from intelligence import paper_arena as pa_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    # 1. swing_alpha score_latest_swing_universe non-pytest cache, ZOMATO dedup & insufficient history
    dates = pd.date_range("2025-02-01", periods=230, freq="B", tz="Asia/Kolkata")
    rng = np.random.default_rng(1)
    hist = {}
    for s in ("NIFTY50", "ETERNAL", "ZOMATO", "TCS"):
        px = 500.0
        rows = []
        for dt in dates:
            px = max(50.0, px * (1.0 + float(rng.normal(0.001, 0.01))))
            rows.append({"timestamp": dt.isoformat(), "open": px * 0.995, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 100_000})
        hist[s] = rows

    dc_p = tmp_path / "daily.json"
    dc_p.write_text(json.dumps(hist), encoding="utf-8")
    mod_p = tmp_path / "swing.joblib"
    from sklearn.dummy import DummyRegressor
    m_dum = DummyRegressor(strategy="constant", constant=2.2)
    m_dum.fit(np.zeros((2, len(sa_mod.SWING_FEATURE_COLUMNS))), np.array([2.2, 2.2]))
    joblib.dump({"model": m_dum, "feature_cols": list(sa_mod.SWING_FEATURE_COLUMNS), "eligible_symbols": ["MISSING_SYM"]}, mod_p)

    monkeypatch.setattr(sa_mod, "SWING_MODEL_PATH", mod_p)
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", dc_p)
    sa_mod._LATEST_SWING_CACHE.clear()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        monkeypatch.setattr("intelligence.deep_quant_net.DEEP_SWING_MODEL_PATH", tmp_path / "deep.pt")
        (tmp_path / "deep.pt").write_text("x", encoding="utf-8")
        monkeypatch.setattr("intelligence.deep_quant_net.predict_deep_swing_for_universe", lambda: {"ETERNAL": {"deep_pred_15d_pct": 1.8, "conformal_low_90_pct": 0.1, "conformal_high_90_pct": 3.5, "conformal_width_90_pct": 3.4}})
        s1 = sa_mod.score_latest_swing_universe(capital=100_000.0)
        s2 = sa_mod.score_latest_swing_universe(capital=100_000.0)
        assert s1["status"] == "ok" and len(s2["all_ranked"]) == len(s1["all_ranked"])
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch11")
        sa_mod._LATEST_SWING_CACHE.clear()

    assert sa_mod.score_latest_swing_universe(historical_data={"NIFTY50": hist["NIFTY50"], "TCS": [{**r, "volume": 0} for r in hist["TCS"]]})["status"] == "insufficient_history"

    # 2. training_pipeline fallbacks (missing cache, empty cache, all try/except branches, _train_microstructure_bundle)
    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda **kw: asyncio.sleep(0, result={"status": "ok"}))
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", tmp_path / "missing_daily.json")
    assert (await tp_mod.run_live_training_pipeline())["status"] == "error"

    empty_dc = tmp_path / "empty_daily.json"
    empty_dc.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", empty_dc)
    assert (await tp_mod.run_live_training_pipeline())["status"] == "error"

    # Full error-resilience path inside run_live_training_pipeline
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", dc_p)
    monkeypatch.setattr(sa_mod, "train_and_evaluate_swing_alpha", lambda *a, **kw: {"swing_oos_ready": True, "summary": {}, "blind_holdout": {}})
    monkeypatch.setattr("services.parquet_store.save_universe_parquet", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("pq fail")))
    monkeypatch.setattr("backtesting.historical_fetcher.fetch_historical_data", lambda **kw: (_ for _ in ()).throw(RuntimeError("hf fail")))
    monkeypatch.setattr("intelligence.monte_carlo_agent.evaluate_live_swing_stress", lambda **kw: (_ for _ in ()).throw(RuntimeError("mc fail")))
    monkeypatch.setattr("intelligence.readiness.evaluate_system_readiness", lambda **kw: {"paper_ready": True})
    monkeypatch.setattr("backtesting.metrics.generate_backtest_html_report", lambda **kw: (_ for _ in ()).throw(RuntimeError("html fail")))
    monkeypatch.setattr("intelligence.meta_agent.snapshot_model_artifacts", lambda **kw: (_ for _ in ()).throw(RuntimeError("meta fail")))
    orig_brk = be_mod.engine.broker
    be_mod.engine.broker = PaperBroker(initial_capital=75_000.0, state_path=None)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda **kw: (_ for _ in ()).throw(RuntimeError("score fail")))
    try:
        pipe_res = await tp_mod.run_live_training_pipeline(include_swing=True, include_pytorch=False, include_microstructure=True, include_stress=True, sync_parquet=True)
        assert pipe_res["status"] == "ok" and pipe_res["microstructure_model"]["status"] == "skipped"
    finally:
        be_mod.engine.broker = orig_brk

    # 3. paper_arena: _run_intraday_unseen_arena skips & subprocess timeout + _simulate_swing_arena_pass conformal/cooldown vetoes
    assert pa_mod._run_intraday_unseen_arena(intraday_data={"TCS": hist["TCS"][:10]}, initial_capital=50_000.0)["reason"] == "insufficient_intraday_bars"
    assert pa_mod._run_intraday_unseen_arena(intraday_data={f"S{i}": hist["TCS"][:90] for i in range(5)}, initial_capital=50_000.0)["status"] == "ok"
    monkeypatch.setattr("backtesting.train_ml.build_triple_barrier_dataset", lambda *a, **kw: pd.DataFrame())
    assert pa_mod._run_intraday_unseen_arena(intraday_data={f"S{i}": hist["TCS"][:85] for i in range(5)}, initial_capital=50_000.0)["reason"] == "insufficient_triple_barrier_rows"

    class _TimeoutProc:
        returncode = 1

        async def communicate(self):
            raise asyncio.TimeoutError()

        def kill(self):
            pass

        async def wait(self):
            return 1

    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: asyncio.sleep(0, result=_TimeoutProc()))
    sub_to = await pa_mod._run_intraday_arena_subprocess(initial_capital=50_000.0, ml_mode="aggressive", timeout_s=1.0)
    assert "timeout" in sub_to["reason"]

    class _ErrProc:
        returncode = 2

        async def communicate(self):
            return b"", b"boom stderr"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: asyncio.sleep(0, result=_ErrProc()))
    sub_err = await pa_mod._run_intraday_arena_subprocess(initial_capital=50_000.0, ml_mode="aggressive", timeout_s=1.0)
    assert sub_err["reason"] == "subprocess_exit_2"
