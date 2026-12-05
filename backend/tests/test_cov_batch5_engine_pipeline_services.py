"""Batch 5 coverage suite: bot_engine swing/loop/helpers, training_pipeline, upstox_market_data, readiness WF, paper_arena post-mortem."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


async def test_bot_engine_swing_lifecycle_helpers_and_loop(tmp_path, monkeypatch) -> None:
    import core.config as cfg_mod
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import event_radar as er_mod
    from intelligence import readiness as rd_mod
    from intelligence import swing_alpha as sa_mod
    from trading import bot_engine as be_mod
    from trading import execution_agent as ea_mod
    from trading.paper_broker import PaperBroker

    # 1. Module-level helper functions
    rt_path = tmp_path / "bot_runtime_state.json"
    monkeypatch.setattr(be_mod, "BOT_RUNTIME_STATE_PATH", rt_path)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    be_mod._save_bot_runtime_state(True, "stocks", "swing_cnc")
    assert be_mod.load_bot_runtime_state()["should_run"] is True
    rt_path.write_text("{bad", encoding="utf-8")
    assert be_mod.load_bot_runtime_state()["should_run"] is False
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_cov_batch5")

    mon_ist = datetime(2026, 12, 7, 10, 30, tzinfo=be_mod.IST_ZONE)
    fri_ist = datetime(2026, 12, 4, 16, 0, tzinfo=be_mod.IST_ZONE)
    assert be_mod._trading_sessions_elapsed("2026-12-03T10:00:00+05:30", mon_ist) == 2
    assert be_mod._trading_sessions_elapsed("bad-iso", mon_ist) == 0
    assert be_mod._is_nse_swing_session_open(mon_ist) is True
    assert be_mod._is_nse_swing_session_open(fri_ist) is False
    assert be_mod._is_quote_from_today_ist(mon_ist.isoformat(), mon_ist) is True
    assert be_mod._is_quote_from_today_ist("bad", mon_ist) is False

    pos_tr = {}
    assert be_mod._update_swing_trailing_stop(pos_tr, 100.0, 107.0) is True
    assert pos_tr["trailing_stop_active"] is True

    # 2. Full _run_swing_cycle entry -> open tranche management -> exits (horizon, trailing, SL)
    eng = be_mod.AITradingEngine()
    eng.broker = PaperBroker(initial_capital=150_000.0, state_path=None)
    ledger_p = tmp_path / "swing_ledger.json"
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", ledger_p)
    monkeypatch.setattr(cfg_mod.get_settings(), "max_position_size_pct", 20.0)

    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": True})
    monkeypatch.setattr(
        sa_mod,
        "score_latest_swing_universe",
        lambda capital=150000.0: {
            "status": "ok",
            "as_of": "2026-12-04",
            "nifty_above_sma200": True,
            "all_ranked": [
                {"symbol": "TCS", "sector": "IT", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 3.5, "predicted_15d_gross_pct": 3.82, "rsi14": 54.0, "sma20_dist_pct": 1.0, "last_close": 3800.0, "suggested_qty": 3, "suggested_budget_inr": 11400.0, "rank": 1},
                {"symbol": "INFY", "sector": "IT", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 2.9, "predicted_15d_gross_pct": 3.22, "rsi14": 52.0, "sma20_dist_pct": 0.5, "last_close": 1500.0, "suggested_qty": 5, "suggested_budget_inr": 7500.0, "rank": 2},
                {"symbol": "RELIANCE", "sector": "ENERGY_POWER", "core_eligible": True, "direction": "LONG", "predicted_15d_net_pct": 2.2, "predicted_15d_gross_pct": 2.52, "rsi14": 50.0, "sma20_dist_pct": 0.2, "last_close": 1400.0, "suggested_qty": 5, "suggested_budget_inr": 7000.0, "rank": 3},
            ],
        },
    )

    live_prices = {"TCS": 3805.0, "INFY": 1502.0, "RELIANCE": 1402.0}

    async def _fake_q(sym: str):
        return {"symbol": sym, "ltp": live_prices[sym], "bid": live_prices[sym] * 0.999, "ask": live_prices[sym] * 1.001, "timestamp": datetime.now(timezone.utc).isoformat()}

    monkeypatch.setattr(be_mod, "get_live_quote", _fake_q)
    monkeypatch.setattr(ad_mod.ai_debate_engine, "_hard_veto_reason", lambda h: "fraud" if "fraud" in str(h).lower() else None)
    monkeypatch.setattr(ad_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"final_decision": "TRADE", "sentiment_label": "POSITIVE", "impact_score": 0.6})
    monkeypatch.setattr(ad_mod.ai_debate_engine, "fetch_live_news", lambda s: "NO_CATALYST")
    monkeypatch.setattr(er_mod.event_radar, "fetch_recent_events", lambda sym, include_simulated=False: [])
    monkeypatch.setattr(be_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": True, "reasons": []})
    ea_mod.execution_agent.attach_broker(eng.broker)

    # Avoid slow MonteCarlo JSON failure and test _enable_boss_in_tests -> boss disagreement halves qty
    mc_file = tmp_path / "mc_stress.json"
    mc_file.write_text(json.dumps({"stress_gate_passed": True}), encoding="utf-8")

    async def _fake_boss(sym: str, capital: float = 150000.0, preloaded=None):
        return {
            "symbol": sym,
            "specialists": {"news_sentiment": {"hard_veto": False}, "microstructure": {"signal": "SELL", "confidence": 0.6}},
            "fusion": {"decision": "HOLD", "disagreement_detected": True},
        }

    monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", _fake_boss)
    monkeypatch.setattr(be_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": True, "reasons": []})

    # Patch compute_features + ml_filter + online_learner for fast deterministic fill in swing cycle
    import intelligence.ml_filter as mf_mod
    import intelligence.online_learner as ol_mod
    import services.ingestion as ing_mod
    import services.providers.upstox_market_data as umd_mod

    monkeypatch.setattr(umd_mod, "compute_features", lambda sym, interval="30m": asyncio.sleep(0, result={"symbol": sym, "ltp": live_prices[sym], "macd_hist": 1.0, "bb_pct_b": 0.5}))
    monkeypatch.setattr(ing_mod.live_feed, "on_tick", lambda t: t)
    monkeypatch.setattr(mf_mod.ml_filter, "is_loaded", False)
    monkeypatch.setattr(ol_mod.online_learner, "adjust_prediction", lambda **kw: {"cooldown_veto": False})

    # Use real ExecutionAgent via attached PaperBroker with all mocks active
    ea_mod.execution_agent.attach_broker(eng.broker)
    eng._enable_boss_in_tests = True

    res_entry = await eng._run_swing_cycle(eng.broker, {"TCS": "NSE_EQ|TCS", "INFY": "NSE_EQ|INFY", "RELIANCE": "NSE_EQ|RELIANCE"}, dict(live_prices))
    assert len(res_entry["entered"]) >= 1

    # Now mutate ledger entry_date backwards 20 sessions + move live prices -> trigger exits (horizon, trailing, SL)
    led = json.loads(ledger_p.read_text(encoding="utf-8"))
    led["tranches"][0]["entry_date"] = "2026-10-01"
    ledger_p.write_text(json.dumps(led), encoding="utf-8")
    eng.is_running = True
    res_exit = await eng._run_swing_cycle(eng.broker, {"TCS": "NSE_EQ|TCS", "INFY": "NSE_EQ|INFY", "RELIANCE": "NSE_EQ|RELIANCE"}, dict(live_prices))
    assert len(res_exit["exited"]) >= 1

    # Waiting cadence skip when active tranche < 5 sessions old
    sa_mod.record_swing_paper_tranche([{"symbol": "TCS", "last_close": 3800.0, "suggested_qty": 1, "suggested_budget_inr": 3800.0}], as_of=datetime.now(be_mod.IST_ZONE).date().isoformat(), capital=150_000.0)
    res_cadence = await eng._run_swing_cycle(eng.broker, {"TCS": "NSE_EQ|TCS"}, {})
    assert "waiting_rebalance_cadence" in (res_cadence.get("skipped_reason") or "")

    # _trade_loop error recovery + stop cancellation
    step_calls = {"n": 0}

    async def _loop_cycle():
        step_calls["n"] += 1
        if step_calls["n"] == 1:
            raise RuntimeError("transient error")
        eng.is_running = False
        return {"cycle": 2}

    async def _fast_sleep(_s):
        return None

    monkeypatch.setattr(eng, "run_single_cycle", _loop_cycle)
    monkeypatch.setattr(be_mod.asyncio, "sleep", _fast_sleep)
    eng.is_running = True
    await eng._trade_loop()
    assert step_calls["n"] == 2

    # run_single_cycle daily loss limit halt
    eng.is_running = True
    eng.trading_date = datetime.now(be_mod.IST_ZONE).date()
    eng.daily_realised_loss = -50_000.0
    async def _noop(*a, **kw):
        return {}

    monkeypatch.setattr(eng, "_run_swing_cycle", _noop)
    monkeypatch.setattr(eng, "_run_intraday_cycle", _noop)
    eng.run_single_cycle = be_mod.AITradingEngine.run_single_cycle.__get__(eng, be_mod.AITradingEngine)
    await eng.run_single_cycle(auto_strategy="swing_cnc")
    assert eng.is_running is False


async def test_upstox_market_data_candles_quotes_and_features(monkeypatch) -> None:
    from services.providers import upstox_market_data as umd

    # Build fresh & expired JWTs
    def _jwt(exp_ts: int) -> str:
        raw = base64.urlsafe_b64encode(json.dumps({"exp": exp_ts}).encode()).decode().rstrip("=")
        return f"h.{raw}." + ("x" * 55)

    assert umd._is_jwt_expired(_jwt(100)) is True
    assert umd._is_jwt_expired(_jwt(4102444800)) is False
    assert umd.get_exchange_instrument_key("RELIANCE", "BSE").startswith("BSE_EQ|")

    # Non-pytest pooled AsyncClient & close_shared_http_clients
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    umd._CANDLE_CACHE.clear()
    umd._LIVE_QUOTE_CACHE.clear()
    async with umd._upstox_client(timeout=5.0) as c1:
        assert c1 is not None
    await umd.close_shared_http_clients()

    # Fake HTTP for get_intraday_candles, get_candles, get_live_quote (401 retry), compute_features
    now_iso = datetime.now(timezone.utc).isoformat()
    sample_bar = [now_iso, 1400.0, 1410.0, 1395.0, 1405.0, 1000]
    calls = {"q": 0}

    class _MockAsyncClient:
        is_closed = False

        def __init__(self, *a, **kw):
            pass

        async def aclose(self):
            self.is_closed = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url: str, headers=None, params=None):
            if "intraday" in url:
                return type("_R", (), {"status_code": 200, "raise_for_status": lambda s: None, "json": lambda s: {"data": {"candles": [sample_bar]}}})()
            if "market-quote" in url:
                calls["q"] += 1
                if calls["q"] == 1:
                    return type("_R", (), {"status_code": 401, "raise_for_status": lambda s: None, "json": lambda s: {}})()
                return type("_R", (), {
                    "status_code": 200,
                    "raise_for_status": lambda s: None,
                    "json": lambda s: {"data": {"NSE_EQ|INE002A01018": {"last_price": 1412.0, "ohlc": {"open": 1400, "high": 1415, "low": 1398, "close": 1405}, "depth": {"buy": [{"price": 1411, "quantity": 50}], "sell": [{"price": 1412, "quantity": 40}]}, "volume": 12000, "timestamp": now_iso}}},
                })()
            # historical candles
            return type("_R", (), {
                "status_code": 200,
                "raise_for_status": lambda s: None,
                "json": lambda s: {"data": {"candles": [[(datetime.now(timezone.utc) - timedelta(hours=i)).isoformat(), 1400, 1410, 1390, 1402 + i * 0.2, 500] for i in range(30)]}},
            })()

    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", _jwt(4102444800) + "A")
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", _jwt(4102444800) + "B")
    monkeypatch.setattr(umd.httpx, "AsyncClient", _MockAsyncClient)
    umd._HTTP_CLIENTS.clear()

    intra_1d = await umd.get_intraday_candles("RELIANCE", interval="1D")
    assert intra_1d == []
    intra_30m = await umd.get_intraday_candles("RELIANCE", interval="30m")
    assert len(intra_30m) == 1

    c_5m = await umd.get_candles("RELIANCE", interval="5m", days_back=5)
    assert len(c_5m) >= 25
    # Cache hit
    assert len(await umd.get_candles("RELIANCE", interval="5m", days_back=5)) >= 25

    q_live = await umd.get_live_quote("RELIANCE")
    assert q_live["ltp"] == 1412.0
    feats = await umd.compute_features("RELIANCE", interval="5m")
    assert feats["ltp"] == 1412.0


async def test_training_pipeline_readiness_wf_and_paper_arena_postmortem(tmp_path, monkeypatch) -> None:
    from backtesting import historical_fetcher as hf_mod
    from backtesting import metrics as bm_mod
    from backtesting import train_ml as tm_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import meta_agent as meta_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import monte_carlo_agent as mc_mod
    from intelligence import online_learner as ol_mod
    from intelligence import paper_arena as pa_mod
    from intelligence import readiness as rd_mod
    from intelligence import stock_direction as sd_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from services import parquet_store as pq_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    # 1. training_pipeline full swing + pytorch + intraday_readiness + paper step
    tp_mod._clear_inference_caches()
    daily_p = tmp_path / "daily.json"
    fake_candles = {"RELIANCE": [{"timestamp": "2026-12-04T00:00:00+05:30", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000}]}
    daily_p.write_text(json.dumps(fake_candles), encoding="utf-8")

    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", daily_p)
    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda **kw: asyncio.sleep(0, result={"status": "ok", "updated_symbols": 1, "repaired_split_symbols": []}))
    monkeypatch.setattr(sa_mod, "train_and_evaluate_swing_alpha", lambda *a, **kw: {"swing_oos_ready": True, "symbols_count": 1, "labeled_samples": 100, "gates": {}, "summary": {"combined_net_profit": 100.0, "combined_profit_factor": 1.5, "combined_outperformance_vs_benchmark": 20.0}, "blind_holdout": {"mean_net_profit": 50.0, "min_offset_net_profit": 20.0, "max_offset_net_profit": 80.0, "mean_daily_spearman_ic": 0.03, "worst_offset_max_drawdown_pct": 1.0}})
    monkeypatch.setattr(dq_mod, "train_and_evaluate_deep_swing_net", lambda *a, **kw: {"passed_blind_holdout": True, "symbols_count": 1, "total_sequence_samples": 100, "conformal_calibration": {"prod_conformal_q90_pct": 3.0, "blind_holdout_empirical_coverage_pct": 89.0}, "blind_holdout": {"mean_net_profit": 40.0, "min_offset_net_profit": 10.0, "max_offset_net_profit": 70.0, "mean_daily_spearman_ic": 0.02}})
    monkeypatch.setattr(hf_mod, "fetch_historical_data", lambda **kw: asyncio.sleep(0, result=fake_candles))
    monkeypatch.setattr(pq_mod, "save_universe_parquet", lambda *a, **kw: 1)
    monkeypatch.setattr(tp_mod, "_train_microstructure_bundle", lambda d: {"status": "ok", "trained": True, "validation_metrics": {"roc_auc": 0.62}})
    monkeypatch.setattr(tm_mod, "build_triple_barrier_dataset", lambda d: pd.DataFrame([{"x": i} for i in range(2005)]))
    monkeypatch.setattr(mf_mod.MLQualityFilter, "train_on_backtest_data", lambda s, *a, **kw: True)
    monkeypatch.setattr(mf_mod.ml_filter, "_load_if_exists", lambda: None)

    sd_dir = tmp_path / "sd"
    sd_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sd_mod, "MODEL_PATH", sd_dir / "sd.joblib")
    monkeypatch.setattr(sd_mod, "METADATA_PATH", sd_dir / "sd_meta.json")
    monkeypatch.setattr(sd_mod, "SHADOW_MODEL_PATH", sd_dir / "sd_shadow.joblib")

    def _fake_sd_train(h, *, model_path, metadata_path, **kw):
        model_path.write_text("m", encoding="utf-8")
        metadata_path.write_text("{}", encoding="utf-8")
        return {"eligible_for_live_display": True, "oos_summary": {"accuracy": 0.55, "spearman_ic": 0.04}}

    monkeypatch.setattr(sd_mod, "train_stock_direction_candidate", _fake_sd_train)
    monkeypatch.setattr(sd_mod, "get_candidate_status", lambda *a, **kw: {"state": "qualified_research"})
    monkeypatch.setattr(mc_mod, "evaluate_live_swing_stress", lambda **kw: {"stress_gate_passed": True})
    monkeypatch.setattr(rd_mod, "evaluate_system_readiness", lambda **kw: {"paper_ready": True, "swing_oos_ready": True, "deep_quant_ready": True, "intraday_oos_ready": True, "live_capital_ready": False, "live_trading_enabled": False, "recommended_strategy": "swing_15d_cnc_delivery", "blocking_reasons": []})
    monkeypatch.setattr(bm_mod, "generate_backtest_html_report", lambda **kw: "<html>ok</html>")
    monkeypatch.setattr(meta_mod, "snapshot_model_artifacts", lambda **kw: {"version_tag": "b5-snap", "files_backed_up": 1})
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"recommendations": [{"symbol": "TCS", "rank": 1, "sector": "IT", "last_close": 3800.0, "predicted_15d_net_pct": 2.5, "predicted_15d_gross_pct": 2.82, "suggested_budget_inr": 5000.0, "suggested_qty": 1}]})

    orig_broker = be_mod.engine.broker
    try:
        paper = PaperBroker(initial_capital=50_000.0, state_path=None)
        be_mod.engine.broker = paper
        monkeypatch.setattr(be_mod.engine, "_ensure_broker", lambda: asyncio.sleep(0, result=paper))
        monkeypatch.setattr(be_mod.engine, "run_single_cycle", lambda auto_strategy="swing_cnc": asyncio.sleep(0, result={"cycle": 1, "account": {"total_equity": 50250.0, "total_pnl": 250.0, "realized_pnl": 100.0, "unrealized_pnl": 150.0}}))

        res_pipe = await tp_mod.run_live_training_pipeline(
            days_back=30,
            include_swing=True,
            include_pytorch=True,
            include_microstructure=True,
            include_stress=True,
            sync_parquet=True,
            epochs=2,
            refresh_intraday_readiness=True,
            training_mode="standard",
        )
        assert res_pipe["status"] == "ok"
        assert res_pipe["swing_model"]["swing_oos_ready"] is True
        assert res_pipe["daily_direction_model"]["eligible_for_live_display"] is True

        res_step = await tp_mod.run_live_paper_trading_step(auto_strategy="swing_cnc", target_profit_inr=500.0)
        assert res_step["status"] == "ok"
        assert res_step["remaining_to_target_inr"] == 250.0
    finally:
        be_mod.engine.broker = orig_broker

    # 2. readiness.evaluate_walk_forward_intraday across all 3 folds
    import backtesting.engine as bt_eng

    bars_100 = [{"timestamp": f"2026-01-{(i % 28) + 1:02d}T10:00:00+05:30", "open": 100, "high": 101, "low": 99, "close": 100.5, "volume": 1000} for i in range(100)]
    monkeypatch.setattr(bt_eng, "run_backtest", lambda *a, **kw: {"total_trades": 4, "net_profit": 120.0, "win_rate_pct": 75.0, "max_drawdown": 15.0, "profit_factor": 2.4, "trade_pnls": [40.0, 50.0, -20.0, 50.0]})
    wf = rd_mod.evaluate_walk_forward_intraday({"TCS": bars_100, "SHORT": bars_100[:20]}, initial_capital=50_000.0, ml_mode="aggressive")
    assert wf["folds_evaluated"] == 3 and wf["combined_profit_factor"] > 1.5

    # 3. paper_arena subprocess success + _run_intraday_unseen_arena full mock path
    class _OkProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def _exec_ok(*a, **kw):
        Path(a[3]).write_text(json.dumps({"status": "ok", "ai_net_profit_inr": 500.0}), encoding="utf-8")
        return _OkProc()

    monkeypatch.setattr(pa_mod.asyncio, "create_subprocess_exec", _exec_ok)
    assert (await pa_mod._run_intraday_arena_subprocess(20_000.0, "aggressive"))["status"] == "ok"

    intra_mock = {f"S{i}": bars_100 for i in range(6)}
    monkeypatch.setattr(tm_mod, "build_triple_barrier_dataset", lambda d: pd.DataFrame([{"x": i} for i in range(250)]))
    arena_intra = pa_mod._run_intraday_unseen_arena(intraday_data=intra_mock, initial_capital=20_000.0)
    assert arena_intra["status"] == "ok"
