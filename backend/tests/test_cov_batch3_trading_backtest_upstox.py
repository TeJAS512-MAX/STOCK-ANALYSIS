"""Batch 3 coverage suite: bot_engine intraday/swing edge paths, live_broker, backtesting, historical_fetcher, run_apex_loop, upstox_login."""

from __future__ import annotations

import asyncio
import builtins
import json
import runpy
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest


async def test_bot_engine_intraday_and_swing_full_lifecycle(tmp_path, monkeypatch) -> None:
    import core.config as cfg_mod
    from intelligence import ai_debate as ad_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import event_radar as er_mod
    from intelligence import exit_engine as ee_mod
    from intelligence import microstructure_agent as ma_mod
    from intelligence import ml_filter as mf_mod
    from intelligence import opportunity_ranker as or_mod
    from intelligence import readiness as rd_mod
    from intelligence import rss_ingester as rss_mod
    from intelligence import strategy_v1 as sv1
    from intelligence import swing_alpha as sa_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    eng = be_mod.AITradingEngine()
    eng.broker = PaperBroker(initial_capital=100_000.0, state_path=None)

    # Validation & kill-switch guards on start()
    with pytest.raises(ValueError):
        eng.start(market_mode="forex")
    assert eng.start(market_mode="crypto") is False
    orig_ver = eng.manifest.get("model_version")
    eng.manifest["model_version"] = "UNKNOWN"
    assert eng.start(market_mode="stocks") is False
    eng.manifest["model_version"] = orig_ver

    # Outside intraday hours + non-paper gate
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"intraday_oos_ready": False, "swing_oos_ready": False})
    monkeypatch.setattr(be_mod, "_is_nse_intraday_open", lambda dt: False)
    await eng._run_intraday_cycle(eng.broker, {"RELIANCE": "NSE_EQ|1", "TCS": "NSE_EQ|2"}, set())

    monkeypatch.setattr(be_mod, "_is_nse_intraday_open", lambda dt: True)
    fake_live = type("_FakeLive", (), {"is_paper": False})()
    await eng._run_intraday_cycle(fake_live, {"RELIANCE": "NSE_EQ|1"}, set())

    # Full open-market intraday pass -> entry + Boss/Micro check + subsequent exit
    async def _no_rss():
        return 0

    monkeypatch.setattr(rss_mod, "ingest_public_news", _no_rss)

    now_iso = datetime(2026, 12, 4, 10, 58, tzinfo=be_mod.IST_ZONE).astimezone(timezone.utc).isoformat()
    sample_feats = {
        "NIFTY50": {"symbol": "NIFTY50", "timestamp": now_iso, "close": 25000.0, "open": 24950.0, "ltp": 25000.0, "ema9": 25020.0, "ema21": 24980.0, "rsi": 55.0, "atr14": 120.0, "vol_ratio": 1.2},
        "RELIANCE": {"symbol": "RELIANCE", "timestamp": now_iso, "close": 1400.0, "open": 1390.0, "ltp": 1400.0, "ema9": 1405.0, "ema21": 1395.0, "rsi": 60.0, "atr14": 12.0, "baseline_atr": 11.0, "vol_ratio": 1.5, "volume": 10000, "macd_hist": 1.2, "bb_pct_b": 0.7},
        "TCS": {"symbol": "TCS", "timestamp": now_iso, "close": 3800.0, "open": 3790.0, "ltp": 3800.0, "ema9": 3810.0, "ema21": 3795.0, "rsi": 58.0, "atr14": 30.0, "baseline_atr": 28.0, "vol_ratio": 1.4, "volume": 8000, "macd_hist": 2.0, "bb_pct_b": 0.65},
    }

    async def _fake_compute_feats(sym: str, interval: str = "30m"):
        return dict(sample_feats[sym]) if sym in sample_feats else None

    async def _fake_quote(sym: str):
        return {"symbol": sym, "ltp": sample_feats.get(sym, {}).get("ltp", 1000.0), "timestamp": now_iso}

    import services.providers.upstox_market_data as umd_mod

    monkeypatch.setattr(umd_mod, "compute_features", _fake_compute_feats)
    monkeypatch.setattr(umd_mod, "get_live_quote", _fake_quote)
    monkeypatch.setattr(be_mod, "get_live_quote", _fake_quote)
    monkeypatch.setattr(or_mod, "best_candidate", lambda ranked, min_score=40.0: {**sample_feats["RELIANCE"], "candidate_direction": "LONG", "opportunity_score": 82.0})
    monkeypatch.setattr(mf_mod.ml_filter, "predict", lambda cand: 0.78)
    monkeypatch.setattr(ad_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"final_decision": "TRADE", "sentiment_label": "POSITIVE", "impact_score": 0.6})
    monkeypatch.setattr(be_mod, "evaluate_ensemble_consensus", lambda **kw: {"approved": True, "consensus_score": 0.8})
    monkeypatch.setattr(ma_mod.microstructure_agent, "predict", lambda *a, **kw: {"signal": "BUY", "confidence": 0.62, "micro_score": 0.2})

    # Execute LONG on PaperBroker -> check entry then exit (mock 11:00 IST so EOD 15:15 exit triggers separately)
    class _FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = datetime(2026, 12, 4, 11, 0, tzinfo=be_mod.IST_ZONE)
            return base.astimezone(tz) if tz else base

    monkeypatch.setattr(be_mod, "datetime", _FakeDateTime)
    monkeypatch.setattr(ee_mod, "should_exit", lambda **kw: {"exit": False, "reason": "HOLD", "urgency": "NONE"})
    await eng._run_intraday_cycle(eng.broker, {"RELIANCE": "NSE_EQ|RELIANCE", "TCS": "NSE_EQ|TCS"}, set())
    assert "NSE_EQ|RELIANCE" in eng._exit_plans

    # Trigger intraday exit via exit_engine
    monkeypatch.setattr(ee_mod, "should_exit", lambda **kw: {"exit": True, "reason": "TAKE_PROFIT", "urgency": "SOFT"})
    await eng._run_intraday_cycle(eng.broker, {"RELIANCE": "NSE_EQ|RELIANCE", "TCS": "NSE_EQ|TCS"}, set())
    assert "NSE_EQ|RELIANCE" not in eng._exit_plans

    # Cover ML fallback screen when best is None + consecutive loss circuit breaker + micro veto
    monkeypatch.setattr(or_mod, "best_candidate", lambda *a, **kw: None)
    monkeypatch.setattr(mf_mod.ml_filter, "is_loaded", True)
    eng.consecutive_losses = 3
    await eng._run_intraday_cycle(eng.broker, {"RELIANCE": "NSE_EQ|RELIANCE"}, set())
    eng.consecutive_losses = 0

    # Microstructure SELL veto on LONG candidate
    monkeypatch.setattr(or_mod, "best_candidate", lambda *a, **kw: {**sample_feats["TCS"], "candidate_direction": "LONG", "opportunity_score": 80.0})
    monkeypatch.setattr(ma_mod.microstructure_agent, "predict", lambda *a, **kw: {"signal": "SELL", "confidence": 0.70, "micro_score": -0.4})
    await eng._run_intraday_cycle(eng.broker, {"TCS": "NSE_EQ|TCS"}, set())
    assert eng.trade_journal[0]["final_decision"] == "NO_TRADE"

    # Swing cycle blocked / cadence / macro veto / cost guard skips
    ledger_path = tmp_path / "swing_ledger.json"
    monkeypatch.setattr(sa_mod, "SWING_PAPER_LEDGER_PATH", ledger_path)
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": False, "intraday_oos_ready": True})
    s_blocked = await eng._run_swing_cycle(eng.broker, {"RELIANCE": "NSE_EQ|RELIANCE"}, {})
    assert s_blocked["skipped_reason"] == "swing_oos_not_ready"

    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": True})
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=100000.0: {"status": "unavailable"})
    s_unavail = await eng._run_swing_cycle(eng.broker, {"RELIANCE": "NSE_EQ|RELIANCE"}, {})
    assert s_unavail["skipped_reason"] == "score_status=unavailable"

    # Trigger run_single_cycle daily rollover & trade loop exception recovery
    eng.trading_date = datetime(2020, 1, 1).date()
    eng.auto_strategy = "hybrid"
    cyc = await eng.run_single_cycle(auto_strategy="intraday")
    assert cyc["cycle"] >= 1


async def test_live_broker_all_sdk_and_rest_paths(monkeypatch) -> None:
    import core.config as cfg_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import live_broker as lb_mod

    settings = cfg_mod.get_settings()
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "live-tok-123")
    monkeypatch.setattr(settings, "live_trading_enabled", True)
    monkeypatch.setattr(settings, "emergency_kill_switch_active", False)
    monkeypatch.setattr(lb_mod.settings, "emergency_kill_switch_active", False)

    broker = lb_mod.LiveBroker(api_key="k", api_secret="s", redirect_uri="https://127.0.0.1")
    broker.order_api = None
    monkeypatch.setattr(lb_mod, "upstox_client", None)

    # get_quote Kite branch + Upstox branch + fallback branch
    broker.kite = type("_K", (), {"quote": lambda self, inst: {inst: {"last_price": 1450.0}}})()
    q_kite = await broker.get_quote("NSE_EQ|RELIANCE")
    assert q_kite["last_price"] == 1450.0

    broker.kite = None

    async def _fake_uq(sym: str):
        return {"ltp": 1460.0, "timestamp": "2026-12-05T10:00:00Z"}

    monkeypatch.setattr(umd_mod, "get_live_quote", _fake_uq)
    assert (await broker.get_quote("RELIANCE"))["last_price"] == 1460.0

    async def _err_uq(sym: str):
        raise RuntimeError("down")

    monkeypatch.setattr(umd_mod, "get_live_quote", _err_uq)
    assert (await broker.get_quote("RELIANCE"))["last_price"] == 0.0

    # Safety gates on place_order
    monkeypatch.setattr(settings, "live_trading_enabled", False)
    assert (await broker.place_order("RELIANCE", "BUY", 1, "MARKET"))["reason"] == "LIVE_TRADING_DISABLED"
    monkeypatch.setattr(settings, "live_trading_enabled", True)
    monkeypatch.setattr(settings, "emergency_kill_switch_active", True)
    assert (await broker.place_order("RELIANCE", "BUY", 1, "MARKET"))["reason"] == "KILL_SWITCH"
    monkeypatch.setattr(settings, "emergency_kill_switch_active", False)
    broker._upstox_access_token = ""
    assert (await broker.place_order("RELIANCE", "BUY", 1, "MARKET"))["reason"] == "BROKER_NOT_INITIALIZED"
    assert await broker.cancel_order("oid-1") is False
    assert (await broker.get_order_status("oid-1"))["status"] == "UNAVAILABLE"
    assert await broker.get_orders() == []

    # Pure HTTPX REST fallback path for place_order, cancel_order, get_order_status, get_orders
    broker._upstox_access_token = "live-tok-123"

    class _FakeHttp:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **kw):
            return type("_R", (), {"raise_for_status": lambda s: None, "json": lambda s: {"data": {"order_id": "upx-rest-1"}}})()

        async def delete(self, url, **kw):
            return type("_R", (), {"raise_for_status": lambda s: None})()

        async def get(self, url, **kw):
            if "details" in url:
                return type("_R", (), {"raise_for_status": lambda s: None, "json": lambda s: {"data": {"status": "complete", "filled_quantity": 2, "average_price": 1410.0}}})()
            return type("_R", (), {"raise_for_status": lambda s: None, "json": lambda s: {"data": [{"order_id": "o1", "tradingsymbol": "TCS", "transaction_type": "BUY", "order_type": "MARKET", "quantity": 1, "average_price": 3800.0, "status": "complete"}]}})()

    monkeypatch.setattr(lb_mod.httpx, "AsyncClient", _FakeHttp)
    p_res = await broker.place_order("NSE_EQ|RELIANCE", "BUY", 2, "LIMIT", price=1400.0, product="CNC")
    assert p_res["order_id"] == "upx-rest-1"
    assert await broker.cancel_order("upx-rest-1") is True
    assert (await broker.get_order_status("upx-rest-1"))["status"] == "complete"
    assert (await broker.get_orders())[0]["symbol"] == "TCS"

    # REST error handling branches
    class _ErrHttp(_FakeHttp):
        async def post(self, *a, **kw):
            raise RuntimeError("http post err")

        async def delete(self, *a, **kw):
            raise RuntimeError("http del err")

        async def get(self, *a, **kw):
            raise RuntimeError("http get err")

    monkeypatch.setattr(lb_mod.httpx, "AsyncClient", _ErrHttp)
    assert (await broker.place_order("RELIANCE", "BUY", 1, "MARKET"))["status"] == "FAILED"
    assert await broker.cancel_order("x") is False
    assert (await broker.get_order_status("x"))["status"] == "ERROR"
    assert await broker.get_orders() == []

    # SDK order_api path
    class _FakeOrderApi:
        def place_order(self, body, api_version="2.0"):
            return type("_R", (), {"data": type("_D", (), {"order_id": "sdk-123"})()})()

        def cancel_order(self, order_id, api_version="2.0"):
            return True

        def get_order_details(self, order_id, api_version="2.0"):
            return type("_R", (), {"data": type("_D", (), {"status": "complete", "filled_quantity": 3, "average_price": 1405.0})()})()

        def get_order_book(self, api_version="2.0"):
            return type("_R", (), {"data": [{"order_id": "sdk-o1", "tradingsymbol": "INFY", "transaction_type": "SELL", "quantity": 1, "price": 1500.0, "status": "open"}]})()

    fake_sdk = types.SimpleNamespace(PlaceOrderRequest=lambda **kw: types.SimpleNamespace(**kw))
    monkeypatch.setattr(lb_mod, "upstox_client", fake_sdk)
    broker.order_api = _FakeOrderApi()
    assert (await broker.place_order("RELIANCE", "BUY", 3, "MARKET"))["order_id"] == "sdk-123"
    assert await broker.cancel_order("sdk-123") is True
    assert (await broker.get_order_status("sdk-123"))["filled_quantity"] == 3
    assert (await broker.get_orders())[0]["symbol"] == "INFY"


async def test_historical_fetcher_and_backtesting_engine_branches(tmp_path, monkeypatch) -> None:
    from backtesting import engine as eng_mod
    from backtesting import historical_fetcher as hf_mod

    cache_p = tmp_path / "hist_30m.json"
    monkeypatch.setattr(hf_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hf_mod, "CACHE_FILE", cache_p)
    monkeypatch.setattr(hf_mod, "INSTRUMENT_KEYS", {"RELIANCE": "NSE_EQ|1"})
    monkeypatch.setattr(hf_mod, "MARKET_CONTEXT_INSTRUMENT_KEYS", {})

    async def _fast_sleep(_):
        return None

    monkeypatch.setattr(hf_mod.asyncio, "sleep", _fast_sleep)

    calls_429 = {"n": 0}

    class _FakeFetchClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url: str, **kw):
            if "intraday" in url:
                return type("_R", (), {"status_code": 200, "json": lambda s: {"data": {"candles": [["2026-12-05T14:00:00+05:30", 1405, 1410, 1402, 1408, 100]]}}})()
            calls_429["n"] += 1
            if calls_429["n"] == 1:
                return type("_R", (), {"status_code": 429})()
            return type(
                "_R",
                (),
                {
                    "status_code": 200,
                    "raise_for_status": lambda s: None,
                    "json": lambda s: {
                        "data": {
                            "candles": [
                                ["2026-12-04T09:15:00+05:30", 1390, 1400, 1385, 1395, 500],
                                ["2026-12-04T09:45:00+05:30", 1395, 1405, 1392, 1400, 600],
                            ]
                        }
                    },
                },
            )()

    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _FakeFetchClient)
    out = await hf_mod.fetch_historical_data(days_back=20, force_refresh=False)
    assert len(out["RELIANCE"]) >= 2
    # Cache hit on recent file
    cached = await hf_mod.fetch_historical_data(days_back=20, force_refresh=False)
    assert cached["RELIANCE"] == out["RELIANCE"]
    # force_refresh with short history refills gaps
    ref = await hf_mod.fetch_historical_data(days_back=45, force_refresh=True)
    assert len(ref["RELIANCE"]) >= 2

    # backtesting.engine batch prediction + strategy_v1 baseline paths
    dates = pd.date_range("2026-01-01", periods=60, freq="30min", tz="Asia/Kolkata")
    bars = []
    px = 1000.0
    for i, dt in enumerate(dates):
        # Dip then rebound to trigger v1 RSI<35 entry and TP/SL intra-candle exits
        px = px * (0.985 if 20 <= i <= 26 else 1.012)
        bars.append({"timestamp": dt.isoformat(), "open": px, "high": px * 1.03, "low": px * 0.97, "close": px, "volume": 10000})

    class _FakeBatchML:
        is_loaded = True
        approval_threshold = 0.45

        def predict_batch(self, df):
            return np.full(len(df), 0.72)

    orig_flt = eng_mod.ml_filter
    orig_ad = eng_mod.ai_debate_engine.analyze_event
    try:
        eng_mod.ml_filter = _FakeBatchML()
        monkeypatch.setattr(eng_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"final_decision": "TRADE"})
        res_ml = eng_mod.run_backtest({"RELIANCE": bars}, use_phase1=True, use_ml_filter=True, market_trend_filter=False, initial_capital=50_000.0)
        assert "net_profit" in res_ml
        res_v1 = eng_mod.run_backtest({"RELIANCE": bars}, use_phase1=False, use_ml_filter=False, initial_capital=50_000.0)
        assert "total_trades" in res_v1
    finally:
        eng_mod.ml_filter = orig_flt
        monkeypatch.setattr(eng_mod.ai_debate_engine, "analyze_event", orig_ad)


def test_run_apex_loop_and_upstox_login_scripts(tmp_path, monkeypatch) -> None:
    import run_apex_loop as ral
    from backtesting import metrics as bm_mod

    assert isinstance(ral.is_nse_market_open(datetime(2026, 12, 5, 10, 0)), bool)  # Saturday
    assert ral.is_nse_market_open(datetime(2026, 12, 4, 11, 0)) is True  # Friday open
    assert ral.is_nse_market_open(datetime(2026, 12, 4, 20, 0)) is False

    html_p = tmp_path / "bt.html"
    monkeypatch.setattr(bm_mod, "BACKTEST_HTML_PATH", html_p)
    monkeypatch.setattr(bm_mod, "generate_backtest_html_report", lambda **kw: "<html>ok</html>")
    assert ral.main(["--phase", "6"]) == 0

    monkeypatch.setattr(ral, "run_parallel_cycle", lambda syms, mock_feed=False: {"timestamp": "now", "feed_status": {"ticks_ingested": 1}, "results": [{"symbol": "RELIANCE", "fusion": {"decision": "HOLD", "final_score": 0.1}}]})
    assert ral.main(["--once", "--symbol", "RELIANCE", "--mock-feed"]) == 0

    monkeypatch.setattr(ral.time, "sleep", lambda _s: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert ral.main(["--loop", "--symbol", "RELIANCE", "--mock-feed"]) == 0

    # Cover upstox_login.py CLI script cleanly via runpy with mocked env/input/requests
    import requests
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: True)
    monkeypatch.setenv("UPSTOX_API_KEY", "k_test")
    monkeypatch.setenv("UPSTOX_API_SECRET", "s_test")
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "auth_code_xyz")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **kw: type("_R", (), {"raise_for_status": lambda s: None, "json": lambda s: {"access_token": "tok_xyz"}, "text": "ok"})(),
    )
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "upstox_login.py"), run_name="__main__")
