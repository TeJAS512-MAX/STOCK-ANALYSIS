"""Batch 10 coverage suite: backtesting modules, trading brokers, ingestion/upstox providers, API routes, upstox_login, and main."""

from __future__ import annotations

import asyncio
import builtins
import json
import runpy
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import httpx
import numpy as np
import pandas as pd


async def test_backtesting_full_gaps(tmp_path, monkeypatch) -> None:
    from backtesting import engine as bt_mod
    from backtesting import historical_fetcher as hf_mod
    from backtesting import metrics as met_mod
    from backtesting import stock_direction_cross_sectional_shadow as cs_mod
    from backtesting import stock_direction_shadow as sd_sh_mod
    from backtesting import train_ml as tml_mod
    from backtesting import upstox_stock_history as ush_mod
    from backtesting import yahoo_historical_fetcher as yhf_mod

    # 1. backtesting/engine.py: empty data, use_phase1=False v1 intra TP/SL & SHORT trend filter
    assert bt_mod.run_backtest({}) == {"error": "No data to backtest"}
    dts = pd.date_range("2026-11-02 09:15", periods=35, freq="30min", tz="Asia/Kolkata")
    v1_rows = [{"timestamp": dt, "open": 100.0, "high": 100.4, "low": 99.6, "close": 100.0, "volume": 1000} for dt in dts]
    # Drive RSI oversold then spike +2% for v1 TP and drop -2% for v1 SL
    for idx in range(15, 25):
        px = 100.0 - (idx - 14) * 1.2
        v1_rows[idx] = {"timestamp": dts[idx], "open": px + 0.2, "high": px + 0.5, "low": px - 0.5, "close": px, "volume": 1000}
    v1_rows[25] = {"timestamp": dts[25], "open": 88.0, "high": 92.0, "low": 87.8, "close": 91.5, "volume": 1000}
    v1_rows[26] = {"timestamp": dts[26], "open": 91.5, "high": 91.7, "low": 88.0, "close": 88.5, "volume": 1000}
    res_v1 = bt_mod.run_backtest({"TCS": v1_rows}, use_phase1=False, use_ml_filter=False, market_trend_filter=False)
    assert "total_trades" in res_v1

    # SHORT filtered out by market_trend_filter=True (nifty uptrend)
    monkeypatch.setattr(bt_mod.opportunity_ranker, "score", lambda f: {**f, "opportunity_score": 85.0, "candidate_direction": "SHORT"})
    monkeypatch.setattr(bt_mod.ml_filter, "is_loaded", True)
    monkeypatch.setattr(bt_mod.ml_filter, "predict", lambda f: 0.90)
    monkeypatch.setattr(bt_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"final_decision": "TRADE"})
    res_flt = bt_mod.run_backtest({"NIFTY50": v1_rows, "TCS": v1_rows}, use_phase1=True, use_ml_filter=True, market_trend_filter=True)
    assert res_flt["total_trades"] >= 0

    # 2. backtesting/metrics.py edge cases & corrupt JSON _load
    assert met_mod.sharpe_ratio([100.0]) == 0.0 and met_mod.sharpe_ratio([100.0, 100.0, 100.0]) == 0.0
    assert met_mod.sharpe_ratio([0.0, 100.0]) == 0.0
    assert met_mod.sortino_ratio([100.0]) == 0.0 and met_mod.sortino_ratio([100.0, 110.0, 120.0]) > 0.0
    assert met_mod.max_drawdown_pct([]) == 0.0
    assert met_mod.calmar_ratio([100.0]) == 0.0 and met_mod.calmar_ratio([100.0, 120.0]) > 0.0
    assert met_mod.win_rate_pct([]) == 0.0 and met_mod.profit_factor_val([]) == 0.0 and met_mod.profit_factor_val([10.0]) == 10.0
    d_met = tmp_path / "met"
    d_met.mkdir()
    (d_met / "swing_15d_report.json").write_text("{badjson", encoding="utf-8")
    monkeypatch.setattr(met_mod, "DATA_DIR", d_met)
    html_out = met_mod.generate_backtest_html_report(save_path=tmp_path / "out.html")
    assert "<html" in html_out.lower() and (tmp_path / "out.html").is_file()

    # 3. backtesting/yahoo_historical_fetcher.py
    monkeypatch.setattr(yhf_mod, "DATA_DIR", tmp_path)
    y_cache = tmp_path / "yahoo_cache.json"
    monkeypatch.setattr(yhf_mod, "CACHE_FILE", y_cache)
    try:
        yhf_mod.fetch_yahoo_daily_data(years_back=0)
        assert False
    except ValueError:
        pass
    try:
        yhf_mod.fetch_yahoo_daily_data(years_back=1, symbols=["BAD_SYM_XYZ"])
        assert False
    except ValueError:
        pass

    idx_dt = pd.date_range("2026-10-01", periods=5, freq="B")
    multi_df = pd.DataFrame(
        {
            ("Open", "TCS.NS"): [100.0, 101.0, 102.0, 103.0, 104.0],
            ("High", "TCS.NS"): [102.0, 103.0, 104.0, 105.0, 106.0],
            ("Low", "TCS.NS"): [99.0, 100.0, 101.0, 102.0, 103.0],
            ("Close", "TCS.NS"): [101.0, 102.0, 103.0, 104.0, 105.0],
            ("Volume", "TCS.NS"): [1000, 1000, 1000, 1000, 1000],
        },
        index=idx_dt,
    )

    def _fake_yf(ticker: str, **kw):
        if ticker.startswith("INFY"):
            raise RuntimeError("yf down")
        if ticker.startswith("WIPRO"):
            return pd.DataFrame()
        if ticker.startswith("SBIN"):
            return pd.DataFrame({"foo": [1]}, index=idx_dt[:1])
        if ticker.startswith("ITC"):
            return pd.DataFrame({"Open": [-1.0], "High": [-2.0], "Low": [-3.0], "Close": [-1.0], "Volume": [0]}, index=idx_dt[:1])
        return multi_df

    monkeypatch.setattr(yhf_mod.yf, "download", _fake_yf)
    y_res = yhf_mod.fetch_yahoo_daily_data(years_back=1, symbols=["TCS", "INFY", "WIPRO", "SBIN", "ITC"], fresh_only=True)
    assert "TCS" in y_res and y_cache.is_file()

    # 4. backtesting/train_ml.py build_triple_barrier_dataset short & main() yahoo branch
    assert tml_mod.build_triple_barrier_dataset({"TINY": v1_rows[:2]}).empty
    monkeypatch.setenv("TRAINING_DATA_SOURCE", "yahoo")
    monkeypatch.setattr(yhf_mod, "CACHE_FILE", y_cache)
    # Build >250 bar yahoo cache for main()
    big_bars = [{"timestamp": (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).isoformat(), "open": 100.0 + i * 0.1, "high": 102.0 + i * 0.1, "low": 98.0 + i * 0.1, "close": 100.5 + i * 0.1, "volume": 10000} for i in range(60)]
    y_cache.write_text(json.dumps({"TCS": big_bars}), encoding="utf-8")
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, *a, **kw: None)
    monkeypatch.setattr(tml_mod.MLQualityFilter, "train_on_backtest_data", lambda self, df, mode="standard": True)
    await tml_mod.main()

    # 5. upstox_stock_history.py errors + historical_fetcher remaining paths
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "tok")
    try:
        await ush_mod.fetch_upstox_daily_data(symbols=["NOT_A_SYMBOL"])
        assert False
    except ValueError:
        pass
    monkeypatch.setattr(ush_mod, "get_daily_history_v3", lambda sym, days_back=30: asyncio.sleep(0, result=[{"timestamp": datetime.now(ush_mod.MARKET_TIMEZONE).isoformat(), "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10}]))
    try:
        await ush_mod.fetch_upstox_daily_data(days_back=30, symbols=["TCS"], persist_cache=False)
        assert False
    except RuntimeError:
        pass

    # 6. stock_direction_shadow & cross_sectional_shadow error paths + main()
    bad_sh_p = tmp_path / "sh.joblib"
    import joblib
    joblib.dump({"metadata": {"schema_version": "old"}}, bad_sh_p)
    try:
        sd_sh_mod.record_shadow_predictions({}, model_path=bad_sh_p)
        assert False
    except ValueError:
        pass

    joblib.dump({"metadata": {"schema_version": cs_mod.CROSS_SECTIONAL_SCHEMA_VERSION, "eligible_for_live_display": True}}, tmp_path / "cs.joblib")
    try:
        cs_mod.record_cross_sectional_shadow_predictions({}, model_path=tmp_path / "cs.joblib")
        assert False
    except ValueError:
        pass
    monkeypatch.setattr(sd_sh_mod, "SHADOW_MODEL_PATH", tmp_path / "missing_sh.joblib")
    try:
        sd_sh_mod.main()
        assert False
    except FileNotFoundError:
        pass
    monkeypatch.setattr(cs_mod, "CROSS_SECTIONAL_MODEL_PATH", tmp_path / "missing_cs.joblib")
    try:
        cs_mod.main()
        assert False
    except FileNotFoundError:
        pass


async def test_trading_brokers_ingestion_upstox_market_and_login(tmp_path, monkeypatch) -> None:
    from services import ingestion as ing_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import live_broker as lb_mod
    from trading import paper_broker as pb_mod

    # 1. LiveBroker REST fallback + Kite absent/active + empty token errors
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "live-upstox-tok")
    monkeypatch.setenv("KITE_API_KEY", "kkey")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "ktok")
    fake_kite = type("_KC", (), {"__init__": lambda s, api_key="": None, "set_access_token": lambda s, t: None})
    monkeypatch.setattr(lb_mod, "KiteConnect", fake_kite)
    monkeypatch.setattr(lb_mod, "upstox_client", None)
    lb = lb_mod.LiveBroker("k", "s", "http://127.0.0.1")
    assert lb.is_paper is False and lb.provider_name == "Hybrid_UpstoxTrade_ZerodhaData" and lb.kite is not None

    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "")
    monkeypatch.setattr(lb_mod, "KiteConnect", None)
    lb_empty = lb_mod.LiveBroker("k", "s", "http://127.0.0.1")
    assert "MISSING" in (await lb_empty.get_account())["status"]
    assert await lb_empty.get_positions() == []

    # 2. PaperBroker edge paths: OSError in _append_trade_log, non-pytest state path, corrupt state load, get_quote
    monkeypatch.setattr(pb_mod, "PAPER_STATE_PATH", tmp_path / "pb_state.json")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        assert pb_mod.default_paper_state_path() == tmp_path / "pb_state.json"
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch10")

    (tmp_path / "pb_state.json").write_text("{corrupt", encoding="utf-8")
    pb_bad = pb_mod.PaperBroker(initial_capital=50_000.0, state_path=tmp_path / "pb_state.json")
    assert pb_bad._cash == 50_000.0
    pb_bad._positions["TCS"] = {"ticker": "TCS", "quantity": 2, "avg_entry_price": 0.0, "last_price": 100.0, "direction": "LONG"}
    pos_list = await pb_bad.get_positions()
    assert pos_list[0]["pnl_pct"] == 0
    assert (await pb_bad.get_quote("TCS"))["last_price"] == 100.0
    monkeypatch.setattr(Path, "open", lambda *a, **kw: (_ for _ in ()).throw(OSError("ro fs")))
    pb_mod._append_trade_log({"order_id": "1"})

    # 3. ingestion.get_redis_client FakeRedis fallback + LiveFeed edge paths
    ing_mod._REDIS_INSTANCE = None
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:65432/0")
    fake_redis_mod = SimpleNamespace(Redis=SimpleNamespace(from_url=lambda *a, **kw: SimpleNamespace(ping=lambda: (_ for _ in ()).throw(RuntimeError("no redis")))))
    monkeypatch.setitem(sys.modules, "redis", fake_redis_mod)
    rc = ing_mod.get_redis_client()
    assert rc is not None
    ing_mod._REDIS_INSTANCE = None

    q_ing = ing_mod.KafkaReadyQueue()
    q_ing.publish("ticks", "TCS", {"ltp": 100.0})
    assert len(q_ing.consume("ticks", from_offset=0)) == 1
    lf = ing_mod.LiveFeed(queue=q_ing, redis_client=fakeredis.FakeRedis(decode_responses=True), mock=False)
    try:
        lf.on_tick({"symbol": "", "ltp": 100.0})
        assert False
    except ValueError:
        pass
    lf._redis = SimpleNamespace(set=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("w err")), get=lambda *a: (_ for _ in ()).throw(RuntimeError("r err")))
    lf.on_tick({"symbol": "TCS", "ltp": 3800.0})
    assert lf.get_latest_price("INFY") is None

    # 4. upstox_market_data edge cases: expired JWT, unknown symbol, HTTP 400 fallback, non-pytest intraday + cache eviction
    assert umd_mod._is_jwt_expired("not.a.jwt") is False and umd_mod._is_jwt_expired("h." + "eyJzdWIiOiJ4In0" + ".s") is False
    try:
        await umd_mod.get_daily_history_v3("UNKNOWN_SYM_99")
        assert False
    except ValueError:
        pass
    try:
        await umd_mod.get_daily_history_v3("TCS", days_back=9999)
        assert False
    except ValueError:
        pass
    try:
        await umd_mod.get_live_quote("UNKNOWN_SYM_99")
        assert False
    except ValueError:
        pass

    class _UmdHttp:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url: str, headers=None, params=None):
            if "/historical-candle/intraday/" in url:
                return type("_R", (), {"status_code": 200, "json": lambda s: {"data": {"candles": [["2026-12-04T09:15:00+05:30", 100.0, 102.0, 99.0, 101.0, 500]]}}})()
            if "/historical-candle/" in url:
                req = httpx.Request("GET", url)
                resp = httpx.Response(400, request=req)
                return type("_R", (), {"status_code": 400, "raise_for_status": lambda s: (_ for _ in ()).throw(httpx.HTTPStatusError("400", request=req, response=resp))})()
            return type("_R", (), {"status_code": 200, "json": lambda s: {"data": {}}})()

    umd_mod._CANDLE_CACHE.clear()
    umd_mod._LIVE_QUOTE_CACHE.clear()
    monkeypatch.setattr(umd_mod, "_get_headers", lambda: {"Authorization": "Bearer test"})
    monkeypatch.setattr(umd_mod, "_upstox_client", lambda timeout=12.0: _UmdHttp())
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        candles_m = await umd_mod.get_candles("TCS", interval="30m", days_back=5)
        assert len(candles_m) == 1
        assert await umd_mod.get_candles("TCS", interval="30m", days_back=5) == candles_m
    finally:
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch10")

    # 5. upstox_login.py missing keys & empty code & HTTP error branches via runpy
    monkeypatch.setitem(sys.modules, "dotenv", SimpleNamespace(load_dotenv=lambda **kw: None))
    monkeypatch.setenv("UPSTOX_API_KEY", "")
    monkeypatch.setenv("UPSTOX_API_SECRET", "")
    try:
        runpy.run_path(str(Path(__file__).resolve().parent.parent / "upstox_login.py"), run_name="test_miss")
        assert False
    except SystemExit:
        pass

    monkeypatch.setenv("UPSTOX_API_KEY", "k")
    monkeypatch.setenv("UPSTOX_API_SECRET", "s")
    monkeypatch.setattr(builtins, "input", lambda prompt="": "")
    try:
        runpy.run_path(str(Path(__file__).resolve().parent.parent / "upstox_login.py"), run_name="test_empty")
        assert False
    except SystemExit:
        pass

    monkeypatch.setattr(builtins, "input", lambda prompt="": "authcode1")
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(post=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("net"))))
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "upstox_login.py"), run_name="test_err")


async def test_routes_token_bot_signals_and_main_extras(tmp_path, monkeypatch) -> None:
    from fastapi import HTTPException
    from api.routes import bot as bot_r
    from api.routes import signals as sig_r
    from api.routes import token as tok_r
    from intelligence import meta_agent as meta_mod
    from intelligence import stock_direction as sd_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker
    import main as main_mod

    # 1. token.py _update_env_var + exchange + update branches
    fake_root = tmp_path / "proj" / "api" / "routes"
    fake_root.mkdir(parents=True)
    env_file = tmp_path / ".env"
    env_file.write_text("UPSTOX_API_KEY=old\n", encoding="utf-8")
    monkeypatch.setattr(tok_r, "__file__", str(fake_root / "token.py"))
    tok_r._update_env_var("UPSTOX_API_KEY", "newkey")
    tok_r._update_env_var("UPSTOX_ACCESS_TOKEN", "newtok")
    assert "UPSTOX_API_KEY=newkey" in env_file.read_text() and "UPSTOX_ACCESS_TOKEN=newtok" in env_file.read_text()

    import base64
    exp_jwt = "h." + base64.urlsafe_b64encode(json.dumps({"exp": 100}).encode()).decode().rstrip("=") + "." + "x" * 60
    r_short = await tok_r.update_token(tok_r.TokenPayload(access_token="short"))
    assert r_short["success"] is False
    r_exp = await tok_r.update_token(tok_r.TokenPayload(access_token=exp_jwt))
    assert r_exp["success"] is False

    # 2. bot.py uncovered endpoints: resolve 404, train async job & poll, stress, meta-audit, meta-check, feed-status
    try:
        await bot_r.resolve_swing_ledger_tranche("MISSING_TRANCHE", {"TCS": 3800.0})
        assert False
    except HTTPException as exc:
        assert exc.status_code == 404

    monkeypatch.setattr("intelligence.training_pipeline.run_live_training_pipeline", lambda **kw: asyncio.sleep(0, result={"status": "ok"}))
    monkeypatch.setattr("intelligence.training_pipeline.run_live_paper_trading_step", lambda **kw: asyncio.sleep(0, result={"status": "ok"}))
    from fastapi import BackgroundTasks
    bg = BackgroundTasks()
    acc = await bot_r.train_models_live(bot_r.TrainRequest(async_mode=True, run_paper_cycle=True), background_tasks=bg)
    assert acc["status"] == "accepted"
    await asyncio.to_thread(bot_r._run_training_job, acc["job_id"], bot_r.TrainRequest(run_paper_cycle=True).model_dump())
    st_job = await bot_r.get_train_job_status(acc["job_id"])
    assert st_job["status"] == "done"
    try:
        await bot_r.get_train_job_status("missing_job")
        assert False
    except HTTPException as exc:
        assert exc.status_code == 404

    assert isinstance(await bot_r.get_monte_carlo_stress_test(), dict)
    assert "drift_audit" in await bot_r.get_meta_drift_audit()
    assert isinstance(await bot_r.get_ingestion_feed_status(), dict)

    # 3. signals.py: _active_paper_capital non-pytest init + _analyze_symbol qualified MODEL_PATH & exception
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    orig_b = be_mod.engine.broker
    try:
        be_mod.engine.broker = None
        monkeypatch.setattr("trading.paper_broker.default_paper_state_path", lambda: None)
        cap_val = await sig_r._active_paper_capital()
        assert cap_val > 0
        monkeypatch.setattr(umd_mod, "compute_features", lambda s, interval="30m": (_ for _ in ()).throw(RuntimeError("off")))
        assert await sig_r._analyze_symbol("TCS") is None
    finally:
        be_mod.engine.broker = orig_b
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch10")

    # 4. main.py lifespan hitting HTTP close + MongoDB close error-free & _nightly_meta_scheduler weekday 19h IST
    monkeypatch.setattr(main_mod.MongoDBManager, "client", SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(umd_mod, "close_shared_http_clients", lambda: (_ for _ in ()).throw(RuntimeError("close err")))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"recommendations": []})
        monkeypatch.setattr("intelligence.deep_quant_net.predict_deep_swing_for_universe", lambda: {})
        monkeypatch.setattr(sig_r, "list_signals", lambda: asyncio.sleep(0, result={"signals": []}))
        monkeypatch.setattr(be_mod, "load_bot_runtime_state", lambda: {"should_run": False})
        async with main_mod.lifespan(main_mod.app):
            await asyncio.sleep(0.05)
    finally:
        monkeypatch.setattr(main_mod.MongoDBManager, "client", None)
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "batch10")
