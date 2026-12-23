"""Tests for real-time batch Upstox quotes, live news freshness, Swing overlay, and /ws/live stream."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient


@pytest.mark.asyncio
async def test_get_live_quotes_batch_in_test_and_prod_modes(monkeypatch):
    from services.providers import upstox_market_data as umd

    umd._LIVE_QUOTE_CACHE.clear()

    async def _fake_single(sym: str):
        return {
            "symbol": sym,
            "ltp": 1500.0 if sym == "TCS" else 2800.0,
            "close": 1480.0,
            "timestamp": "2026-12-15T10:00:00+00:00",
        }

    monkeypatch.setattr(umd, "get_live_quote", _fake_single)
    test_res = await umd.get_live_quotes_batch(["TCS", "INFY", "UNKNOWN_SYM"])
    assert set(test_res.keys()) == {"TCS", "INFY"}

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr("core.universe.is_nse_equity_session_open", lambda _dt: True)
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "revoked_live_token")
    umd._LIVE_QUOTE_CACHE.clear()

    calls = {"n": 0}

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    class _FakeClient:
        async def get(self, url, headers=None, params=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeResp(401, {})
            return _FakeResp(
                200,
                {
                    "data": {
                        f"NSE_EQ:{s}": {
                            "instrument_token": umd.INSTRUMENT_KEYS[s],
                            "last_price": 1234.5,
                            "ohlc": {"open": 1220.0, "high": 1245.0, "low": 1215.0, "close": 1210.0},
                            "depth": {
                                "buy": [{"price": 1234.0, "quantity": 500}],
                                "sell": [{"price": 1234.5, "quantity": 250}],
                            },
                            "volume": 100000,
                        }
                        for s in ("RELIANCE", "TCS")
                    }
                },
            )

    @asynccontextmanager
    async def _fake_client(timeout=10.0):
        yield _FakeClient()

    monkeypatch.setattr(umd, "_upstox_client", _fake_client)
    prod_res = await umd.get_live_quotes_batch(["RELIANCE", "TCS"])
    assert prod_res["RELIANCE"]["ltp"] == 1234.5
    assert prod_res["RELIANCE"]["order_book_imbalance"] > 0.0
    assert prod_res["TCS"]["best_bid"] == 1234.0

    # Cache hit avoids additional HTTP request
    before_calls = calls["n"]
    cached_res = await umd.get_live_quotes_batch(["RELIANCE", "TCS"])
    assert cached_res["RELIANCE"]["ltp"] == 1234.5
    assert calls["n"] == before_calls
    umd._LIVE_QUOTE_CACHE.clear()


@pytest.mark.asyncio
async def test_news_staleness_filters_simulated_and_refreshes(monkeypatch, tmp_path: Path):
    from api.routes import news as news_route

    ev_path = tmp_path / "events_db.json"
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    fresh_ts = datetime.now(timezone.utc).isoformat()
    ev_path.write_text(
        json.dumps([
            {"event_id": "sim1", "symbol": "TCS", "headline": "Mock headline", "published_at": fresh_ts, "is_simulated": True},
            {"event_id": "old1", "symbol": "INFY", "headline": "Old headline", "published_at": old_ts, "retrieved_at": old_ts, "is_simulated": False},
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(news_route, "EVENTS_PATH", ev_path)

    real = news_route._read_real_events()
    assert len(real) == 1
    assert real[0]["id"] if "id" in real[0] else real[0]["event_id"] == "old1"
    assert news_route._events_are_stale(real) is True

    refreshed = {"called": False}

    async def _fake_ingest():
        refreshed["called"] = True
        ev_path.write_text(
            json.dumps([
                {"event_id": "live1", "symbol": "RELIANCE", "headline": "Live NSE Update", "published_at": fresh_ts, "retrieved_at": fresh_ts, "is_simulated": False}
            ]),
            encoding="utf-8",
        )
        return 1

    import intelligence.rss_ingester as rss_mod

    monkeypatch.setattr(rss_mod, "ingest_public_news", _fake_ingest)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(news_route, "_LAST_NEWS_REFRESH_MONOTONIC", float("-inf"))

    payload = await news_route.list_news(limit=5)
    assert refreshed["called"] is True
    assert payload["count"] == 1
    assert payload["items"][0]["headline"] == "Live NSE Update"


@pytest.mark.asyncio
async def test_bot_engine_live_batch_mtm_and_websocket(monkeypatch):
    from main import app
    from services.providers import upstox_market_data as umd
    from trading import bot_engine as be_mod
    from trading.bot_engine import AITradingEngine

    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda _now: True)

    class _FakeBroker:
        is_paper = True

        def __init__(self):
            self.updated = {}

        async def get_positions(self):
            return [{"symbol": "TCS", "ticker": "NSE_EQ|INE467B01029", "quantity": 2, "avg_price": 3500.0}]

        def update_price(self, ticker, ltp):
            self.updated[ticker] = ltp

        async def get_account(self):
            return {"initial_capital": 50000.0, "total_equity": 50250.0, "cash": 43000.0, "total_pnl": 250.0, "is_paper": True}

    eng = AITradingEngine()
    broker = _FakeBroker()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    async def _fake_batch(syms):
        return {
            "TCS": {
                "symbol": "TCS",
                "ltp": 3625.0,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        }

    monkeypatch.setattr(umd, "get_live_quotes_batch", _fake_batch)
    quotes = await eng._mark_positions_to_live(broker, {"TCS": umd.INSTRUMENT_KEYS["TCS"]})
    assert quotes["TCS"] == 3625.0
    assert broker.updated["NSE_EQ|INE467B01029"] == 3625.0

    # Verify FastAPI /ws/live endpoint streams live JSON telemetry cleanly
    with TestClient(app) as tc:
        with tc.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "live_tick"
            assert "portfolio" in msg
            assert "bot" in msg
            assert "positions" in msg
            assert "feed_status" in msg


@pytest.mark.asyncio
async def test_sync_live_ticks_once_news_edges_and_ws_auth(monkeypatch):
    from api.routes import news as news_route
    from services import ingestion as ing_mod
    from services.providers import upstox_market_data as umd
    from trading import bot_engine as be_mod
    import main as main_mod

    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda _now: True)

    class _FakeBroker:
        def __init__(self):
            self.prices = {}

        async def get_positions(self):
            return [{"symbol": "HAL", "ticker": "HAL", "quantity": 1}]

        def update_price(self, sym, ltp):
            self.prices[sym] = ltp

    orig_broker = be_mod.engine.broker
    fake_broker = _FakeBroker()
    be_mod.engine.broker = fake_broker

    async def _fake_poll(syms):
        assert "HAL" in syms
        return [{"symbol": "HAL", "ltp": 5412.5}]

    monkeypatch.setattr(ing_mod.live_feed, "poll_symbols", _fake_poll)
    try:
        ticks = await ing_mod.sync_live_ticks_once(["RELIANCE"])
        assert ticks == [{"symbol": "HAL", "ltp": 5412.5}]
        assert fake_broker.prices["HAL"] == 5412.5
    finally:
        be_mod.engine.broker = orig_broker


    # Edge cases on news staleness helper
    assert news_route._events_are_stale([]) is True
    assert news_route._events_are_stale([{"published_at": "bad-date"}]) is True
    assert news_route._events_are_stale([{"retrieved_at": datetime.now(timezone.utc).isoformat()}]) is False

    # Missing-symbol fallback + non-dict / unmapped item branches + empty list
    assert await umd.get_live_quotes_batch([]) == {}
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    umd._LIVE_QUOTE_CACHE.clear()

    class _PartialClient:
        async def get(self, url, headers=None, params=None):
            class _R:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {
                        "data": {
                            "bad_str": "not-a-dict",
                            "NSE_EQ:UNKNOWN": {"instrument_token": "NSE_EQ|BAD", "last_price": 1.0},
                        }
                    }
            return _R()

    @asynccontextmanager
    async def _partial_ctx(timeout=10.0):
        yield _PartialClient()

    async def _fake_single(sym: str):
        return {"symbol": sym, "ltp": 999.0}

    monkeypatch.setattr(umd, "_upstox_client", _partial_ctx)
    monkeypatch.setattr(umd, "get_live_quote", _fake_single)
    partial = await umd.get_live_quotes_batch(["INFY"])
    assert partial["INFY"]["ltp"] == 999.0

    # sync_live_ticks_once with no token returns [] and with symbols=None uses WATCHLIST
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "")
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "")
    assert await ing_mod.sync_live_ticks_once() == []

    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    be_mod.engine.broker = fake_broker
    try:
        ticks2 = await ing_mod.sync_live_ticks_once(None)
        assert ticks2 == [{"symbol": "HAL", "ltp": 5412.5}]
    finally:
        be_mod.engine.broker = orig_broker

    orig_auth = main_mod.settings.api_auth_enabled
    main_mod.settings.api_auth_enabled = True
    try:
        from starlette.websockets import WebSocketDisconnect
        with TestClient(main_mod.app) as tc:
            with pytest.raises((WebSocketDisconnect, Exception)):
                with tc.websocket_connect("/ws/live"):
                    pass
    finally:
        main_mod.settings.api_auth_enabled = orig_auth


@pytest.mark.asyncio
async def test_sync_live_ticks_does_not_poll_outside_nse_session(monkeypatch):
    from services import ingestion as ing_mod
    from trading import bot_engine as be_mod

    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda _now: False)

    async def fail_if_polled(_symbols):
        raise AssertionError("live quotes must not be polled while the NSE session is closed")

    monkeypatch.setattr(ing_mod.live_feed, "poll_symbols", fail_if_polled)
    assert await ing_mod.sync_live_ticks_once(["TCS"]) == []


def test_live_feed_deduplicates_unchanged_quote_snapshots():
    from services.ingestion import KafkaReadyQueue, LiveFeed

    feed = LiveFeed(queue=KafkaReadyQueue(), redis_client=object(), mock=False)
    tick = {
        "symbol": "TCS",
        "timestamp": "2026-12-20T05:30:00+00:00",
        "last_trade_at": "2026-12-20T05:30:00+00:00",
        "quote_updated_at": "2026-12-20T05:30:01+00:00",
        "ltp": 3500.0,
        "best_bid": 3499.5,
        "best_ask": 3500.5,
        "bid_qty": 100,
        "ask_qty": 120,
        "volume": 5000,
        "oi": 0,
    }

    feed.on_tick(tick)
    feed.on_tick({**tick, "quote_updated_at": "2026-12-20T05:30:07+00:00"})

    assert feed.ticks_ingested == 1
    assert feed.queue.stats()["topics"]["ticks"] == 1


@pytest.mark.asyncio
async def test_signals_dynamic_scan_overlay_and_1d_fallback(monkeypatch):
    from api.routes import signals as sig_mod
    from intelligence import decision_engine as de_mod
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd
    from trading import bot_engine as be_mod

    monkeypatch.setattr(be_mod, "_is_nse_swing_session_open", lambda _now: True)

    rows = [
        {"symbol": "TCS", "last_close": 3500.0},
        {"symbol": "SKIPME", "last_close": 100.0},
    ]
    recs = [{"symbol": "TCS", "last_close": 3500.0, "suggested_budget_inr": 10000.0, "suggested_qty": 2}]
    updated = sig_mod._overlay_live_quotes_on_swing(
        rows,
        {"TCS": {"ltp": 3600.0, "close": 3500.0, "timestamp": "2026-12-15T10:00:00+00:00"}},
        capital=50_000.0,
        recalc_qty=False,
    )
    assert updated is True
    assert rows[0]["live_ltp"] == 3600.0
    assert rows[0]["live_change_pct"] == 2.86
    sig_mod._overlay_live_quotes_on_swing(
        recs,
        {"TCS": {"ltp": 3600.0, "close": 3500.0, "timestamp": "2026-12-15T10:00:00+00:00"}},
        capital=50_000.0,
        recalc_qty=True,
    )
    assert recs[0]["suggested_qty"] == 2

    # Exercise list_signals + list_swing_signals dynamic scan & live overlay paths
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr("core.universe.is_nse_equity_session_open", lambda _dt: True)
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
    sig_mod._SWING_CACHE.clear()

    class _FakeBroker:
        async def get_account(self):
            return {"total_equity": 50000.0}

        async def get_positions(self):
            return [{"symbol": "HAL"}]

    orig_broker = be_mod.engine.broker
    be_mod.engine.broker = _FakeBroker()
    try:
        monkeypatch.setattr(
            sa_mod,
            "score_latest_swing_universe",
            lambda **kw: {
                "status": "ok",
                "stale_days": 1,
                "all_ranked": [{"symbol": "DABUR", "rank": 1, "last_close": 400.0}],
                "recommendations": [{"symbol": "DABUR", "rank": 1, "last_close": 400.0, "suggested_budget_inr": 4000.0, "suggested_qty": 10}],
            },
        )
        bg_called = {"ok": False}

        async def _fake_bg_refresh(days_back: int = 15):
            bg_called["ok"] = True
            return {"updated_symbols": 1}

        monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", _fake_bg_refresh)
        monkeypatch.setattr(sig_mod, "_BG_DAILY_REFRESH_TS", float("-inf"))
        from intelligence import deep_quant_net as dq_mod
        monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda **kw: {"DABUR": {"deep_pred_15d_pct": 1.2}})
        monkeypatch.setattr(
            umd,
            "get_live_quotes_batch",
            lambda syms: _async_val({"DABUR": {"ltp": 410.0, "close": 400.0, "timestamp": "2026-12-15T10:00:00+00:00"}}),
        )
        seen_syms = []

        async def _fake_analyze(sym, *args, **kwargs):
            seen_syms.append(sym)
            return {"id": f"sig_{sym}", "symbol": sym, "confidence": 65, "direction": "NO_TRADE"}

        monkeypatch.setattr(sig_mod, "_analyze_symbol", _fake_analyze)
        sig_payload = await sig_mod.list_signals()
        assert "HAL" in seen_syms and "DABUR" in seen_syms
        assert sig_payload["signals"]

        sw_payload = await sig_mod.list_swing_signals()
        import asyncio
        await asyncio.sleep(0.02)
        assert bg_called["ok"] is True
        assert sw_payload["data_source"] == "Upstox Real-Time NSE + Swing Alpha"
        assert sw_payload["all_ranked"][0]["live_ltp"] == 410.0

        # Exercise bot_engine news sync & batch quote exception fallback cleanly
        class _FallbackBroker:
            is_paper = True
            updated = {}
            async def get_positions(self):
                return [{"symbol": "DABUR", "ticker": "DABUR", "quantity": 1, "avg_price": 400.0}]
            def update_price(self, sym, ltp):
                self.updated[sym] = ltp

        fb = _FallbackBroker()
        monkeypatch.setattr(umd, "get_live_quotes_batch", lambda syms: (_ for _ in ()).throw(RuntimeError("batch fail")))
        monkeypatch.setattr(be_mod, "get_live_quote", lambda s: _async_val({"symbol": s, "ltp": 405.0, "timestamp": datetime.now(timezone.utc).isoformat()}))
        res_fb = await be_mod.AITradingEngine()._mark_positions_to_live(fb, {"DABUR": umd.INSTRUMENT_KEYS["DABUR"]})
        assert res_fb["DABUR"] == 405.0
    finally:
        be_mod.engine.broker = orig_broker
        sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
        sig_mod._SWING_CACHE.clear()

    # Exercise live 1D fallback when 30m fails inside decision_engine.answer_stock_question
    async def _fake_features(sym: str, interval: str = "30m"):
        if interval == "30m":
            raise RuntimeError("30m closed")
        return {
            "symbol": sym, "ltp": 1270.0, "close": 1270.0, "open": 1265.0, "high": 1280.0, "low": 1260.0,
            "rsi": 55.0, "prev_rsi": 52.0, "sma20": 1250.0, "ema9": 1265.0, "ema21": 1255.0,
            "macd_hist": 1.0, "bb_pct_b": 0.6, "atr14": 15.0, "vol_ratio": 1.2, "source": "Upstox 1D Live",
        }

    monkeypatch.setattr(umd, "compute_features", _fake_features)
    monkeypatch.setattr(umd, "get_live_quote", lambda s: _async_val({"symbol": s, "ltp": 1270.0}))
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda **kw: {"all_ranked": [], "recommendations": []})
    ans = await de_mod.answer_stock_question("analyze RELIANCE", symbol="RELIANCE", use_llm=False)
    assert ans["symbol"] == "RELIANCE"
    assert ans["technicals"]["source"] == "Upstox 1D Live"


@pytest.mark.asyncio
async def test_main_live_stream_ws_and_edge_branches(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace
    import main as main_mod
    from api.routes import news as news_mod
    from api.routes import signals as sig_mod
    from services.providers import upstox_market_data as umd
    from trading import bot_engine as be_mod

    # 1. _LIVE_QUOTE_CACHE overflow clear + compute_features short/empty candles
    monkeypatch.setattr(umd, "get_market_data_token", lambda: "analytics.token.sig")
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    umd._LIVE_QUOTE_CACHE.clear()
    for i in range(260):
        umd._LIVE_QUOTE_CACHE[f"SYM{i}"] = (0.0, {"ltp": 100.0})

    class _MockResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {"data": {"NSE_EQ|BAD": "not-a-dict", umd.INSTRUMENT_KEYS["TCS"]: {"instrument_token": umd.INSTRUMENT_KEYS["TCS"], "last_price": 3510.0, "ohlc": {"close": 3500.0}}}}

    class _MockClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, *a, **kw): return _MockResp()

    monkeypatch.setattr(umd, "_upstox_client", lambda timeout=10.0: _MockClient())
    batch = await umd.get_live_quotes_batch(["TCS"])
    assert batch["TCS"]["ltp"] == 3510.0

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(umd, "get_candles", lambda sym, interval="5m", days_back=5: _async_val([]))
    with pytest.raises(ValueError):
        await umd.compute_features("TCS", interval="5m")
    monkeypatch.setattr(umd, "get_candles", lambda sym, interval="5m", days_back=5: _async_val([{"close": 100.0}] * 5))
    with pytest.raises(ValueError):
        await umd.compute_features("TCS", interval="5m")

    # 2. news corrupt JSON & RSS error fallback & signals _bg_daily_sync error + broker exception
    bad_ev = tmp_path / "bad_events.json"
    bad_ev.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(news_mod, "EVENTS_PATH", bad_ev)
    assert news_mod._read_real_events() == []
    assert news_mod._events_are_stale([{"headline": "No ts"}]) is True
    monkeypatch.setattr(news_mod, "_LAST_NEWS_REFRESH_MONOTONIC", float("-inf"))
    async def _err_news():
        raise RuntimeError("rss down")
    monkeypatch.setattr("intelligence.rss_ingester.ingest_public_news", _err_news)
    res_news = await news_mod.list_news(limit=5)
    assert res_news == {"items": [], "count": 0}

    sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
    sig_mod._SWING_CACHE.clear()
    class _BrokenBroker:
        async def get_account(self): raise RuntimeError("acct err")
        async def get_positions(self): raise RuntimeError("pos err")

    orig_broker = be_mod.engine.broker
    be_mod.engine.broker = _BrokenBroker()
    try:
        from intelligence import swing_alpha as sa_mod
        monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda **kw: {"status": "ok", "stale_days": 1, "all_ranked": [{"symbol": "TCS", "rank": 1, "last_close": 3500.0}], "recommendations": []})
        monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", lambda **kw: (_ for _ in ()).throw(RuntimeError("sync fail")))
        monkeypatch.setattr(sig_mod, "_BG_DAILY_REFRESH_TS", float("-inf"))
        monkeypatch.setattr(umd, "get_live_quotes_batch", lambda syms: _async_val({}))
        sw_err = await sig_mod.list_swing_signals()
        await asyncio.sleep(0.02)
        assert sw_err["all_ranked"][0]["symbol"] == "TCS"

        # _build_ws_telemetry_snapshot with broken broker
        snap = await main_mod._build_ws_telemetry_snapshot()
        assert snap["portfolio"] == {} and snap["positions"] == []
    finally:
        be_mod.engine.broker = orig_broker
        sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
        sig_mod._SWING_CACHE.clear()

    # 3. live_telemetry_websocket disconnect & send error close + lifespan _live_market_stream_loop
    from fastapi import WebSocketDisconnect

    class _DisconnectWS:
        headers = {}
        query_params = {}
        accepted = False
        async def accept(self): self.accepted = True
        async def send_json(self, data): raise WebSocketDisconnect()
        async def close(self, code=1000): pass

    ws1 = _DisconnectWS()
    await main_mod.live_telemetry_websocket(ws1)
    assert ws1.accepted is True

    class _ErrorWS:
        headers = {}
        query_params = {}
        closed = False
        async def accept(self): pass
        async def send_json(self, data): raise RuntimeError("ws send boom")
        async def close(self, code=1000): self.closed = True

    ws2 = _ErrorWS()
    await main_mod.live_telemetry_websocket(ws2)
    assert ws2.closed is True

    monkeypatch.setattr("services.ingestion.sync_live_ticks_once", lambda: _async_val([{"symbol": "TCS", "ltp": 3500.0}]))
    monkeypatch.setattr("services.ingestion.live_feed.connect", lambda: None)
    monkeypatch.setattr("intelligence.swing_alpha.score_latest_swing_universe", lambda **kw: {"recommendations": []})
    monkeypatch.setattr("intelligence.deep_quant_net.predict_deep_swing_for_universe", lambda: {})
    monkeypatch.setattr("intelligence.options_regime_agent.fetch_live_options_regime", lambda: _async_val({"status": "ok"}))
    monkeypatch.setattr("intelligence.rss_ingester.ingest_public_news", lambda: _async_val([]))
    monkeypatch.setattr("api.routes.signals.list_signals", lambda: _async_val({"signals": []}))
    monkeypatch.setattr(be_mod, "load_bot_runtime_state", lambda: {"should_run": False})

    orig_sleep = asyncio.sleep
    async def _fast_sleep(sec, *a, **kw):
        await orig_sleep(0.01 if sec > 0.1 else sec)

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)
    async with main_mod.lifespan(main_mod.app):
        await orig_sleep(0.05)


async def _async_val(val):
    return val

