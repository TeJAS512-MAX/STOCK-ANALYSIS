"""Batch 2 coverage suite: paper_arena, strategy_v1, event_radar, rss_ingester, monte_carlo, readiness, stock_trading_agent."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


def test_strategy_v1_and_event_radar_and_monte_carlo(tmp_path, monkeypatch) -> None:
    from intelligence import event_radar as er_mod
    from intelligence import monte_carlo_agent as mc_mod
    from intelligence import strategy_v1 as sv1

    # 1. strategy_v1 all 3 RSI branches
    r_buy = sv1.evaluate({"symbol": "RELIANCE", "rsi": 22.0, "ltp": 1400.0, "sma20": 1390.0})
    assert r_buy["direction"] == "LONG"
    assert sv1.evaluate({"symbol": "RELIANCE", "rsi": 78.0, "ltp": 1400.0})["direction"] == "NO_TRADE"
    assert sv1.evaluate({"symbol": "RELIANCE", "rsi": 50.0, "ltp": 1400.0})["direction"] == "NO_TRADE"

    # 2. EventRadar full CRUD + PIT + noise purge + corrupt load
    db_file = tmp_path / "events_db.json"
    db_file.write_text("{bad json", encoding="utf-8")
    monkeypatch.setattr(er_mod, "DB_PATH", str(db_file))
    radar = er_mod.EventRadar()
    assert radar.events_db == []

    ev1 = radar.add_event("TCS", "earnings", "MoneyControl News", "https://ex/1", "TCS Q3 Profit Jumps", "2026-12-01T10:00:00+00:00")
    assert ev1 is not None
    assert radar.add_event("TCS", "earnings", "MoneyControl News", "https://ex/1", "TCS Q3 Profit Jumps", "2026-12-01T10:00:00+00:00") is None
    assert len(radar.get_unprocessed_events()) == 1

    radar.update_event(ev1["event_id"], {"available_at": "2026-12-01T10:05:00+00:00", "status": "ANALYZED"})
    assert radar.get_unprocessed_events() == []
    assert len(radar.fetch_pit_events("TCS", "2026-12-01T11:00:00+00:00")) == 1
    assert len(radar.fetch_pit_events("TCS", "2026-12-01T09:00:00+00:00")) == 0

    radar.add_event("TCS", "other", "RSS", "https://ex/2", "Unverified pending event", "2026-12-02T10:00:00+00:00")
    radar.add_event("TCS", "spam", "RSS", "https://ex/3", "Bitcoin rally alert", "2026-12-02T11:00:00+00:00")
    radar.inject_simulated_catalysts_for_dev()
    assert len(radar.fetch_recent_events("TCS", include_simulated=True)) >= 2
    assert radar.purge_noise_events(("bitcoin",)) == 1
    assert radar.purge_noise_events(()) == 0

    # 3. Monte Carlo edge cases + stress report cache
    assert mc_mod.run_block_monte_carlo([1.0])["status"] == "REJECTED"
    rep_file = tmp_path / "mc.json"
    monkeypatch.setattr(mc_mod, "MONTE_CARLO_REPORT_PATH", rep_file)
    assert mc_mod.get_cached_stress_report()["status"] == "not_evaluated"
    rep_file.write_text("{corrupt", encoding="utf-8")
    assert mc_mod.get_cached_stress_report()["status"] == "error"
    rep_file.write_text(json.dumps({"stress_gate_passed": True}), encoding="utf-8")
    assert mc_mod.get_cached_stress_report()["stress_gate_passed"] is True

    # Mocked evaluate_live_swing_stress across all dev folds + blind holdout
    import intelligence.swing_alpha as sa_mod

    dates = pd.date_range("2024-01-01", periods=300, freq="B")
    rows = []
    for dt in dates:
        for sym in ("TCS", "INFY"):
            rows.append({"dt": dt, "symbol": sym, "sector": "IT", "close": 100.0, "fwd_15d": 1.2, "rsi14": 55.0, **{c: 0.1 for c in sa_mod.SWING_FEATURE_COLUMNS}})
    fake_panel = pd.DataFrame(rows)
    monkeypatch.setattr(sa_mod, "build_swing_panel", lambda *a, **kw: fake_panel)
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", tmp_path / "missing_daily.json")
    monkeypatch.setattr(sa_mod, "_fit_swing_model", lambda *a, **kw: type("_M", (), {"predict": lambda s, df: np.full(len(df), 2.5)})())
    monkeypatch.setattr(sa_mod, "_simulate_swing_partition_all_offsets", lambda *a, **kw: {"_period_pnls": [420.0, 580.0, -140.0, 490.0, 350.0]})
    stress = mc_mod.evaluate_live_swing_stress(historical_data={"TCS": []}, n_simulations=100, save_report=True)
    assert stress["stress_gate_passed"] is True
    assert rep_file.is_file()


async def test_rss_ingester_and_readiness_branches(tmp_path, monkeypatch) -> None:
    from intelligence import event_radar as er_mod
    from intelligence import readiness as rd_mod
    from intelligence import rss_ingester as rss_mod

    # 1. RSS ingester
    db_file = tmp_path / "rss_events.json"
    monkeypatch.setattr(er_mod, "DB_PATH", str(db_file))
    local_radar = er_mod.EventRadar()
    monkeypatch.setattr(rss_mod, "event_radar", local_radar)
    monkeypatch.setattr(rss_mod, "_feed_urls", lambda syms, chunk_size=8: ["https://ok.xml", "https://bad.xml", "https://err.xml"])

    rss_xml = (
        b'<?xml version="1.0"?><rss><channel>'
        b"<item><title>Tata Consultancy Services wins $500M deal as RBI holds repo rate</title><link>https://x/1</link><pubDate>Thu, 04 Dec 2026 08:00:00 GMT</pubDate></item>"
        b"<item><title>Tata Consultancy Services wins $500M deal as RBI holds repo rate</title><link>https://x/1</link><pubDate>Thu, 04 Dec 2026 08:00:00 GMT</pubDate></item>"
        b"<item><title>Reliance Industries announces bankruptcy fraud shutdown</title><link>https://x/2</link><pubDate>invalid-date</pubDate></item>"
        b"<item><title>Random unrelated gadget review</title><link>https://x/3</link><pubDate>Thu, 04 Dec 2026 09:00:00 GMT</pubDate></item>"
        b"<item><title></title><link>https://x/4</link><pubDate></pubDate></item>"
        b"</channel></rss>"
    )

    class _FakeHttpClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url: str):
            if "ok.xml" in url:
                return type("_R", (), {"content": rss_xml, "raise_for_status": lambda s: None})()
            if "bad.xml" in url:
                return type("_R", (), {"content": b"<not-xml>", "raise_for_status": lambda s: None})()
            raise httpx.ConnectError("network down")

    monkeypatch.setattr(rss_mod.httpx, "AsyncClient", _FakeHttpClient)
    monkeypatch.setattr(rss_mod.ai_debate_engine, "analyze_event", lambda *a, **kw: {"what_changed": "Catalyst LLM unavailable or returned invalid output."})
    monkeypatch.setattr(rss_mod.ai_debate_engine, "analyze_catalyst_deterministic", lambda *a, **kw: {"sentiment_label": "POSITIVE", "impact_score": 0.7, "final_decision": "BUY"})

    added_cnt = await rss_mod.ingest_public_news()
    assert added_cnt >= 2

    # Top-level HTTPError handler
    class _ErrClient(_FakeHttpClient):
        async def __aenter__(self):
            raise httpx.ConnectError("outer fail")

    monkeypatch.setattr(rss_mod.httpx, "AsyncClient", _ErrClient)
    assert await rss_mod.ingest_public_news() == 0

    # 2. Readiness: _jwt_expiry_status & evaluate_system_readiness strategy branches
    assert rd_mod._jwt_expiry_status(None)["expired"] is True
    assert rd_mod._jwt_expiry_status("opaque-short")["present"] is True
    assert rd_mod._jwt_expiry_status("a.!!!.c")["present"] is True
    assert rd_mod._jwt_expiry_status("a.e30.c")["expires_at"] is None  # {"": empty json `{}` has no exp}

    rd_path = tmp_path / "readiness.json"
    monkeypatch.setattr(rd_mod, "READINESS_REPORT_PATH", rd_path)
    monkeypatch.setattr(rd_mod, "get_swing_status", lambda: {"swing_oos_ready": False})
    monkeypatch.setattr(rd_mod, "get_deep_quant_status", lambda: {"passed_blind_holdout": False})
    monkeypatch.setattr(rd_mod, "get_candidate_status", lambda: {"state": "qualified_research"})
    monkeypatch.setattr(
        rd_mod,
        "evaluate_walk_forward_intraday",
        lambda *a, **kw: {
            "combined_net_profit": 250.0,
            "combined_profit_factor": 1.8,
            "worst_fold_max_drawdown": 50.0,
            "mean_trade_pnl_95pct_ci": [2.0, 15.0],
        },
    )
    rep_intra = rd_mod.evaluate_system_readiness(historical_data={"TCS": []}, save_report=True, ml_mode="aggressive")
    assert rep_intra["recommended_strategy"] == "intraday_30m"
    assert rd_path.is_file()

    monkeypatch.setattr(
        rd_mod,
        "evaluate_walk_forward_intraday",
        lambda *a, **kw: {
            "combined_net_profit": -100.0,
            "combined_profit_factor": 0.5,
            "worst_fold_max_drawdown": 99999.0,
            "mean_trade_pnl_95pct_ci": [-5.0, -1.0],
        },
    )
    rep_paper = rd_mod.evaluate_system_readiness(historical_data={"TCS": []}, save_report=False)
    assert rep_paper["recommended_strategy"] == "paper_only"


async def test_paper_arena_complete_simulation_and_tracks(tmp_path, monkeypatch) -> None:
    from intelligence import deep_quant_net as dq_mod
    from intelligence import online_learner as ol_mod
    from intelligence import paper_arena as pa_mod
    from intelligence import swing_alpha as sa_mod

    rep_file = tmp_path / "paper_arena.json"
    monkeypatch.setattr(pa_mod, "ARENA_REPORT_PATH", rep_file)
    assert pa_mod.get_latest_paper_arena_report()["status"] == "not_run"
    rep_file.write_text("{bad", encoding="utf-8")
    assert pa_mod.get_latest_paper_arena_report()["status"] == "error"
    pa_mod._write_arena_report({"status": "ok"})
    assert pa_mod.get_latest_paper_arena_report()["status"] == "ok"

    # Build synthetic daily dataset (210 sessions across 6 symbols + NIFTY50 + ZOMATO alias)
    dates = pd.date_range("2025-01-01", periods=220, freq="B", tz="Asia/Kolkata")
    daily_hist: dict[str, list[dict]] = {"NIFTY50": []}
    for i, dt in enumerate(dates):
        px_idx = 22000.0 + i * 10.0
        daily_hist["NIFTY50"].append({"timestamp": dt.isoformat(), "open": px_idx, "high": px_idx + 20, "low": px_idx - 20, "close": px_idx, "volume": 100000})

    specs = [
        ("TCS", "IT", 0.4),
        ("INFY", "IT", 0.3),
        ("RELIANCE", "ENERGY", -0.1),
        ("HDFCBANK", "BANKING", 0.2),
        ("ETERNAL", "CONSUMER", 0.35),
        ("ZOMATO", "CONSUMER", 0.35),
    ]
    for sym, _sec, drift in specs:
        bars = []
        price = 500.0
        for i, dt in enumerate(dates):
            # Create sharp dip mid-arena so stop-loss triggers on one symbol and trailing profit lock on another
            if sym == "INFY" and 160 <= i <= 170:
                price *= 0.96
            else:
                price *= (1.0 + (drift + np.sin(i / 4.0) * 0.6) / 100.0)
            bars.append({
                "timestamp": dt.isoformat(),
                "open": round(price, 2),
                "high": round(price * 1.07, 2),
                "low": round(price * 0.985, 2),
                "close": round(price, 2),
                "volume": 500000,
            })
        daily_hist[sym] = bars

    lookup = pa_mod._build_ohlc_lookup(daily_hist)
    assert all(k[0] != "ZOMATO" for k in lookup)

    # Error branches
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", tmp_path / "missing.json")
    assert (await pa_mod.run_paper_arena_simulation(historical_data=None))["status"] == "error"
    assert (await pa_mod.run_paper_arena_simulation(historical_data=daily_hist, arena_sessions=200))["status"] == "error"

    # Mock heavy neural/ridge fit so full run_paper_arena_simulation executes cleanly in <1s
    class _DummyModel:
        def predict(self, df):
            out = np.full(len(df), 3.0)
            return out

    monkeypatch.setattr(sa_mod, "_fit_swing_model", lambda *a, **kw: _DummyModel())
    monkeypatch.setattr(dq_mod, "_fit_deep_model_on_slice", lambda *a, **kw: ("m", np.zeros(1), np.ones(1), {}))

    def _fake_pq(m, x, mean, std):
        n = len(x)
        # First sample has wide conformal interval -> triggers vetoed_by_conformal
        out = np.column_stack([np.full(n, 0.5), np.full(n, 2.5), np.full(n, 4.5)])
        if n > 0:
            out[0] = [-15.0, 2.5, 20.0]
        return out

    monkeypatch.setattr(dq_mod, "_predict_quantiles", _fake_pq)

    # Intraday subprocess helper error & timeout coverage
    class _ProcTimeout:
        async def communicate(self):
            await asyncio.sleep(0.2)
            return b"", b""

        def kill(self):
            pass

        async def wait(self):
            return 0

    class _ProcFail:
        returncode = 1

        async def communicate(self):
            return b"", b"boom"

    async def _exec_timeout(*a, **kw):
        return _ProcTimeout()

    async def _exec_fail(*a, **kw):
        return _ProcFail()

    monkeypatch.setattr(pa_mod.asyncio, "create_subprocess_exec", _exec_timeout)
    assert (await pa_mod._run_intraday_arena_subprocess(20_000.0, "aggressive", timeout_s=0.01))["reason"].startswith("timeout")
    monkeypatch.setattr(pa_mod.asyncio, "create_subprocess_exec", _exec_fail)
    assert (await pa_mod._run_intraday_arena_subprocess(20_000.0, "aggressive"))["reason"] == "subprocess_exit_1"

    # Also test insufficient intraday data & full intraday arena with lightweight synthetic fit
    assert pa_mod._run_intraday_unseen_arena(intraday_data={"TCS": []}, initial_capital=20_000.0)["reason"] == "insufficient_intraday_bars"

    sim = await pa_mod.run_paper_arena_simulation(
        historical_data=daily_hist,
        intraday_data={"TCS": daily_hist["TCS"]},  # skipped cleanly in Track B while Track A completes full replay
        initial_capital=50_000.0,
        arena_sessions=40,
        deep_epochs=2,
        run_llm_post_mortem=False,
        warm_online_learner=False,
        save_report=False,
    )
    assert sim["status"] == "ok"
    assert sim["swing_paper_arena"]["adaptive_ai"]["total_trades"] >= 1


async def test_stock_trading_agent_complete_methods(monkeypatch) -> None:
    from intelligence import ai_debate as ad_mod
    from intelligence import decision_engine as de_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import paper_arena as pa_mod
    from intelligence import readiness as rd_mod
    from intelligence import stock_trading_agent as sta_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    ag = sta_mod.stock_trading_agent
    assert ag.norm_symbol("zomato") == "ETERNAL"

    # Counterfactual NO_TRADE vs BUY
    cf_nt = ag.compute_counterfactual(
        {
            "symbol": "TCS",
            "verdict": "NO_TRADE",
            "models": {
                "swing_15d": {"predicted_15d_net_pct": -0.5},
                "intraday_ml": {"raw_probability": 0.40, "approval_threshold": 0.65},
                "news_debate": {"decision": "NO_TRADE", "bear_case": "Guidance cut"},
            },
            "ensemble": {"pillar_votes": {"news": "VETO"}},
            "levels": {},
        },
        {"uncertainty_abstain": True, "conformal_width_90_pct": 25.0},
    )
    assert len(cf_nt["blockers"]) == 4

    cf_buy = ag.compute_counterfactual(
        {"symbol": "TCS", "verdict": "BUY", "models": {}, "ensemble": {}, "levels": {"stop_loss_inr": 3500.0}},
        None,
    )
    assert cf_buy["current_verdict"] == "BUY"

    orig_broker = be_mod.engine.broker
    try:
        be_mod.engine.broker = PaperBroker(initial_capital=50_000.0, state_path=None)
        monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"recommended_strategy": "swing_15d_cnc_delivery", "paper_ready": True})

        st = await ag.get_status()
        assert st["agent_id"] == "stock_trading_agent"
        assert (await ag.get_readiness_and_gates())["readiness"]["paper_ready"] is True
        assert (await ag.get_portfolio_and_performance())["equity"] > 0
        assert (await ag.get_learning_report())["status"] == "ok"

        async def _bad_q(sym: str):
            raise RuntimeError("quote err")

        monkeypatch.setattr(umd_mod, "get_live_quote", _bad_q)
        assert "error" in await ag.get_live_quote("TCS")

        monkeypatch.setattr(
            dq_mod,
            "predict_deep_swing_for_universe",
            lambda: {
                "TCS": {"symbol": "TCS", "deep_pred_15d_pct": 2.4, "conformal_low_90_pct": 0.5, "conformal_high_90_pct": 4.2, "conformal_width_90_pct": 3.7},
                "INFY": {"symbol": "INFY", "deep_pred_15d_pct": 1.8},
            },
        )
        monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "trained"})
        assert (await ag.get_pytorch_conformal("TCS"))["symbol"] == "TCS"
        assert len((await ag.get_pytorch_conformal())["top_5_predictions"]) == 2

        monkeypatch.setattr(
            sa_mod,
            "score_latest_swing_universe",
            lambda capital=50000.0: {
                "as_of": "2026-12-05",
                "stale_days": 0,
                "nifty_above_sma200": True,
                "nifty_above_sma50": True,
                "recommendations": [{"symbol": "TCS"}],
                "all_ranked": [{"symbol": "TCS"}, {"symbol": "INFY"}, {"symbol": "WIPRO"}],
            },
        )
        assert len((await ag.get_top_swing_opportunities(limit=3))["recommendations"]) == 1

        async def _fake_ask(q, *, symbol=None, exchange="NSE", capital=50000.0, use_llm=False):
            return {
                "symbol": symbol or "TCS",
                "verdict": "BUY",
                "levels": {"entry_price_inr": 3800.0, "stop_loss_inr": 3650.0, "target_price_inr": 4100.0, "suggested_qty": 2},
                "models": {"swing_15d": {"rank": 1, "predicted_15d_net_pct": 2.5}, "intraday_ml": {"raw_probability": 0.6}},
                "technicals": {"rsi": 52.0},
            }

        monkeypatch.setattr(de_mod, "answer_stock_question", _fake_ask)
        assert (await ag.analyze_stock_setup("analyze tcs", symbol="TCS"))["oracle"]["symbol"] == "TCS"
        comp = await ag.compare_stocks(["TCS"])
        assert len(comp) == 3

        monkeypatch.setattr(ad_mod.ai_debate_engine, "fetch_live_headlines", lambda s, lim=3: [{"headline": "TCS dividend", "source": "NSE"}])
        news_res = await ag.get_news_and_sentiment("TCS", scorer=lambda hl: {"sentiment": "POSITIVE"})
        assert news_res["headlines"][0]["nlp"]["sentiment"] == "POSITIVE"

        # Action wrappers
        monkeypatch.setattr(be_mod.engine, "start", lambda **kw: True)
        monkeypatch.setattr(be_mod.engine, "stop", lambda: {"status": "stopped", "is_running": False})
        assert (await ag.start_autonomous_trading())["status"] == "started"
        assert (await ag.stop_autonomous_trading())["status"] == "stopped"

        async def _async_start(**kw):
            return {"status": "started", "custom": True}

        monkeypatch.setattr(be_mod.engine, "start", _async_start)
        assert (await ag.start_autonomous_trading())["custom"] is True

        async def _fake_reset(**kw):
            return {"status": "reset"}

        async def _fake_arena(**kw):
            return {"status": "arena_ok"}

        async def _fake_step(**kw):
            return {"status": "step_ok"}

        async def _fake_train(**kw):
            return {"status": "train_ok"}

        monkeypatch.setattr(be_mod.engine, "reset_paper_account", _fake_reset)
        monkeypatch.setattr(pa_mod, "run_paper_arena_simulation", _fake_arena)
        monkeypatch.setattr(tp_mod, "run_live_paper_trading_step", _fake_step)
        monkeypatch.setattr(tp_mod, "run_live_training_pipeline", _fake_train)
        assert (await ag.reset_paper_portfolio())["status"] == "reset"
        assert (await ag.run_paper_arena())["status"] == "arena_ok"
        assert (await ag.execute_paper_cycle())["status"] == "step_ok"
        assert (await ag.retrain_models())["status"] == "train_ok"
    finally:
        be_mod.engine.broker = orig_broker
