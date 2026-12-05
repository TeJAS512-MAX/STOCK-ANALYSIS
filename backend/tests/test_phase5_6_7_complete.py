"""End-to-end verification suite for Phases 5, 6, and 7 (LiveFeed, FakeRedis, ExecutionAgent, Metrics, CLI)."""

from __future__ import annotations

import fakeredis
from fastapi.testclient import TestClient

from backtesting.metrics import (
    calmar_ratio,
    generate_backtest_html_report,
    max_drawdown_pct,
    profit_factor_val,
    sharpe_ratio,
    sortino_ratio,
    win_rate_pct,
)
from intelligence.ai_debate import AIDebateEngine
from run_apex_loop import run_parallel_cycle
from services.ingestion import KafkaReadyQueue, LiveFeed
from trading.execution_agent import ExecutionAgent
from trading.paper_broker import PaperBroker


def test_live_feed_kafka_queue_and_fakeredis_feature_store(monkeypatch) -> None:
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    q = KafkaReadyQueue()
    feed = LiveFeed(queue=q, redis_client=fake_r, mock=True)
    assert feed.connect() is True

    tick1 = feed.generate_mock_tick("RELIANCE", seed=101)
    env = feed.on_tick(tick1)
    assert env["symbol"] == "RELIANCE"
    assert feed.get_latest_price("RELIANCE") == env["ltp"]
    assert fake_r.get("apex:tick:RELIANCE") is not None

    consumed_ticks = q.consume("ticks", limit=5)
    consumed_feats = q.consume("features", limit=5)
    assert len(consumed_ticks) == 1
    assert len(consumed_feats) == 1
    assert "rsi" in consumed_feats[0]["payload"]

    status = feed.get_status()
    assert status["redis_backend"] == "FakeRedis"
    assert status["ticks_ingested"] == 1


def test_news_surprise_score_tracks_7d_baseline(monkeypatch) -> None:
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    eng = AIDebateEngine()
    monkeypatch.setattr(eng, "_get_cache_client", lambda: fake_r)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    res1 = eng.score_headlines_sentiment(
        [{"headline": "INFY beats estimates as profit jumps on order win"}],
        symbol="INFY",
    )
    assert res1["sentiment"] == "POSITIVE"
    assert res1["score"] > 0.4
    assert res1["surprise_score"] == res1["score"]  # baseline was 0.0

    # Negative reversal against positive 7d baseline creates stronger negative surprise
    res2 = eng.score_headlines_sentiment(
        [{"headline": "INFY misses estimates and cuts guidance"}],
        symbol="INFY",
    )
    assert res2["sentiment"] == "NEGATIVE"
    assert res2["surprise_score"] < res2["score"]


async def test_execution_agent_lifecycle_and_vwap_slicing(tmp_path, monkeypatch) -> None:
    import trading.paper_broker as pb_mod

    monkeypatch.setattr(pb_mod, "TRADE_LOG_PATH", tmp_path / "trades.log")
    broker = PaperBroker(initial_capital=5_000_000.0, state_path=None)
    agent = ExecutionAgent(broker=broker, default_slice_delay_sec=0.0)

    res = await agent.execute_order(
        symbol="TCS",
        side="BUY",
        qty=1250,
        price=1000.0,
        order_type="LIMIT",
        tag="SWING",
        product="CNC",
    )
    assert res["status"] == "FILLED"
    assert res["execution_algo"] == "VWAP_SLICED"
    assert res["vwap_slices"] == 3
    assert res["filled_qty"] == 1250
    assert len(res["child_orders"]) == 3


def test_backtest_metrics_and_html_endpoints() -> None:
    curve = [100_000.0, 101_500.0, 100_900.0, 103_200.0, 104_800.0, 106_100.0]
    trades = [{"net_pnl": 1500.0}, {"net_pnl": -600.0}, {"net_pnl": 2300.0}, {"net_pnl": 1600.0}]

    assert sharpe_ratio(curve) > 0.0
    assert sortino_ratio(curve) > 0.0
    assert calmar_ratio(curve) > 0.0
    assert 0.0 < max_drawdown_pct(curve) < 5.0
    assert win_rate_pct(trades) == 75.0
    assert profit_factor_val(trades) > 5.0

    html = generate_backtest_html_report(save_path=None)
    assert "Apex Alpha" in html
    assert "10,000-Path Block Monte Carlo" in html

    from main import app

    with TestClient(app) as client:
        r_feed = client.get("/api/v1/bot/feed-status")
        assert r_feed.status_code == 200
        assert "queue" in r_feed.json()

        r_html = client.get("/api/v1/signals/backtest-report")
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers.get("content-type", "")


def test_parallel_cli_orchestrator_mock_cycle() -> None:
    out = run_parallel_cycle(["RELIANCE"], mock_feed=True, capital=50_000.0)
    assert out["results"][0]["symbol"] == "RELIANCE"
    assert -1.0 <= out["results"][0]["fusion"]["final_score"] <= 1.0
    assert out["feed_status"]["ticks_ingested"] >= 1


async def test_unified_training_pipeline_wires_microstructure_stress_html_and_meta(tmp_path, monkeypatch) -> None:
    import json
    import backtesting.historical_fetcher as hf_mod
    import backtesting.metrics as bm_mod
    import intelligence.meta_agent as meta_mod
    import intelligence.monte_carlo_agent as mc_mod
    import intelligence.readiness as ready_mod
    import intelligence.swing_alpha as sa_mod
    import intelligence.training_pipeline as tp_mod
    import services.parquet_store as pq_mod

    fake_candles = {
        "RELIANCE": [
            {"timestamp": "2026-12-01T00:00:00+05:30", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000},
            {"timestamp": "2026-12-02T00:00:00+05:30", "open": 100.5, "high": 102.0, "low": 100.0, "close": 101.5, "volume": 1200},
        ]
    }
    cache_file = tmp_path / "daily_cache.json"
    cache_file.write_text(json.dumps(fake_candles), encoding="utf-8")
    calls: dict[str, int] = {"parquet": 0, "micro": 0, "stress": 0, "readiness": 0, "html": 0, "meta": 0}

    async def _fake_refresh(**kwargs):
        return {"status": "ok", "updated_symbols": 1, "repaired_split_symbols": []}

    async def _fake_fetch_30m(**kwargs):
        return fake_candles

    def _fake_parquet(data, *, interval="daily", parquet_root=None):
        calls["parquet"] += 1
        return len(data)

    def _fake_micro(data):
        calls["micro"] += 1
        return {"status": "ok", "trained": True, "validation_metrics": {"roc_auc": 0.62}}

    def _fake_stress(**kwargs):
        calls["stress"] += 1
        return {"stress_gate_passed": True, "full_oos_1y_stress": {"fail_rate_pct": 1.0}}

    def _fake_readiness(**kwargs):
        calls["readiness"] += 1
        return {
            "paper_ready": True,
            "swing_oos_ready": True,
            "deep_quant_ready": True,
            "intraday_oos_ready": True,
            "live_capital_ready": False,
            "live_trading_enabled": False,
            "recommended_strategy": "swing_15d_cnc_delivery",
        }

    def _fake_html(**kwargs):
        calls["html"] += 1
        return "<html>ok</html>"

    def _fake_meta(**kwargs):
        calls["meta"] += 1
        return {"version_tag": "test-snap", "files_backed_up": 1}

    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", _fake_refresh)
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", cache_file)
    monkeypatch.setattr(sa_mod, "score_latest_swing_universe", lambda capital=50000.0: {"recommendations": []})
    monkeypatch.setattr(hf_mod, "fetch_historical_data", _fake_fetch_30m)
    monkeypatch.setattr(pq_mod, "save_universe_parquet", _fake_parquet)
    monkeypatch.setattr(tp_mod, "_train_microstructure_bundle", _fake_micro)
    monkeypatch.setattr(mc_mod, "evaluate_live_swing_stress", _fake_stress)
    monkeypatch.setattr(ready_mod, "evaluate_system_readiness", _fake_readiness)
    monkeypatch.setattr(bm_mod, "generate_backtest_html_report", _fake_html)
    monkeypatch.setattr(meta_mod, "snapshot_model_artifacts", _fake_meta)

    res = await tp_mod.run_live_training_pipeline(
        days_back=30,
        full_refresh=False,
        include_swing=False,
        include_pytorch=False,
        include_microstructure=True,
        include_stress=True,
        sync_parquet=True,
        refresh_intraday_readiness=False,
    )
    assert res["status"] == "ok"
    assert calls["parquet"] == 2
    assert calls["micro"] == 1
    assert calls["stress"] == 1
    assert calls["readiness"] == 1
    assert calls["html"] == 1
    assert calls["meta"] == 1
    assert res["microstructure_model"]["trained"] is True
    assert res["monte_carlo_stress"]["stress_gate_passed"] is True
    assert res["meta_snapshot"]["version_tag"] == "test-snap"
