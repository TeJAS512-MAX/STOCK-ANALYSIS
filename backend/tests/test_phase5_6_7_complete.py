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
