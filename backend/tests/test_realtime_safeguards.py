"""Offline regressions for cash, quote, permission, and validation boundaries."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from services.quote_validation import checked_quote
from trading.live_state import LiveSafetyStore, LiveStateError
from trading.execution_agent import ExecutionAgent


@pytest.mark.parametrize("side,sign", [("BUY", -1), ("SELL", 1)])
def test_broker_cumulative_quantity_round_trip(tmp_path, side, sign):
    path = tmp_path / "cash.db"
    store = LiveSafetyStore(path)
    store.set_cash_baseline(5000, operator="fixture", reason="known baseline")
    identity = dict(execution_id="E", broker_order_id="O", symbol="ABC", side=side)
    first = store.record_cash_fill(**identity, quantity=4, price_inr=100, fees_inr=1)
    assert first["expected_cash_inr"] == 5000 + sign * 400 - 1
    store = LiveSafetyStore(path)
    for qty, price, fee in [(10, 101, 3), (10, 101, 3), (4, 100, 1)]:
        result = store.record_cash_fill(**identity, quantity=qty, price_inr=price, fees_inr=fee)
        assert result["expected_cash_inr"] == 5000 + sign * 1010 - 3
    assert not result["fill_recorded"]
    with pytest.raises(LiveStateError):
        store.record_cash_fill(**{**identity, "symbol": "XYZ"}, quantity=12, price_inr=101)
    with pytest.raises(ValueError):
        store.record_cash_fill(**identity, quantity=11, price_inr=float("nan"))


@pytest.mark.asyncio
async def test_incremental_recovery_after_partial_and_restart(tmp_path):
    class Broker:
        is_paper = False
        count = 0
        observed = 4

        async def place_order(self, **kw):
            self.count += 1
            return {"status": "EXCHANGE_PENDING", "order_id": "O"}

        async def get_order_status(self, order_id):
            return {"status": "complete" if self.observed == 10 else "open", "filled_quantity": self.observed,
                    "order_id": order_id, "average_price": 100}

        async def cancel_order(self, order_id):
            return False

    broker = Broker()
    store = LiveSafetyStore(tmp_path / "cash.db")
    store.set_cash_baseline(5000, operator="fixture", reason="verified baseline")
    agent = ExecutionAgent(broker, status_timeout_sec=0, state_store=store)
    result = await agent.execute_order(symbol="ABC", side="BUY", qty=10, price=100)
    assert result["status"] == "PARTIAL_PENDING"
    assert store.get_cash_ledger()["expected_cash_inr"] == 4600
    recovered = ExecutionAgent(broker, state_store=LiveSafetyStore(store.path))
    for qty, expected in [(3, 4600), (7, 4300), (10, 4000), (10, 4000)]:
        broker.observed = qty
        report = await recovered.reconcile_pending_orders()
        assert store.get_cash_ledger()["expected_cash_inr"] == expected
        assert report["unresolved"] == int(qty < 10)
    assert broker.count == 1


def quote(now):
    return {"symbol": "TCS", "ltp": 100, "timestamp": now.isoformat(),
            "best_bid": 99.9, "best_ask": 100.1, "bid_qty": 50, "ask_qty": 60}


@pytest.mark.parametrize("bad", [
    {"best_bid": 98, "best_ask": 102}, {"best_ask": 99}, {"bid_qty": 0},
    {"best_bid": float("nan")}, {"symbol": "OTHER"}, {"price_source": "previous_close"},
    {"timestamp": None}, {"ltp": float("inf")}, {"timestamp": "2026-01-01T00:00:00"},
])
def test_strict_trade_quote(bad):
    now = datetime.now(timezone.utc)
    assert checked_quote(quote(now), "TCS", max_age=60, book=True, now=now) == (100, 0)
    with pytest.raises(ValueError):
        checked_quote({**quote(now), **bad}, "TCS", max_age=60, book=True, now=now)


@pytest.mark.asyncio
async def test_feed_requires_fresh_exchange_data(monkeypatch):
    from services.ingestion import LiveFeed
    import fakeredis
    from services.providers import upstox_market_data as market
    monkeypatch.setattr("core.universe.is_nse_equity_session_open", lambda now: True)
    monkeypatch.setattr(market, "get_market_data_token", lambda: "fixture")
    now = datetime.now(timezone.utc)
    rows = {"TCS": quote(now)}

    async def batch(symbols):
        return rows

    monkeypatch.setattr(market, "get_live_quotes_batch", batch)
    feed = LiveFeed(redis_client=fakeredis.FakeRedis())
    await feed.poll_symbols(["TCS", "INFY"])
    assert feed.get_status()["feed_state"] == "partial"
    await feed.poll_symbols(["TCS"])
    assert feed.get_status()["fresh_market_data"] is True
    feed.oldest_valid_event = now - timedelta(seconds=200)
    assert not feed.get_status()["fresh_market_data"]
    for age in (200, -200):
        rows["TCS"] = quote(now - timedelta(seconds=age))
        assert await feed.poll_symbols(["TCS"]) == []
        assert feed.get_status()["feed_state"] == "stale_or_unavailable"


@pytest.mark.asyncio
async def test_paper_control_rejects_live_config_before_start(client, monkeypatch):
    from trading.bot_engine import engine
    monkeypatch.setattr("api.deps.get_settings", lambda: SimpleNamespace(live_trading_enabled=True))
    monkeypatch.setattr(engine, "start", lambda **kw: pytest.fail("engine started"))
    for path in ("bot/start", "bot/run-cycle", "agents/stock/start", "agents/stock/cycle"):
        result = await client.post("/api/v1/" + path, json={})
        assert result.status_code == 403


@pytest.mark.asyncio
async def test_live_adapter_rejects_direct_entry_without_readiness(tmp_path, monkeypatch):
    from trading import live_broker
    from trading.live_state import get_live_safety_store
    monkeypatch.setattr(live_broker, "get_settings", lambda: SimpleNamespace(
        live_trading_enabled=True, emergency_kill_switch_active=False))
    monkeypatch.setattr("intelligence.readiness.get_readiness_snapshot", lambda: {"live_capital_ready": "true"})
    monkeypatch.setattr(live_broker.httpx, "AsyncClient", lambda **kw: pytest.fail("Network attempted"))
    get_live_safety_store().set_cash_baseline(5000, operator="fixture", reason="verified baseline")
    broker = live_broker.LiveBroker.__new__(live_broker.LiveBroker)
    broker._upstox_access_token = "fixture"
    order = await broker.place_order("INFY", "BUY", 1, "MARKET", product="D")
    assert order["reason"] == "LIVE_CAPITAL_NOT_READY"
    tagged = await broker.place_order("INFY", "SELL", 1, "MARKET", product="D", tag="swing_15d_cnc_exit")
    assert tagged["reason"] == "LIVE_CAPITAL_NOT_READY"
    invalid = await broker.place_order("NSE_EQ|bogus", "BUY", 1, "MARKET", product="D")
    assert invalid["reason"] == "UNKNOWN_OR_UNTRADABLE_INSTRUMENT"


def test_market_neutral_rank_predictions_independent_of_later_dates():
    from intelligence.swing.models import LambdaRankCrossSectionalModel
    model = LambdaRankCrossSectionalModel()
    model.feature_cols = ["x"]
    model.ranker_ = SimpleNamespace(predict=lambda x: x[:, 0])
    model.score_scale_, model.score_offset_ = 1, 0
    rows = pd.DataFrame({"dt": [1, 1, 2, 2], "x": [1, 3, 100, 200]})
    np.testing.assert_allclose(model.predict(rows)[:2], model.predict(rows.iloc[:2]))


def test_missing_labels_excluded():
    from intelligence.swing.labels import compute_triple_barrier_labels
    rows = pd.DataFrame({"dt": pd.date_range("2025-01-01", periods=8), "symbol": "A",
                         "open": 100, "high": 101, "low": 99, "close": 100})
    result = compute_triple_barrier_labels(rows, horizon_sessions=3)
    assert result["tb_profitable_3d"].tail(3).isna().all()
    assert result["tb_profitable_3d"].head(5).eq(0).all()


def test_stress_must_match_candidate_and_expire():
    from intelligence.readiness import matching_stress_evidence
    now = datetime.now(timezone.utc)
    run = {"generated_at": now.isoformat(), "model_sha256": "abc", "run_id": "1", "data_through": "2026-11-27"}
    passed = {"stress_gate_passed": True}
    stress = {**run, **passed, "full_oos_1y_stress": passed, "blind_holdout_1y_stress": passed}
    assert matching_stress_evidence(run, stress, now=now)
    assert not matching_stress_evidence(run, {**stress, "run_id": "2"}, now=now)
    assert not matching_stress_evidence(run, stress, now=now + timedelta(days=8))
    assert not matching_stress_evidence(run, {**stress, "stress_gate_passed": "false"}, now=now)


@pytest.mark.parametrize("quantity", [True, 1.5, -1, float("nan"), float("inf"), None])
def test_cannot_round_up_invalid_orders(quantity):
    from trading.execution_agent import ExecutionAgent
    assert ExecutionAgent.plan_vwap_slices(quantity) == []


def test_only_previous_weekday_scores_can_drive_entries():
    from services.quote_validation import current_daily_score
    monday = datetime.fromisoformat("2026-12-21T09:20:00+05:30")
    assert current_daily_score("2026-12-18T00:00:00+05:30", now=monday)
    assert current_daily_score("2026-12-17T18:30:00Z", now=monday)
    for value in (None, "bad", "2026-12-18", "2026-12-17T00:00:00+05:30",
                  "2026-12-21T00:00:00+05:30", "2026-12-22T00:00:00+05:30"):
        assert not current_daily_score(value, now=monday)


def test_candle_archive_contains_no_private_fields(tmp_path):
    import json
    from zipfile import ZipFile
    from prepare_paper import CACHE, make_zip, clean_history
    row = {"timestamp": "2025-01-02T00:00:00+05:30", "open": 102, "high": 103,
           "low": 98, "close": 99, "volume": 1200, "account": "PRIVATE"}
    partial = {**row, "timestamp": "2025-01-03T00:00:00+05:30"}
    data = {"TCS": [row, partial], "NIFTY50": [row], "token": "PRIVATE"}
    now = datetime.fromisoformat("2025-01-03T14:00:00+05:30")
    archive = tmp_path / "out.zip"
    make_zip(clean_history(data, {"NIFTY50", "TCS"}, now), archive)
    with ZipFile(archive) as z:
        assert z.namelist() == [CACHE.name]
        blob = z.read(CACHE.name)
        assert b"PRIVATE" not in blob
        assert len(json.loads(blob)["TCS"]) == 1
    data["TCS"] = [row, {**row, "close": 100}]
    with pytest.raises(ValueError):
        clean_history(data, {"NIFTY50", "TCS"}, now)


@pytest.mark.asyncio
async def test_failed_market_refresh_never_retrains_on_old_cache(tmp_path, monkeypatch):
    from intelligence import swing_alpha, training_pipeline
    path = tmp_path / "cache.json"
    path.write_text('{"NIFTY50": []}')
    monkeypatch.setattr(swing_alpha, "DAILY_CACHE_PATH", path)

    async def no_token(**kwargs):
        return {"status": "skipped", "reason": "no_token", "updated_symbols": 0}

    monkeypatch.setattr(swing_alpha, "refresh_daily_cache_from_upstox", no_token)
    monkeypatch.setattr(swing_alpha, "train_and_evaluate_swing_alpha", lambda *a, **kw: pytest.fail("refit"))
    result = await training_pipeline.run_live_training_pipeline()
    assert result["status"] == "error"
    assert result["cache_refresh"]["reason"] == "no_token"


def test_simulator_rechecks_actual_ticket_after_whole_share_rounding():
    from intelligence.swing.backtest import _simulate_swing_portfolio_chronological
    from intelligence.swing_alpha import compute_swing_trade_cost_inr
    from core.experiment_config import swing_batch_limits
    batches, slots = swing_batch_limits(10, 15, 5)
    assert (batches, slots) == (3, 4)
    budget = 50000 * .5 / (batches * slots)
    nominal = compute_swing_trade_cost_inr(budget)["total_cost_pct"]
    actual = compute_swing_trade_cost_inr(1100.55)["total_cost_pct"]
    assert actual > nominal
    frame = pd.DataFrame({"dt": pd.date_range("2025-01-01", periods=4), "symbol": "TCS",
                          "open": 1100., "close": 1100., "high": 1105., "low": 1090.,
                          "pred_15d": (nominal + actual) / 2, "sector": "IT", "vol_20": 1.,
                          "mkt_above_sma200": 1., "mkt_vol_20": 12., "addv_20_inr": 1e9})
    result = _simulate_swing_portfolio_chronological(frame, entry_buffer_pct=0)
    assert result["trades"] == 0 and result["skipped_cost_hurdle"] == 1
    frame["pred_15d"] = actual + 1
    assert _simulate_swing_portfolio_chronological(frame, entry_buffer_pct=0)["trades"] == 1
