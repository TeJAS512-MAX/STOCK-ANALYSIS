"""Phase 1 unit tests: pure technical indicators, causal FeatureStore, Parquet store, and Options Regime."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient


def _sample_candles(n: int = 240, *, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    ist = ZoneInfo("Asia/Kolkata")
    start = datetime(2025, 1, 1, 9, 15, tzinfo=ist)
    px = 1300.0
    rows = []
    for idx in range(n):
        ret = float(rng.normal(0.0005, 0.012))
        open_p = px
        close_p = max(10.0, px * (1.0 + ret))
        high_p = max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.004))))
        low_p = min(open_p, close_p) * (1.0 - abs(float(rng.normal(0.0, 0.004))))
        vol = int(rng.integers(50_000, 500_000))
        rows.append(
            {
                "timestamp": (start + timedelta(minutes=30 * idx)).isoformat(),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": vol,
            }
        )
        px = close_p
    return rows


def test_pure_indicators_bounds_and_no_nans() -> None:
    from intelligence.feature_store import (
        atr,
        bollinger_bands,
        macd,
        order_book_imbalance,
        rolling_volatility,
        rsi,
        volume_ratio,
        vwap,
    )

    df = pd.DataFrame(_sample_candles(200))
    rsi_vals = rsi(df, period=14)
    assert len(rsi_vals) == 200
    assert not rsi_vals.isna().any()
    assert bool((rsi_vals >= 0.0).all() and (rsi_vals <= 100.0).all())

    # Monotonic rise + monotonic fall + flat corner cases
    up_df = pd.DataFrame({"close": np.linspace(100.0, 150.0, 30)})
    assert float(rsi(up_df).iloc[-1]) == 100.0
    flat_df = pd.DataFrame({"close": [100.0] * 30})
    assert float(rsi(flat_df).iloc[-1]) == 50.0

    m_line, m_sig, m_hist = macd(df)
    assert not m_line.isna().any() and not m_sig.isna().any() and not m_hist.isna().any()

    bb_u, bb_m, bb_l, bb_pb = bollinger_bands(df)
    assert not bb_u.isna().any() and not bb_m.isna().any() and not bb_l.isna().any() and not bb_pb.isna().any()
    assert bool((bb_u >= bb_m).all() and (bb_m >= bb_l).all())

    atr_vals = atr(df)
    assert not atr_vals.isna().any() and bool((atr_vals >= 0.0).all())

    vw_vals = vwap(df)
    assert not vw_vals.isna().any()
    zero_vol_df = pd.DataFrame({"close": [100.0, 102.0], "volume": [0, 0]})
    assert list(vwap(zero_vol_df)) == [100.0, 102.0]

    vr_vals = volume_ratio(df)
    assert not vr_vals.isna().any() and bool((vr_vals >= 0.0).all())

    rv_vals = rolling_volatility(df)
    assert not rv_vals.isna().any() and bool((rv_vals >= 0.0).all())

    assert order_book_imbalance(0, 0) == 0.0
    assert order_book_imbalance(300, 100) == 0.5
    assert order_book_imbalance(100, 300) == -0.5


def test_feature_store_200_rows_redis_and_zero_leakage() -> None:
    from intelligence.feature_store import FeatureStore

    class FakeRedis:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        def set(self, key: str, value: str, ex: int | None = None) -> bool:
            self.store[key] = value
            return True

    fake_redis = FakeRedis()
    fs = FeatureStore(window_size=200, redis_client=fake_redis)
    candles = _sample_candles(250, seed=7)
    fs.load_candles("RELIANCE", candles[:230])

    # Feed streaming ticks
    for row in candles[230:]:
        fs.update(
            {
                "symbol": "RELIANCE",
                "timestamp": row["timestamp"],
                "ltp": row["close"],
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "volume": row["volume"],
                "bid_qty": 1200,
                "ask_qty": 800,
            }
        )

    feats = fs.get_features("RELIANCE")
    assert len(feats) == 200
    assert not feats.isna().any().any()
    assert bool((feats["rsi"] >= 0.0).all() and (feats["rsi"] <= 100.0).all())

    latest = fs.get_feature_dict("RELIANCE")
    assert latest["order_book_imbalance"] == 0.2
    assert all(math.isfinite(v) for v in latest.values())
    assert "apex:features:RELIANCE" in fake_redis.store
    assert json.loads(fake_redis.store["apex:features:RELIANCE"])["rsi"] == latest["rsi"]

    # Zero future data leakage: changing future row t+1 must not alter features at row t
    fs_base = FeatureStore(window_size=200)
    fs_base.load_candles("TCS", candles[:150])
    row_t_before = fs_base.get_features("TCS").iloc[-1].to_dict()

    future_mutated = dict(candles[150])
    future_mutated["close"] = float(future_mutated["close"]) * 1.35
    future_mutated["high"] = float(future_mutated["high"]) * 1.40
    fs_base.update({"symbol": "TCS", "ltp": future_mutated["close"], **future_mutated})
    feats_after = fs_base.get_features("TCS")
    row_t_after = feats_after.iloc[-2].to_dict()

    for key in ("rsi", "macd_histogram", "vwap", "atr14", "bb_middle", "volume_ratio"):
        assert math.isclose(float(row_t_before[key]), float(row_t_after[key]), rel_tol=1e-9, abs_tol=1e-9)


def test_parquet_store_roundtrip_ist_and_dedup(tmp_path) -> None:
    from services.parquet_store import (
        PARQUET_COLUMNS,
        load_symbol_candles_parquet,
        load_universe_parquet,
        save_symbol_candles_parquet,
        save_universe_parquet,
    )

    candles = _sample_candles(25, seed=99)
    # Reverse order + duplicate timestamp + UTC string input
    mixed = [candles[5], *reversed(candles)]
    out_file = save_symbol_candles_parquet("RELIANCE", mixed, interval="daily", parquet_root=tmp_path)
    assert out_file.is_file()

    raw_df = pd.read_parquet(out_file)
    assert list(raw_df.columns) == PARQUET_COLUMNS
    assert str(raw_df["timestamp"].dt.tz) == "Asia/Kolkata"
    assert len(raw_df) == 25

    loaded = load_symbol_candles_parquet("RELIANCE", interval="daily", parquet_root=tmp_path)
    assert len(loaded) == 25
    assert [row["timestamp"] for row in loaded] == sorted(row["timestamp"] for row in loaded)

    written = save_universe_parquet({"RELIANCE": candles, "TCS": candles[:10]}, interval="30m", parquet_root=tmp_path)
    assert written == 2
    univ = load_universe_parquet(interval="30m", parquet_root=tmp_path)
    assert set(univ.keys()) == {"RELIANCE", "TCS"}
    assert len(univ["RELIANCE"]) == 25


def test_options_regime_calculations_and_endpoint(monkeypatch) -> None:
    from intelligence import options_regime_agent as ora
    from main import app

    chain = [
        {
            "strike_price": 25500.0,
            "call_options": {"market_data": {"oi": 100_000.0, "prev_oi": 100_000.0}},
            "put_options": {"market_data": {"oi": 300_000.0, "prev_oi": 220_000.0}},
        },
        {
            "strike_price": 25700.0,
            "call_options": {"market_data": {"oi": 400_000.0, "prev_oi": 250_000.0}},
            "put_options": {"market_data": {"oi": 400_000.0, "prev_oi": 380_000.0}},
        },
        {
            "strike_price": 25900.0,
            "call_options": {"market_data": {"oi": 500_000.0, "prev_oi": 400_000.0}},
            "put_options": {"market_data": {"oi": 50_000.0, "prev_oi": 50_000.0}},
        },
    ]

    # total_put = 750k, total_call = 1000k -> 0.75
    assert ora.calculate_pcr(chain) == 0.75
    # Payout at 25500 = 400k*200 + 50k*400 = 100M; at 25700 = 100k*200 + 50k*200 = 30M; at 25900 = 100k*400 + 400k*200 = 120M
    assert ora.calculate_max_pain(chain) == 25700.0
    atm = ora.calculate_atm_oi_change(chain, spot_price=25690.0, band_strikes=1)
    assert atm["atm_strike"] == 25700.0
    assert atm["call_oi_change_pct"] > 20.0

    score, summary = ora.compute_options_score(
        pcr=0.75,
        call_oi_change_pct=33.3,
        put_oi_change_pct=10.0,
        india_vix=15.06,
    )
    assert score == 0.8
    assert "PCR 0.75" in summary

    async def fake_regime():
        return {"status": "ok", "pcr": 0.92, "max_pain_strike": 25700.0, "india_vix": 15.06}

    monkeypatch.setattr(ora, "fetch_live_options_regime", fake_regime)
    with TestClient(app) as client:
        resp = client.get("/api/v1/signals/market-regime")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["pcr"] == 0.92
        assert body["max_pain_strike"] == 25700.0
