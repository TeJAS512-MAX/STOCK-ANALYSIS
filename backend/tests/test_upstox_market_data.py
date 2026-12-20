from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from api.routes.token import token_status
from services.providers import upstox_market_data as mod


@pytest.mark.asyncio
async def test_token_status_keeps_analytics_and_trading_credentials_separate(monkeypatch):
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "a" * 60)
    monkeypatch.delenv("UPSTOX_ACCESS_TOKEN", raising=False)

    status = await token_status()

    assert status["analytics_token_set"] is True
    assert status["market_data_token_set"] is True
    assert status["token_set"] is False


def test_normalized_live_quote_uses_upstream_trade_and_update_times():
    trade_at = datetime.now(timezone.utc).replace(microsecond=0)
    updated_at = trade_at + timedelta(seconds=1)
    quote = mod._normalize_upstox_quote(
        "TCS",
        mod.INSTRUMENT_KEYS["TCS"],
        {
            "last_price": 3500.0,
            "last_trade_time": str(int(trade_at.timestamp() * 1000)),
            "timestamp": updated_at.isoformat(),
        },
    )

    assert quote["timestamp"] == trade_at.isoformat()
    assert quote["last_trade_at"] == trade_at.isoformat()
    assert quote["quote_updated_at"] == updated_at.isoformat()
    assert quote["received_at"] != quote["timestamp"]


def test_market_data_headers_prefer_analytics_token(monkeypatch):
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics-token")
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "daily-token")

    assert mod._get_headers()["Authorization"] == "Bearer analytics-token"


def test_market_data_headers_fall_back_to_daily_token(monkeypatch):
    monkeypatch.delenv("UPSTOX_ANALYTICS_TOKEN", raising=False)
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "daily-token")

    assert mod._get_headers()["Authorization"] == "Bearer daily-token"


@pytest.mark.asyncio
async def test_compute_features_uses_latest_candle(monkeypatch):
    """Regression test: compute_features must always use the latest candle index."""
    candles = []
    base = 100.0
    for i in range(25):
        candles.append(
            {
                "timestamp": f"2026-09-26T09:{i:02d}:00+00:00",
                "open": base + i,
                "high": base + i + 3,
                "low": base + i - 2,
                "close": base + i + 1,
                "volume": 1000 + i * 10,
            }
        )

    async def fake_get_candles(symbol: str, interval: str = "5m", days_back: int = 5):
        assert symbol == "RELIANCE"
        assert interval == "5m"
        assert days_back == 5
        return candles

    monkeypatch.setattr(mod, "get_candles", fake_get_candles)

    result = await mod.compute_features("RELIANCE", interval="5m")

    assert result["symbol"] == "RELIANCE"
    assert result["candle_count"] == 25
    assert result["timestamp"] == candles[-1]["timestamp"]
    assert "ltp" in result
    assert "rsi" in result
    assert "frac_diff" in result
    assert mod.INSTRUMENT_KEYS["BAJFINANCE"] == "NSE_EQ|INE296A01032"


@pytest.mark.asyncio
async def test_daily_candle_requests_respect_upstox_one_year_limit(monkeypatch):
    requested_urls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"candles": []}}

    class Client:
        async def get(self, url, headers):
            assert headers == {}
            requested_urls.append(url)
            return Response()

    @asynccontextmanager
    async def client_factory(timeout):
        assert timeout == 10.0
        yield Client()

    monkeypatch.setattr(mod, "_get_headers", lambda: {})
    monkeypatch.setattr(mod.httpx, "AsyncClient", client_factory)

    await mod.get_candles("RELIANCE", interval="1D", days_back=3000)

    parts = requested_urls[0].split("/")
    to_date = datetime.strptime(parts[-2], "%Y-%m-%d").date()
    from_date = datetime.strptime(parts[-1], "%Y-%m-%d").date()
    assert to_date - from_date == timedelta(days=365)


@pytest.mark.asyncio
async def test_get_candles_resolves_nifty50_market_context_key(monkeypatch):
    requested_urls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"candles": [["2026-11-27T15:00:00+05:30", 24000, 24050, 23980, 24020, 100]]}}

    class Client:
        async def get(self, url, headers):
            requested_urls.append(url)
            return Response()

    @asynccontextmanager
    async def client_factory(timeout):
        yield Client()

    monkeypatch.setattr(mod, "_get_headers", lambda: {})
    monkeypatch.setattr(mod.httpx, "AsyncClient", client_factory)

    candles = await mod.get_candles("NIFTY50", interval="30m", days_back=5)
    assert len(candles) == 1
    assert "NSE_INDEX|Nifty 50" in requested_urls[0]


@pytest.mark.asyncio
async def test_exchange_instrument_keys_and_macd_bollinger_features(monkeypatch):
    import math

    nse_key = mod.get_exchange_instrument_key("RELIANCE", "NSE")
    bse_key = mod.get_exchange_instrument_key("RELIANCE", "BSE")
    idx_key = mod.get_exchange_instrument_key("NIFTY50", "NSE")
    assert nse_key.startswith("NSE_EQ|")
    assert bse_key == nse_key.replace("NSE_EQ|", "BSE_EQ|", 1)
    assert idx_key == "NSE_INDEX|Nifty 50"

    base = datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    candles = []
    for i in range(45):
        close = 100.0 + i * 0.8 + (0.6 if i % 2 == 0 else -0.3)
        candles.append({
            "timestamp": (base + timedelta(days=i)).isoformat(),
            "open": close - 0.5,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": 10000.0 + i * 250.0,
        })

    async def fake_candles(symbol, interval="5m", days_back=10):
        return candles

    monkeypatch.setattr(mod, "get_candles", fake_candles)
    feats = await mod.compute_features("RELIANCE", interval="5m")
    assert feats["bb_upper"] > feats["bb_lower"] > 0.0
    assert feats["bb_width"] > 0.0
    for key in ("macd", "macd_signal", "macd_hist", "bb_upper", "bb_lower", "bb_pct_b", "bb_width"):
        assert math.isfinite(float(feats[key]))
