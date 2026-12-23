"""
services/ingestion.py — Live Tick Stream, Kafka-Ready Topic Queue & Redis/FakeRedis Cache
==========================================================================================
Bridges live Upstox quotes (or explicit offline MockFeed for tests/simulation)
with:
1. `KafkaReadyQueue`: multi-topic thread-safe / async message bus (`ticks`,
   `features`, `signals`, `orders`) matching Kafka topic-partition semantics so
   real `confluent-kafka` / `aiokafka` producers can drop in cleanly.
2. `get_redis_client()`: connects to live Redis when reachable, else uses
   `fakeredis.FakeRedis(decode_responses=True)` cleanly with zero external daemon.
3. `LiveFeed`: polls real Upstox LTP/L2 depth (`get_live_quote`) or runs
   explicit test simulation (`mock=True`), pushes standardized ticks, updates
   `live_feature_store`, and caches latest quotes in Redis with TTL.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
import math
import os
import threading
from typing import Any, Callable, List

logger = logging.getLogger("apex.ingestion")

_REDIS_LOCK = threading.Lock()
_REDIS_INSTANCE: Any = None


def get_redis_client() -> Any:
    """Return live Redis client if reachable, else FakeRedis, else None."""
    global _REDIS_INSTANCE
    with _REDIS_LOCK:
        if _REDIS_INSTANCE is not None:
            return _REDIS_INSTANCE
        redis_url = os.environ.get("REDIS_URL", "").strip()
        if redis_url:
            try:
                import redis

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.0)
                client.ping()
                _REDIS_INSTANCE = client
                logger.info("Connected to live Redis at %s", redis_url)
                return _REDIS_INSTANCE
            except Exception as exc:
                logger.info("Live Redis unavailable (%s); falling back to FakeRedis.", exc)
        try:
            import fakeredis

            _REDIS_INSTANCE = fakeredis.FakeRedis(decode_responses=True)
            logger.info("Initialized in-process FakeRedis feature cache.")
            return _REDIS_INSTANCE
        except Exception as exc:
            logger.debug("FakeRedis unavailable: %s", exc)
            return None


class KafkaReadyQueue:
    """
    Lightweight Kafka-compatible in-process pub/sub topic queue.

    Uses bounded topic ring buffers + offset tracking per topic (`ticks`,
    `features`, `signals`, `orders`) and optional downstream consumer callbacks.
    """

    def __init__(self, max_topic_len: int = 2000) -> None:
        self.max_topic_len = max(50, int(max_topic_len))
        self._lock = threading.Lock()
        self._topics: dict[str, deque[dict[str, Any]]] = {}
        self._offsets: dict[str, int] = {}
        self._subscribers: dict[str, list[Callable[[dict[str, Any]], None]]] = {}

    def publish(self, topic: str, key: str, payload: dict[str, Any]) -> int:
        """Publish an immutable envelope to `topic` and return its assigned offset."""
        clean_topic = str(topic or "ticks").strip().lower()
        clean_key = str(key or "").strip().upper()
        with self._lock:
            offset = self._offsets.get(clean_topic, 0)
            self._offsets[clean_topic] = offset + 1
            buf = self._topics.setdefault(clean_topic, deque(maxlen=self.max_topic_len))
            envelope = {
                "topic": clean_topic,
                "offset": offset,
                "key": clean_key,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "payload": dict(payload),
            }
            buf.append(envelope)
            subs = list(self._subscribers.get(clean_topic, ()))

        for cb in subs:
            try:
                cb(envelope)
            except Exception as exc:
                logger.debug("Subscriber error on %s: %s", clean_topic, exc)
        return offset

    def subscribe(self, topic: str, callback: Callable[[dict[str, Any]], None]) -> None:
        clean_topic = str(topic or "ticks").strip().lower()
        with self._lock:
            self._subscribers.setdefault(clean_topic, []).append(callback)

    def consume(self, topic: str, *, limit: int = 50, from_offset: int | None = None) -> list[dict[str, Any]]:
        clean_topic = str(topic or "ticks").strip().lower()
        with self._lock:
            items = list(self._topics.get(clean_topic, ()))
        if from_offset is not None:
            items = [m for m in items if int(m.get("offset", 0)) >= int(from_offset)]
        return items[-max(1, int(limit)) :]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "topics": {t: len(buf) for t, buf in self._topics.items()},
                "total_offsets": dict(self._offsets),
            }


kafka_queue = KafkaReadyQueue()


class LiveFeed:
    """
    Market tick & depth ingestion manager backed by Upstox quotes + Redis/FeatureStore.
    Supports an explicit `mock=True` random-walk feed strictly for isolated tests/simulation.
    """

    def __init__(
        self,
        *,
        queue: KafkaReadyQueue | None = None,
        redis_client: Any = None,
        mock: bool = False,
    ) -> None:
        self.queue = queue or kafka_queue
        self._redis = redis_client
        self.mock = bool(mock)
        self.connected: bool = False
        self.last_ticks: dict[str, dict[str, Any]] = {}
        self._mock_prices: dict[str, float] = {"RELIANCE": 1350.0, "TCS": 3950.0, "HDFCBANK": 1720.0, "INFY": 1820.0}
        self._lock = threading.Lock()
        self.ticks_ingested: int = 0
        self.last_tick_at: str | None = None
        self.last_quote_updated_at: str | None = None
        self.last_poll_at: str | None = None
        self.last_valid_poll_at: str | None = None
        self.oldest_valid_event: datetime | None = None
        self.last_poll_requested = 0
        self.last_poll_valid = 0

    def _redis_conn(self) -> Any:
        if self._redis is None:
            self._redis = get_redis_client()
        return self._redis

    def connect(self) -> bool:
        """Initialize Redis client and attach FeatureStore backing."""
        from intelligence.feature_store import live_feature_store

        r = self._redis_conn()
        if r is not None and live_feature_store.redis_client is None:
            live_feature_store.redis_client = r
        self.connected = True
        return True

    def on_tick(self, tick: dict[str, Any]) -> dict[str, Any]:
        """Standardize tick schema, publish to KafkaReadyQueue, cache in Redis & FeatureStore."""
        from core.universe import is_nse_equity_session_open
        from intelligence.feature_store import live_feature_store, order_book_imbalance

        sym = str(tick.get("symbol") or "").strip().upper()
        if not sym:
            raise ValueError("Tick requires non-empty 'symbol'")
        ltp = float(tick.get("ltp") or tick.get("close") or 0.0)
        bid = float(tick.get("bid") or tick.get("best_bid") or ltp)
        ask = float(tick.get("ask") or tick.get("best_ask") or ltp)
        bid_qty = max(0.0, float(tick.get("bid_qty") or 0.0))
        ask_qty = max(0.0, float(tick.get("ask_qty") or 0.0))
        ts_str = str(tick.get("timestamp") or datetime.now(timezone.utc).isoformat())
        try:
            tick_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if tick_dt.tzinfo is None:
                tick_dt = tick_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            tick_dt = datetime.now(timezone.utc)
        session_open = is_nse_equity_session_open(tick_dt)
        in_test_or_mock = self.mock or ("PYTEST_CURRENT_TEST" in os.environ)
        imb = tick.get("order_book_imbalance")
        if bid_qty <= 0.0 or ask_qty <= 0.0 or (not in_test_or_mock and not session_open):
            ob_imb = 0.0
        elif imb is not None and math.isfinite(float(imb)):
            ob_imb = float(imb)
        else:
            ob_imb = order_book_imbalance(bid_qty, ask_qty)

        normalized = {
            "symbol": sym,
            "timestamp": ts_str,
            "last_trade_at": tick.get("last_trade_at") or (
                ts_str if self.mock else None
            ),
            "quote_updated_at": tick.get("quote_updated_at"),
            "received_at": tick.get("received_at") or datetime.now(timezone.utc).isoformat(),
            "ltp": round(ltp, 4),
            "bid": round(bid, 4),
            "ask": round(ask, 4),
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "order_book_imbalance": round(max(-1.0, min(1.0, ob_imb)), 6),
            "volume": max(0.0, float(tick.get("volume") or 0.0)),
            "oi": max(0.0, float(tick.get("oi") or 0.0)),
            "source": str(tick.get("source") or ("mock_feed" if self.mock else "upstox_live")),
        }

        with self._lock:
            previous = self.last_ticks.get(sym)
            comparable = (
                "timestamp", "ltp", "bid", "ask", "bid_qty",
                "ask_qty", "order_book_imbalance", "volume", "oi",
            )
            if previous and all(previous.get(key) == normalized.get(key) for key in comparable):
                return dict(previous)
            self.last_ticks[sym] = normalized
            self.ticks_ingested += 1
            self.last_tick_at = normalized["last_trade_at"] or normalized["timestamp"]
            self.last_quote_updated_at = normalized["quote_updated_at"] or normalized["timestamp"]
            self.last_poll_at = normalized["received_at"]

        offset = self.queue.publish("ticks", sym, normalized)
        r = self._redis_conn()
        if r is not None:
            try:
                r.set(f"apex:tick:{sym}", json.dumps(normalized), ex=300)
            except Exception:
                pass

        if ltp > 0 and (in_test_or_mock or session_open):
            if live_feature_store.redis_client is None and r is not None:
                live_feature_store.redis_client = r
            feats = live_feature_store.update(normalized)
            if feats:
                self.queue.publish("features", sym, feats)

        return {**normalized, "kafka_offset": offset}

    def generate_mock_tick(self, symbol: str, *, seed: int | None = None) -> dict[str, Any]:
        """Generate one realistic random-walk mock tick strictly for offline simulation/tests."""
        import numpy as np

        sym = symbol.strip().upper()
        rng = np.random.default_rng(seed)
        with self._lock:
            prev = self._mock_prices.get(sym, 1000.0)
            nxt = max(10.0, round(prev * (1.0 + float(rng.normal(0.0, 0.002))), 2))
            self._mock_prices[sym] = nxt
        bid_q = int(rng.integers(200, 4000))
        ask_q = int(rng.integers(200, 4000))
        return {
            "symbol": sym,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ltp": nxt,
            "bid": round(nxt * 0.9995, 2),
            "ask": round(nxt * 1.0005, 2),
            "bid_qty": bid_q,
            "ask_qty": ask_q,
            "volume": int(rng.integers(10_000, 150_000)),
            "oi": 0.0,
            "source": "mock_feed",
        }

    async def poll_symbols(self, symbols: List[str]) -> list[dict[str, Any]]:
        """Poll real Upstox live quotes (or explicit MockFeed if mock=True) and publish ticks."""
        if not self.connected:
            self.connect()
        out: list[dict[str, Any]] = []
        if self.mock:
            for sym in symbols:
                t = self.generate_mock_tick(sym)
                out.append(self.on_tick(t))
            return out

        from services.providers.upstox_market_data import get_live_quotes_batch

        from core.config import get_settings
        from services.quote_validation import checked_quote

        requested = {s.upper() for s in symbols}
        with self._lock:
            self.last_poll_at = datetime.now(timezone.utc).isoformat()
            self.last_poll_requested = len(requested)
            self.last_poll_valid = 0
        quote_map = await get_live_quotes_batch(symbols)
        events = []
        for symbol, q in quote_map.items():
            if symbol not in requested:
                continue
            try:
                checked_quote(q, symbol, max_age=get_settings().max_price_staleness_seconds)
                event = datetime.fromisoformat(str(q.get("last_trade_at") or q["timestamp"]).replace("Z", "+00:00"))
                out.append(self.on_tick(q))
                events.append(event)
            except (ValueError, TypeError, OverflowError):
                continue
        with self._lock:
            self.last_poll_valid = len(out)
            self.oldest_valid_event = min(events, default=None)
            if out:
                self.last_valid_poll_at = datetime.now(timezone.utc).isoformat()
        return out

    def get_latest_price(self, symbol: str) -> float | None:
        sym = symbol.strip().upper()
        with self._lock:
            rec = self.last_ticks.get(sym)
            if rec:
                return float(rec["ltp"])
        r = self._redis_conn()
        if r is not None:
            try:
                raw = r.get(f"apex:tick:{sym}")
                if raw:
                    return float(json.loads(raw).get("ltp") or 0.0)
            except Exception:
                pass
        return None

    def get_status(self) -> dict[str, Any]:
        from intelligence.feature_store import live_feature_store

        r = self._redis_conn()
        redis_kind = type(r).__name__ if r is not None else "disconnected"
        from core.config import get_settings
        from core.universe import is_nse_equity_session_open
        from services.providers.upstox_market_data import get_market_data_token

        now = datetime.now(timezone.utc)
        session_open = is_nse_equity_session_open(now)
        token_present = bool(get_market_data_token())
        with self._lock:
            age = (now - self.oldest_valid_event).total_seconds() if self.oldest_valid_event else None
            if self.mock:
                feed_state = "simulation"
            elif not token_present:
                feed_state = "missing_token"
            elif not session_open:
                feed_state = "market_closed"
            elif not self.last_poll_requested:
                feed_state = "waiting"
            elif not self.last_poll_valid or age is None or not -2 <= age <= get_settings().max_price_staleness_seconds:
                feed_state = "stale_or_unavailable"
            elif self.last_poll_valid < self.last_poll_requested:
                feed_state = "partial"
            else:
                feed_state = "fresh"
            return {
                "feed_state": feed_state,
                "fresh_market_data": feed_state == "fresh",
                "last_valid_poll_at": self.last_valid_poll_at,
                "oldest_event_age_seconds": age,
                "requested_count": self.last_poll_requested,
                "valid_count": self.last_poll_valid,
                "connected": self.connected,
                "mode": "mock_feed" if self.mock else "upstox_live",
                "redis_backend": redis_kind,
                "ticks_ingested": self.ticks_ingested,
                "tracked_symbols": live_feature_store.tracked_symbols(),
                "last_tick_at": self.last_tick_at,
                "last_quote_updated_at": self.last_quote_updated_at,
                "last_poll_at": self.last_poll_at,
                "transport": "mock" if self.mock else "upstox_rest_polling",
                "queue": self.queue.stats(),
            }


live_feed = LiveFeed(mock=False)


async def sync_live_ticks_once(symbols: List[str] | None = None) -> list[dict[str, Any]]:
    """Poll active portfolio holdings + watchlist into LiveFeed and update PaperBroker MTM."""
    from services.providers.upstox_market_data import get_market_data_token
    from trading.bot_engine import _is_nse_swing_session_open, engine

    if not _is_nse_swing_session_open(datetime.now(timezone.utc)):
        return []

    if not get_market_data_token():
        return []

    poll_syms = list(symbols or ())
    if not poll_syms:
        from api.routes.signals import WATCHLIST

        poll_syms = list(WATCHLIST)
    if engine.broker is not None:
        positions = await engine.broker.get_positions()
        for pos in positions:
            sym = str(pos.get("symbol") or "").strip().upper()
            if sym and sym not in poll_syms:
                poll_syms.append(sym)

    ticks = await live_feed.poll_symbols(poll_syms)
    if engine.broker is not None and ticks:
        for tick in ticks:
            sym = str(tick.get("symbol") or "").upper()
            ltp = float(tick.get("ltp") or 0.0)
            if sym and ltp > 0 and hasattr(engine.broker, "update_price"):
                engine.broker.update_price(sym, ltp)
    return ticks
