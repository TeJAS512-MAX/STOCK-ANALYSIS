"""Real-time market news feed backed by live RSS ingestion + EventRadar store."""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from fastapi import APIRouter, Query

router = APIRouter()
EVENTS_PATH = Path(__file__).parents[2] / "data" / "events_db.json"
_NEWS_REFRESH_LOCK = asyncio.Lock()
_LAST_NEWS_REFRESH_MONOTONIC = float("-inf")
_NEWS_STALE_SECONDS = 900.0


def _read_real_events() -> list[dict]:
    try:
        raw = json.loads(EVENTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [
        event
        for event in raw
        if isinstance(event, dict) and event.get("headline") and not event.get("is_simulated", False)
    ]


def _events_are_stale(events: list[dict]) -> bool:
    if not events:
        return True
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_NEWS_STALE_SECONDS)
    for event in events:
        ts_raw = str(event.get("retrieved_at") or event.get("published_at") or "").strip()
        if not ts_raw:
            continue
        try:
            dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt >= cutoff:
                return False
        except ValueError:
            continue
    return True


@router.get("", summary="List recent market news")
async def list_news(limit: int = Query(default=10, ge=1, le=100)):
    """Return recent persisted public-news events, auto-refreshing live RSS feeds when stale."""
    global _LAST_NEWS_REFRESH_MONOTONIC

    events = _read_real_events()
    if "PYTEST_CURRENT_TEST" not in os.environ and _events_are_stale(events):
        now_m = monotonic()
        if (now_m - _LAST_NEWS_REFRESH_MONOTONIC) > 180.0:
            async with _NEWS_REFRESH_LOCK:
                if (monotonic() - _LAST_NEWS_REFRESH_MONOTONIC) > 180.0:
                    _LAST_NEWS_REFRESH_MONOTONIC = monotonic()
                    try:
                        from intelligence.rss_ingester import ingest_public_news

                        await asyncio.wait_for(ingest_public_news(), timeout=8.0)
                    except Exception:
                        pass
            events = _read_real_events()

    events = sorted(
        events,
        key=lambda event: str(event.get("published_at") or ""),
        reverse=True,
    )
    items = [
        {
            "id": event.get("event_id"),
            "symbol": event.get("symbol"),
            "headline": event.get("headline"),
            "publisher": event.get("source", "Unknown"),
            "published_at": event.get("published_at"),
            "event_type": event.get("event_type", "UNKNOWN"),
            "verification_status": event.get("status", "UNVERIFIED"),
            "information_type": event.get("source_type", "PUBLIC_NEWS"),
            "credibility_score": event.get("credibility", 0.0),
            "sentiment_label": event.get("sentiment_label", "UNKNOWN"),
            "impact_score": event.get("impact_score", 0.0),
        }
        for event in events[:limit]
    ]
    return {"items": items, "count": len(items)}
