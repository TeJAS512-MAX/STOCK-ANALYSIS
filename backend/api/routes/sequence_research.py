"""Read-only paper research. A failed research refresh cannot affect order execution."""
import asyncio
import json
import logging
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends

from api.deps import require_api_access

router = APIRouter(dependencies=[Depends(require_api_access("read:signals"))])
data = Path(__file__).resolve().parents[2] / "data"
cache = data / "neural_review.json"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def read_snapshot(revision):
    return json.loads(cache.read_text(encoding="utf8"))


def result(key):
    from trading.bot_engine import engine
    if engine.broker is not None and not getattr(engine.broker, "is_paper", False):
        return {"status": "paper_only"}
    try:
        return read_snapshot(cache.stat().st_mtime_ns)[key]
    except (OSError, KeyError, ValueError):
        return {"status": "waiting_for_scan"}


@router.get("/paper-comparison")
def comparison():
    return result("comparison")


@router.get("/sequence-study")
def sequence_study():
    return result("study")


def refresh():
    from intelligence.neural_review import build
    from datetime import datetime, time
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    if cache.exists():
        cached = read_snapshot(cache.stat().st_mtime_ns)
        stamp = datetime.fromisoformat(cached["generated"])
        if (stamp.date() == now.date() and (now.time() < time(15, 30) or stamp.time() >= time(15, 30))
                and all((data / path).stat().st_mtime <= cache.stat().st_mtime for path in
                        ("historical_candles_upstox_daily.json", "paper_sequence.pt", "paper_multihorizon.joblib"))):
            return
    build()
    read_snapshot.cache_clear()


async def refresh_worker():
    from trading.bot_engine import engine
    while True:
        await asyncio.sleep(300)
        if getattr(engine.broker, "is_paper", False):
            try:
                await asyncio.to_thread(refresh)
            except Exception:
                logger.exception("Keeping the last dated paper research snapshot")

