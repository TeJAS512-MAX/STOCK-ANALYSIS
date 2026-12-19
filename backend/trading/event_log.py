"""Append-only replayable event log (MongoDB runtime store with JSONL fallback)."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EVENT_LOG_JSONL_PATH = DATA_DIR / "event_log.jsonl"
_LOCK = threading.Lock()


def build_event(
    event_type: str,
    payload: dict[str, Any],
    *,
    symbol: str | None = None,
    source: str = "system",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Construct a canonical immutable event envelope for storage and replay."""
    return {
        "event_id": f"evt_{uuid.uuid4().hex[:12]}",
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).isoformat(),
        "event_type": str(event_type).upper(),
        "symbol": str(symbol).upper() if symbol else None,
        "source": str(source),
        "payload": dict(payload or {}),
    }


def record_event_sync(
    event_type: str,
    payload: dict[str, Any],
    *,
    symbol: str | None = None,
    source: str = "system",
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Persist an immutable event synchronously to the JSONL audit log."""
    event = build_event(event_type, payload, symbol=symbol, source=source)
    target = log_path or EVENT_LOG_JSONL_PATH
    if log_path is None and "PYTEST_CURRENT_TEST" in os.environ:
        return event
    with _LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
    return event


async def record_event(
    event_type: str,
    payload: dict[str, Any],
    *,
    symbol: str | None = None,
    source: str = "system",
    db: Any | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Persist an immutable event to MongoDB (single runtime DB) with JSONL fallback."""
    event = build_event(event_type, payload, symbol=symbol, source=source)
    stored_mongo = False
    if db is not None:
        try:
            await db["trading_events"].insert_one(dict(event))
            stored_mongo = True
        except Exception as exc:
            logger.debug("MongoDB event write failed; falling back to JSONL: %s", exc)
    elif "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from db.session import MongoDBManager
            from core.config import get_settings

            client = MongoDBManager.get_client()
            mongo_db = client[get_settings().mongodb_db_name]
            await mongo_db["trading_events"].insert_one(dict(event))
            stored_mongo = True
        except Exception:
            stored_mongo = False

    event["storage"] = "mongodb" if stored_mongo else "jsonl"
    if not stored_mongo and (log_path is not None or "PYTEST_CURRENT_TEST" not in os.environ):
        target = log_path or EVENT_LOG_JSONL_PATH
        with _LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, default=str) + "\n")
    return event


def replay_events(
    *,
    event_type: str | None = None,
    symbol: str | None = None,
    limit: int = 200,
    log_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Replay recorded events chronologically from local JSONL mirror for audit/debugging."""
    target = log_path or EVENT_LOG_JSONL_PATH
    if not target.is_file():
        return []
    out: list[dict[str, Any]] = []
    et_f = str(event_type).upper() if event_type else None
    sym_f = str(symbol).upper() if symbol else None
    try:
        with target.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if et_f and str(row.get("event_type") or "").upper() != et_f:
                    continue
                if sym_f and str(row.get("symbol") or "").upper() != sym_f:
                    continue
                out.append(row)
    except OSError:
        return []
    return out[-max(1, int(limit)):]
