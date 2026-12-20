"""Run a short, paper-only Upstox feed check during the NSE open.

The monitor never enables live trading. It probes one live quote and runs a
small number of the normal paper strategy cycles, recording redacted summaries
and engine warnings/errors as JSON Lines under ``backend/logs``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, time as local_time, timezone
from pathlib import Path
from typing import Any


BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(BACKEND_DIR)

# Set this before importing application settings; .env values cannot override
# a process environment value, so this monitor is guaranteed to use PaperBroker.
os.environ["LIVE_TRADING_ENABLED"] = "false"

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT_DIR / ".env", override=False)


def _write_line(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, ensure_ascii=True, default=str, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


async def _run(cycles: int, interval_seconds: float) -> int:
    from core.config import get_settings
    from trading.bot_engine import engine
    from trading.live_state import emergency_kill_switch_is_active
    from services.providers.upstox_market_data import get_live_quote

    log_path = BACKEND_DIR / "logs" / f"paper_open_monitor_{datetime.now().date().isoformat()}.jsonl"
    settings = get_settings()
    local_now = datetime.now().astimezone()
    if local_now.weekday() >= 5 or not (local_time(9, 15) <= local_now.time().replace(tzinfo=None) <= local_time(15, 30)):
        _write_line(log_path, {
            "status": "aborted",
            "reason": "outside_local_nse_session",
            "local_time": local_now.isoformat(),
        })
        return 2
    if settings.live_trading_enabled:
        _write_line(log_path, {"status": "aborted", "reason": "live_trading_enabled_not_false"})
        return 2
    if not (os.environ.get("UPSTOX_ANALYTICS_TOKEN", "").strip() or os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()):
        _write_line(log_path, {"status": "aborted", "reason": "no_upstox_market_data_token_configured"})
        return 2
    if emergency_kill_switch_is_active():
        _write_line(log_path, {"status": "aborted", "reason": "emergency_kill_switch_active_or_safety_store_unavailable"})
        return 2

    _write_line(log_path, {
        "status": "started",
        "mode": "paper",
        "live_trading_enabled": settings.live_trading_enabled,
        "cycles_requested": cycles,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "log_path": str(log_path),
    })

    feed_probe: dict[str, Any]
    try:
        quote = await asyncio.wait_for(get_live_quote("RELIANCE"), timeout=15.0)
        feed_probe = {
            "symbol": "RELIANCE",
            "ltp": quote.get("ltp"),
            "source": quote.get("source"),
            "timestamp": quote.get("timestamp"),
            "status": "quote_received" if float(quote.get("ltp") or 0.0) > 0 else "quote_missing",
        }
    except Exception as exc:
        feed_probe = {"symbol": "RELIANCE", "status": "error", "error": str(exc)}
    _write_line(log_path, {"event": "real_feed_probe", "at": datetime.now(timezone.utc).isoformat(), **feed_probe})

    had_cycle_error = False
    cycles_completed = 0
    for index in range(cycles):
        log_start = len(engine.logs)
        try:
            result = await asyncio.wait_for(
                engine.run_single_cycle(auto_strategy="swing_cnc"),
                timeout=240.0,
            )
            cycles_completed += 1
            cycle_logs = engine.logs[log_start:]
            _write_line(log_path, {
                "event": "paper_cycle",
                "cycle_index": index + 1,
                "at": datetime.now(timezone.utc).isoformat(),
                "cycle": result.get("cycle"),
                "auto_strategy": result.get("auto_strategy"),
                "quotes_refreshed": result.get("quotes_refreshed"),
                "skipped_reason": (result.get("swing_summary") or {}).get("skipped_reason"),
                "swing_summary": result.get("swing_summary") or {},
                "engine_logs": [row for row in cycle_logs if row.get("level") in {"WARN", "ERROR"}],
            })
        except Exception as exc:
            had_cycle_error = True
            _write_line(log_path, {
                "event": "paper_cycle_error",
                "cycle_index": index + 1,
                "at": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
            })
        if index + 1 < cycles:
            await asyncio.sleep(interval_seconds)

    feed_ok = feed_probe.get("status") == "quote_received"
    status = "completed" if feed_ok and not had_cycle_error else "completed_with_issues"
    _write_line(log_path, {
        "status": status,
        "mode": "paper",
        "live_trading_enabled": False,
        "cycles_completed": cycles_completed,
        "feed_probe_ok": feed_ok,
        "cycle_error": had_cycle_error,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })
    return 0 if status == "completed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--interval-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.cycles < 1 or args.cycles > 20 or args.interval_seconds < 0:
        parser.error("cycles must be 1..20 and interval-seconds must be non-negative")
    return asyncio.run(_run(args.cycles, args.interval_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
