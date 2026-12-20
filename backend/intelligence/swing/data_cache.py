"""Daily Upstox V3 OHLCV refresh, split-seam repair, and validated Parquet snapshot sync."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


def has_corporate_action_seam(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    threshold_ratio: float = 0.15,
) -> bool:
    """Return True if overlapping dates show retroactive split/bonus price adjustment in incoming bars."""
    ext_closes: dict[str, float] = {}
    for candle in existing:
        day_key = str(candle.get("timestamp", ""))[:10]
        try:
            c_px = float(candle.get("close", 0.0))
        except (TypeError, ValueError):
            c_px = 0.0
        if day_key and c_px > 0:
            ext_closes[day_key] = c_px
    for candle in incoming:
        day_key = str(candle.get("timestamp", ""))[:10]
        if day_key not in ext_closes:
            continue
        try:
            inc_px = float(candle.get("close", 0.0))
        except (TypeError, ValueError):
            inc_px = 0.0
        if inc_px > 0 and abs(inc_px / ext_closes[day_key] - 1.0) > threshold_ratio:
            return True
    return False


def has_recent_split_jump(candles: list[dict[str, Any]], lookback: int = 90) -> bool:
    """Detect an unadjusted corporate split/bonus discontinuity in trailing cached sessions."""
    prev_px = 0.0
    for candle in candles[-max(2, lookback):]:
        try:
            px = float(candle.get("close", 0.0))
        except (TypeError, ValueError):
            px = 0.0
        if prev_px > 0 and px > 0:
            ratio = px / prev_px
            if ratio <= 0.65 or ratio >= 1.55:
                return True
        if px > 0:
            prev_px = px
    return False


def merge_candle_series(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge OHLCV bars chronologically by trading date, preferring newer bars on overlap."""
    by_day: dict[str, dict[str, Any]] = {}
    for candle in existing:
        day_key = str(candle.get("timestamp", ""))[:10]
        if day_key:
            by_day[day_key] = candle
    for candle in incoming:
        day_key = str(candle.get("timestamp", ""))[:10]
        if day_key:
            by_day[day_key] = candle
    return [by_day[k] for k in sorted(by_day.keys())]


async def refresh_daily_cache_from_upstox_to(
    daily_cache_path: Path,
    *,
    days_back: int = 60,
    full_refresh: bool = False,
) -> dict[str, Any]:
    """Incrementally refresh daily Upstox V3 candles into cache + versioned Parquet snapshot."""
    from services.providers.upstox_market_data import (
        INSTRUMENT_KEYS,
        get_daily_history_v3,
        get_market_data_token,
    )

    if not get_market_data_token():
        return {"status": "skipped", "reason": "no_token", "updated_symbols": 0, "repaired_split_symbols": []}
    if not daily_cache_path.is_file():
        # A source checkout does not contain the ignored private candle cache.
        # Bootstrap from the maximum supported daily history instead of leaving
        # an otherwise configured training job permanently unable to start.
        try:
            from backtesting.upstox_stock_history import (
                MAX_DAILY_HISTORY_DAYS,
                fetch_upstox_daily_data,
            )

            history, fetch_report = await fetch_upstox_daily_data(
                days_back=MAX_DAILY_HISTORY_DAYS,
                persist_cache=False,
            )
            if not history:
                return {
                    "status": "error",
                    "reason": "history_bootstrap_empty",
                    "updated_symbols": 0,
                    "repaired_split_symbols": [],
                }
            daily_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = daily_cache_path.with_suffix(daily_cache_path.suffix + ".tmp")
            tmp.write_text(json.dumps(history), encoding="utf-8")
            tmp.replace(daily_cache_path)
            return {
                "status": "ok",
                "bootstrap_full_history": True,
                "requested_history_days": MAX_DAILY_HISTORY_DAYS,
                "updated_symbols": len(history),
                "total_targets": len(INSTRUMENT_KEYS) + 1,
                "fetched_symbols": fetch_report.get("fetched_symbols", []),
                "failed_symbols": fetch_report.get("failed_symbols", {}),
                "repaired_split_symbols": [],
            }
        except Exception as exc:
            return {
                "status": "error",
                "reason": "history_bootstrap_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "updated_symbols": 0,
                "repaired_split_symbols": [],
            }

    try:
        from core.universe import drop_superseded_aliases

        cache: dict[str, list[dict[str, Any]]] = drop_superseded_aliases(
            json.loads(daily_cache_path.read_text(encoding="utf-8"))
        )
    except (json.JSONDecodeError, OSError) as exc:
        return {"status": "error", "reason": str(exc), "updated_symbols": 0, "repaired_split_symbols": []}

    targets = ["NIFTY50"] + [sym for sym in INSTRUMENT_KEYS if sym != "ZOMATO"]
    fetch_days = 3650 if full_refresh else days_back
    sem = asyncio.Semaphore(4 if full_refresh else 6)
    updated_symbols = 0
    repaired_splits: list[str] = []

    async def _fetch_sym(sym: str, n_days: int) -> tuple[str, list[dict[str, Any]] | None]:
        async with sem:
            try:
                bars = await get_daily_history_v3(sym, days_back=n_days)
                return sym, bars
            except Exception:
                return sym, None

    results = await asyncio.gather(*[_fetch_sym(s, fetch_days) for s in targets])
    seam_targets: list[str] = []
    for sym, bars in results:
        if not bars:
            continue
        existing_bars = cache.get(sym, [])
        if full_refresh:
            cache[sym] = merge_candle_series([], bars)
            updated_symbols += 1
        elif has_corporate_action_seam(existing_bars, bars) or has_recent_split_jump(existing_bars):
            seam_targets.append(sym)
        else:
            cache[sym] = merge_candle_series(existing_bars, bars)
            updated_symbols += 1

    if seam_targets:
        repaired_results = await asyncio.gather(*[_fetch_sym(s, 3650) for s in seam_targets])
        for sym, full_bars in repaired_results:
            if full_bars:
                prev_bars = cache.get(sym, [])
                if has_corporate_action_seam(prev_bars, full_bars):
                    repaired_splits.append(sym)
                cache[sym] = merge_candle_series([], full_bars)
                updated_symbols += 1

    intraday_today_merged = 0
    if "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from zoneinfo import ZoneInfo
            from services.providers.upstox_market_data import get_intraday_candles

            today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
            need_today = [
                sym for sym in targets
                if cache.get(sym) and str(cache[sym][-1].get("timestamp", ""))[:10] < today_ist
            ]
            if need_today:
                async def _fetch_today_bar(sym: str) -> tuple[str, dict[str, Any] | None]:
                    async with sem:
                        try:
                            bars_30m = await get_intraday_candles(sym, interval="30m")
                            today_bars = [b for b in bars_30m if str(b.get("timestamp", ""))[:10] == today_ist]
                            if not today_bars:
                                return sym, None
                            return sym, {
                                "timestamp": f"{today_ist}T00:00:00+05:30",
                                "open": float(today_bars[0]["open"]),
                                "high": max(float(b["high"]) for b in today_bars),
                                "low": min(float(b["low"]) for b in today_bars),
                                "close": float(today_bars[-1]["close"]),
                                "volume": sum(int(b.get("volume", 0)) for b in today_bars),
                            }
                        except Exception:
                            return sym, None

                intra_bars = await asyncio.gather(*[_fetch_today_bar(s) for s in need_today])
                for sym, daily_bar in intra_bars:
                    if daily_bar is not None:
                        cache[sym] = merge_candle_series(cache.get(sym, []), [daily_bar])
                        intraday_today_merged += 1
                        updated_symbols += 1
        except Exception:
            pass

    if updated_symbols > 0:
        tmp = daily_cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(daily_cache_path)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from services.parquet_store import save_versioned_parquet_snapshot

                save_versioned_parquet_snapshot(cache, interval="daily")
            except Exception:
                pass

    return {
        "status": "ok" if updated_symbols > 0 else "no_updates",
        "updated_symbols": updated_symbols,
        "intraday_today_merged": intraday_today_merged,
        "repaired_split_symbols": repaired_splits,
        "total_targets": len(targets),
    }
