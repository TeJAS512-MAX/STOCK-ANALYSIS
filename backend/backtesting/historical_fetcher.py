"""
backtesting/historical_fetcher.py — Downloads historical Upstox data for the backtester.
"""
from __future__ import annotations
import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv
load_dotenv()

from services.providers.upstox_market_data import (
    INSTRUMENT_KEYS,
    MARKET_CONTEXT_INSTRUMENT_KEYS,
    UPSTOX_BASE,
    UPSTOX_V3_BASE,
    _get_headers,
)

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_FILE = DATA_DIR / "historical_candles_90d.json"

async def fetch_historical_data(
    days_back: int = 365,
    force_refresh: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Downloads 30-minute Upstox V3 candles across unique NSE equities + NIFTY50,
    extending existing history backwards to `days_back` and merging latest + today's intraday bars.
    Saves to a local JSON cache so backtesting and ML training stay fast.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    if CACHE_FILE.exists() and not force_refresh:
        stat = CACHE_FILE.stat()
        file_age = datetime.now().timestamp() - stat.st_mtime
        if file_age < 3600 * 12:
            print("Loading historical data from local cache...")
            with open(CACHE_FILE, "r") as f:
                return json.load(f)

    print(f"Fetching up to {days_back} days of 30m historical data from Upstox V3...")
    all_keys = {k: v for k, v in INSTRUMENT_KEYS.items() if not (k == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS)}
    all_keys.update(MARKET_CONTEXT_INSTRUMENT_KEYS)
    all_data: Dict[str, List[Dict[str, Any]]] = {}
    if CACHE_FILE.exists():
        try:
            existing = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                all_data.update(existing)
                all_data.pop("ZOMATO", None)
        except Exception:
            pass

    now = datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Kolkata"))
    today_str = now.strftime("%Y-%m-%d")
    earliest_target_day = (now - timedelta(days=max(30, days_back - 25))).strftime("%Y-%m-%d")
    min_bars_target = max(1200, int(days_back * 7))

    missing_items = [
        (sym, ik)
        for sym, ik in all_keys.items()
        if not all_data.get(sym)
        or (
            force_refresh
            and (
                len(all_data[sym]) < min_bars_target
                or str(all_data[sym][-1].get("timestamp", ""))[:10] < today_str
                or str(all_data[sym][0].get("timestamp", ""))[:10] > earliest_target_day
            )
        )
    ]
    if not missing_items:
        return all_data

    print(f"Syncing {len(missing_items)}/{len(all_keys)} symbols via Upstox V3 30m + Intraday API...")
    sem = asyncio.Semaphore(3)

    async def _fetch_symbol(client: httpx.AsyncClient, symbol: str, instrument_key: str) -> tuple[str, List[Dict[str, Any]]]:
        async with sem:
            try:
                existing_list = all_data.get(symbol, [])
                candles_by_timestamp: Dict[str, Dict[str, Any]] = {
                    c["timestamp"]: c for c in existing_list if isinstance(c, dict) and c.get("timestamp")
                }
                encoded_key = quote(instrument_key, safe="")
                earliest = now - timedelta(days=days_back)

                # Build windows only for gaps (tail recent days + earlier backfill if needed)
                windows: list[tuple[datetime, datetime]] = []
                if not existing_list:
                    cur_end = now
                    while cur_end > earliest:
                        cur_start = max(earliest, cur_end - timedelta(days=28))
                        windows.append((cur_start, cur_end))
                        cur_end = cur_start - timedelta(days=1)
                else:
                    last_dt = datetime.fromisoformat(str(existing_list[-1]["timestamp"])[:10]).replace(tzinfo=ZoneInfo("Asia/Kolkata"))
                    if (now.date() - last_dt.date()).days >= 1:
                        windows.append((last_dt - timedelta(days=2), now))
                    first_dt = datetime.fromisoformat(str(existing_list[0]["timestamp"])[:10]).replace(tzinfo=ZoneInfo("Asia/Kolkata"))
                    if first_dt > earliest + timedelta(days=10):
                        cur_end = first_dt
                        while cur_end > earliest:
                            cur_start = max(earliest, cur_end - timedelta(days=28))
                            windows.append((cur_start, cur_end))
                            cur_end = cur_start - timedelta(days=1)

                for w_start, w_end in windows:
                    url = (
                        f"{UPSTOX_V3_BASE}/historical-candle/{encoded_key}/minutes/30/"
                        f"{w_end.strftime('%Y-%m-%d')}/{w_start.strftime('%Y-%m-%d')}"
                    )
                    response = None
                    for attempt in range(4):
                        response = await client.get(url, headers=_get_headers())
                        if response.status_code == 429:
                            await asyncio.sleep(1.2 * (attempt + 1))
                            continue
                        if response.status_code == 400:
                            response = None
                            break
                        response.raise_for_status()
                        break
                    if response is not None and response.status_code == 200:
                        for c in (response.json().get("data", {}).get("candles", []) or []):
                            candles_by_timestamp[c[0]] = {
                                "timestamp": c[0],
                                "open": float(c[1]),
                                "high": float(c[2]),
                                "low": float(c[3]),
                                "close": float(c[4]),
                                "volume": int(c[5]),
                            }
                    await asyncio.sleep(0.14)

                # Also merge today's live intraday bars
                try:
                    intra_url = f"{UPSTOX_BASE}/historical-candle/intraday/{encoded_key}/30minute"
                    ir = await client.get(intra_url, headers=_get_headers())
                    if ir.status_code == 200:
                        for c in (ir.json().get("data", {}).get("candles", []) or []):
                            candles_by_timestamp[c[0]] = {
                                "timestamp": c[0],
                                "open": float(c[1]),
                                "high": float(c[2]),
                                "low": float(c[3]),
                                "close": float(c[4]),
                                "volume": int(c[5]),
                            }
                except Exception:
                    pass

                return symbol, [candles_by_timestamp[key] for key in sorted(candles_by_timestamp)]
            except Exception as e:
                print(f"  Failed to fetch {symbol}: {e}")
                return symbol, all_data.get(symbol, [])

    async with httpx.AsyncClient(timeout=20.0) as client:
        pairs = await asyncio.gather(*(_fetch_symbol(client, sym, ik) for sym, ik in missing_items))
        for sym, series in pairs:
            if series:
                all_data[sym] = series

    tmp_path = CACHE_FILE.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f)
    tmp_path.replace(CACHE_FILE)
    print(f"Saved {len(all_data)} symbols of 30m data to {CACHE_FILE.name}")
    
    return all_data

if __name__ == "__main__":
    asyncio.run(fetch_historical_data())
