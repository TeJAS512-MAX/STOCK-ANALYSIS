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
    _get_headers,
)

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_FILE = DATA_DIR / "historical_candles_90d.json"

async def fetch_historical_data(
    days_back: int = 180,
    force_refresh: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Downloads 30-minute Upstox V3 candles across unique NSE equities + NIFTY50.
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

    print(f"Fetching {days_back} days of 30m historical data from Upstox...")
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
    latest_cached_day = (now - timedelta(days=3)).strftime("%Y-%m-%d")
    missing_items = [
        (sym, ik)
        for sym, ik in all_keys.items()
        if not all_data.get(sym)
        or (force_refresh and (len(all_data[sym]) < 1200 or str(all_data[sym][-1].get("timestamp", ""))[:10] < latest_cached_day))
    ]
    if not missing_items:
        return all_data

    print(f"Syncing {len(missing_items)}/{len(all_keys)} remaining symbols from Upstox...")
    sem = asyncio.Semaphore(2)

    async def _fetch_symbol(client: httpx.AsyncClient, symbol: str, instrument_key: str) -> tuple[str, List[Dict[str, Any]]]:
        async with sem:
            try:
                candles_by_timestamp = {}
                window_end = now
                earliest = now - timedelta(days=days_back)
                encoded_key = quote(instrument_key, safe="")
                while window_end > earliest:
                    window_start = max(earliest, window_end - timedelta(days=29))
                    url = (
                        f"{UPSTOX_BASE}/historical-candle/{encoded_key}/30minute/"
                        f"{window_end.strftime('%Y-%m-%d')}/{window_start.strftime('%Y-%m-%d')}"
                    )
                    response = None
                    for attempt in range(4):
                        response = await client.get(url, headers=_get_headers())
                        if response.status_code == 429:
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        response.raise_for_status()
                        break
                    else:
                        if response is not None:
                            response.raise_for_status()
                    candles_raw = response.json().get("data", {}).get("candles", [])
                    for c in candles_raw:
                        candles_by_timestamp[c[0]] = {
                            "timestamp": c[0],
                            "open": float(c[1]),
                            "high": float(c[2]),
                            "low": float(c[3]),
                            "close": float(c[4]),
                            "volume": int(c[5]),
                        }
                    window_end = window_start - timedelta(days=1)
                    await asyncio.sleep(0.22)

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
