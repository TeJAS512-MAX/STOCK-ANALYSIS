"""Point-in-Time Historical Nifty 50 Constituent Schedule & Survivorship-Free Loader.

Prevents survivorship bias in NSE swing backtests by mapping historical Nifty 50
additions and removals across 2016–2026 so each date `dt` restricts candidate
selection (and equal-weight index benchmarks) to constituents actually active on `dt`.
Automatically caches dropped constituents (e.g. YESBANK, ZEEL, VEDL, UPL, IOC,
BPCL, SHREECEM) via Yahoo Finance (.NS) and explicitly logs merged/delisted gaps.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PIT_CACHE_PATH = DATA_DIR / "historical_pit_constituents.json"

# Historical Nifty 50 membership windows (inclusive ISO start -> exclusive ISO end; None = active).
# Dates align to major NSE index reconstitution effective dates (2016–2026).
NIFTY50_CONSTITUENT_WINDOWS: dict[str, tuple[str, str | None]] = {
    # Continuous core Nifty 50 members across 2016–2026
    "RELIANCE": ("2000-01-01", None),
    "TCS": ("2005-01-01", None),
    "HDFCBANK": ("2000-01-01", None),
    "INFY": ("2000-01-01", None),
    "ICICIBANK": ("2002-01-01", None),
    "SBIN": ("2000-01-01", None),
    "ITC": ("2000-01-01", None),
    "LT": ("2000-01-01", None),
    "AXISBANK": ("2009-03-01", None),
    "KOTAKBANK": ("2010-04-01", None),
    "BHARTIARTL": ("2004-03-01", None),
    "SUNPHARMA": ("2002-01-01", None),
    "MARUTI": ("2004-03-01", None),
    "M&M": ("2000-01-01", None),
    "NTPC": ("2007-09-01", None),
    "POWERGRID": ("2008-01-01", None),
    "HCLTECH": ("2002-01-01", None),
    "TECHM": ("2014-03-28", None),
    "ULTRACEMCO": ("2012-09-28", None),
    "ASIANPAINT": ("2012-04-27", None),
    "TATASTEEL": ("2000-01-01", None),
    "HINDUNILVR": ("2000-01-01", None),
    "ADANIPORTS": ("2015-09-28", None),
    "DRREDDY": ("2000-01-01", None),
    "CIPLA": ("2000-01-01", None),
    "COALINDIA": ("2011-10-10", None),
    "ONGC": ("2004-04-12", None),
    "GRASIM": ("2000-01-01", None),
    "BAJAJ-AUTO": ("2008-05-26", None),
    "EICHERMOT": ("2016-04-01", None),
    "HEROMOTOCO": ("2000-01-01", None),
    "WIPRO": ("2000-01-01", None),
    "HINDALCO": ("2000-01-01", None),
    "INDUSINDBK": ("2013-04-01", "2026-03-27"),
    "TATAMOTORS": ("2000-01-01", None),
    # Mid/late additions (must NOT leak into early folds!)
    "BAJFINANCE": ("2017-09-29", None),
    "TITAN": ("2018-04-02", None),
    "BAJAJFINSV": ("2018-04-02", None),
    "JSWSTEEL": ("2018-09-28", None),
    "BRITANNIA": ("2019-03-29", "2025-03-28"),
    "NESTLEIND": ("2019-09-27", None),
    "SHREECEM": ("2020-03-27", "2022-09-30"),
    "DIVISLAB": ("2020-09-25", "2024-09-30"),
    "SBILIFE": ("2020-09-25", None),
    "HDFCLIFE": ("2020-07-31", None),
    "TATACONSUM": ("2021-03-31", None),
    "APOLLOHOSP": ("2022-03-31", None),
    "ADANIENT": ("2022-09-30", None),
    "LTIM": ("2023-07-13", "2024-09-30"),
    "SHRIRAMFIN": ("2024-03-28", None),
    "BEL": ("2024-09-30", None),
    "TRENT": ("2024-09-30", None),
    "ETERNAL": ("2025-03-28", None),
    "JIOFIN": ("2025-03-28", None),
    # Dropped historical Nifty 50 constituents (survivorship-bias correction)
    "BHEL": ("2000-01-01", "2017-09-29"),
    "BANKBARODA": ("2014-09-19", "2017-09-29"),
    "TATAPOWER": ("2000-01-01", "2017-09-29"),
    "PNB": ("2011-04-01", "2016-09-30"),
    "ACC": ("2000-01-01", "2017-09-29"),
    "AMBUJACEM": ("2000-01-01", "2018-04-02"),
    "BOSCHLTD": ("2015-05-29", "2018-04-02"),
    "AUROPHARMA": ("2016-04-01", "2018-09-28"),
    "LUPIN": ("2013-04-01", "2018-09-28"),
    "YESBANK": ("2015-03-27", "2020-03-19"),
    "VEDL": ("2010-01-01", "2020-07-31"),
    "ZEEL": ("2014-09-19", "2020-09-25"),
    "GAIL": ("2000-01-01", "2021-03-31"),
    "IOC": ("2017-03-31", "2022-09-30"),
    "UPL": ("2019-03-29", "2024-03-28"),
    "BPCL": ("2007-12-12", "2025-03-28"),
}

# Dropped/merged constituents whose NSE history is merged or delisted cleanly logged here.
MERGED_OR_DELISTED_GAPS: dict[str, dict[str, str]] = {
    "HDFC": {"window": "2000-01-01..2023-07-12", "reason": "Merged into HDFCBANK (Jul 2023); standalone quote delisted"},
    "IBULHSGFIN": {"window": "2017-03-31..2019-09-27", "reason": "Renamed/reconstituted; sparse Yahoo delisted series (SAMMAANCAP)"},
    "INFRATEL": {"window": "2016-04-01..2020-03-27", "reason": "Merged with Indus Towers (INDUSTOWER) in Nov 2020"},
    "IDEA": {"window": "2015-03-27..2017-03-31", "reason": "Excluded historical telecom pre-merger series"},
    "BHARATFIN": {"window": "2017-09-29..2019-07-04", "reason": "Merged into INDUSINDBK (Jul 2019)"},
}

# Symbol -> sector lookup covering both active & dropped historical Nifty 50 members
PIT_SYMBOL_SECTORS: dict[str, str] = {
    "YESBANK": "BANKING_FINANCE",
    "BANKBARODA": "BANKING_FINANCE",
    "PNB": "BANKING_FINANCE",
    "INDUSINDBK": "BANKING_FINANCE",
    "SBILIFE": "BANKING_FINANCE",
    "HDFCLIFE": "BANKING_FINANCE",
    "JIOFIN": "BANKING_FINANCE",
    "SHRIRAMFIN": "BANKING_FINANCE",
    "ZEEL": "MEDIA_CONSUMER",
    "VEDL": "METALS_IND",
    "HINDALCO": "METALS_IND",
    "SHREECEM": "METALS_IND",
    "ACC": "METALS_IND",
    "AMBUJACEM": "METALS_IND",
    "BHEL": "INDUSTRIALS",
    "IOC": "ENERGY_POWER",
    "BPCL": "ENERGY_POWER",
    "GAIL": "ENERGY_POWER",
    "TATAPOWER": "ENERGY_POWER",
    "UPL": "CHEMICALS_AGRI",
    "AUROPHARMA": "PHARMA",
    "LUPIN": "PHARMA",
    "DIVISLAB": "PHARMA",
    "TATACONSUM": "CONSUMER",
    "BRITANNIA": "CONSUMER",
    "TATAMOTORS": "AUTO",
    "BOSCHLTD": "AUTO",
    "ADANIENT": "METALS_IND",
    "LTIM": "IT",
    "APOLLOHOSP": "PHARMA",
}

DROPPED_OR_EXTRA_PIT_SYMBOLS: tuple[str, ...] = (
    "YESBANK", "ZEEL", "VEDL", "UPL", "IOC", "BPCL", "SHREECEM",
    "INDUSINDBK", "HINDALCO", "TATAMOTORS", "TATACONSUM", "ADANIENT",
    "SBILIFE", "HDFCLIFE", "JIOFIN", "AUROPHARMA", "AMBUJACEM", "ACC", "BOSCHLTD",
)


def is_pit_constituent(
    symbol: str,
    dt_val: pd.Timestamp | date | str,
    *,
    strict: bool = False,
) -> bool:
    """Return True if `symbol` belonged to the Nifty 50 historical membership window on `dt_val`.

    When `strict=True`, symbols missing from `NIFTY50_CONSTITUENT_WINDOWS` (e.g.
    non-Nifty-50 mid/large-caps) are rejected rather than passed through, eliminating
    ex-post survivorship bias in closed Nifty 50 PIT backtests.
    """
    sym_u = str(symbol).upper()
    win = NIFTY50_CONSTITUENT_WINDOWS.get(sym_u)
    if win is None:
        return not strict
    d_str = pd.Timestamp(dt_val).strftime("%Y-%m-%d")
    start_s, end_s = win
    if d_str < start_s:
        return False
    if end_s is not None and d_str >= end_s:
        return False
    return True


def fetch_missing_pit_constituents(
    existing_data: dict[str, list[dict[str, Any]]],
    *,
    years_back: int = 10,
    allow_network: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Augment `existing_data` with cached/Yahoo daily candles for dropped Nifty 50 members."""
    merged = dict(existing_data)
    cached_pit: dict[str, list[dict[str, Any]]] = {}
    if PIT_CACHE_PATH.is_file():
        try:
            raw = json.loads(PIT_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cached_pit = raw
        except Exception as exc:
            logger.warning("Failed loading PIT constituent cache: %s", exc)

    existing_upper = {str(k).upper() for k in merged}
    needed = [
        sym for sym in DROPPED_OR_EXTRA_PIT_SYMBOLS
        if sym not in existing_upper
    ]
    fetched_new: dict[str, list[dict[str, Any]]] = {}
    failed_symbols: list[str] = []

    missing_from_cache = [sym for sym in needed if not cached_pit.get(sym)]
    if missing_from_cache and allow_network:
        try:
            import yfinance as yf

            end = date.today()
            start = date(max(2015, end.year - years_back), 1, 1)
            for sym in missing_from_cache:
                ticker = f"{sym}.NS"
                try:
                    df = yf.download(
                        ticker,
                        start=start.isoformat(),
                        end=end.isoformat(),
                        interval="1d",
                        auto_adjust=True,
                        progress=False,
                        threads=False,
                    )
                    if df is None or df.empty:
                        failed_symbols.append(sym)
                        continue
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    df = df.reset_index()
                    df = df.rename(columns={str(c): str(c).lower() for c in df.columns})
                    d_col = "date" if "date" in df.columns else ("datetime" if "datetime" in df.columns else None)
                    if d_col is None or not {"open", "high", "low", "close", "volume"}.issubset(df.columns):
                        failed_symbols.append(sym)
                        continue
                    rows: list[dict[str, Any]] = []
                    for _, r in df.iterrows():
                        o, h, l, c, v = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), float(r["volume"])
                        if min(o, h, l, c) <= 0 or not (pd.notna(o) and pd.notna(c)):
                            continue
                        ts = pd.Timestamp(r[d_col])
                        ts_iso = (ts.tz_localize("Asia/Kolkata") if ts.tzinfo is None else ts.tz_convert("Asia/Kolkata")).isoformat()
                        rows.append({
                            "timestamp": ts_iso,
                            "open": round(o, 2),
                            "high": round(max(h, o, c), 2),
                            "low": round(min(l, o, c), 2),
                            "close": round(c, 2),
                            "volume": int(max(0, v)),
                        })
                    if len(rows) >= 120:
                        fetched_new[sym] = rows
                    else:
                        failed_symbols.append(sym)
                except Exception as exc:
                    logger.debug("Yahoo fetch error for %s: %s", sym, exc)
                    failed_symbols.append(sym)
        except ImportError:
            failed_symbols.extend(missing_from_cache)

    if fetched_new:
        cached_pit.update(fetched_new)
        try:
            PIT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            PIT_CACHE_PATH.write_text(json.dumps(cached_pit), encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed persisting PIT constituent cache: %s", exc)

    added_from_pit: list[str] = []
    for sym in needed:
        bars = cached_pit.get(sym)
        if bars:
            merged[sym] = bars
            added_from_pit.append(sym)
        elif sym not in failed_symbols:
            failed_symbols.append(sym)

    present_dropped = sorted(
        sym for sym, (_, end_s) in NIFTY50_CONSTITUENT_WINDOWS.items()
        if end_s is not None and sym in {k.upper() for k in merged}
    )
    meta = {
        "pit_schedule_count": len(NIFTY50_CONSTITUENT_WINDOWS),
        "pit_cache_path": str(PIT_CACHE_PATH),
        "dropped_constituents_in_universe": present_dropped,
        "pit_newly_cached": sorted(fetched_new.keys()),
        "pit_added_from_cache_or_yahoo": sorted(added_from_pit),
        "pit_fetch_unavailable": sorted(set(failed_symbols)),
        "merged_or_delisted_gaps": MERGED_OR_DELISTED_GAPS,
    }
    return merged, meta
