"""Shared NSE equity universe, sector mappings, and sector benchmark index tickers.

Decouples symbol-sector metadata from `trading.bot_engine` so research,
feature engineering, signal scoring, and execution layers share one single
source of truth without cross-layer imports.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict
from zoneinfo import ZoneInfo

from backtesting.historical_constituents import PIT_SYMBOL_SECTORS

IST_ZONE = ZoneInfo("Asia/Kolkata")

# Superseded legacy NSE ticker -> active replacement ticker
SUPERSEDED_TICKER_ALIASES: Dict[str, str] = {
    "ZOMATO": "ETERNAL",
}


def drop_superseded_aliases(data: dict[str, Any]) -> dict[str, Any]:
    """Drop superseded ticker keys (e.g. ZOMATO) when the active replacement (ETERNAL) exists."""
    present = {str(k).upper() for k in data}
    return {
        k: v
        for k, v in data.items()
        if not (
            str(k).upper() in SUPERSEDED_TICKER_ALIASES
            and SUPERSEDED_TICKER_ALIASES[str(k).upper()] in present
        )
    }


# Regular CNC sessions only. Update annually from NSE CMTR circulars
# 65587, 71775, 72260 (election), 78111. Special evening sessions are excluded.
_NSE_CLOSURES = {
    2025: {226, 314, 331, 410, 414, 418, 501, 815, 827, 1002, 1021, 1022, 1105, 1225},
    2026: {115, 126, 303, 326, 331, 403, 414, 501, 528, 626, 914, 1002, 1020, 1110, 1124, 1225},
    2027: {126, 310, 322, 326, 414, 415, 419, 517, 616, 1029},
}


def is_nse_session_day(day: date) -> bool:
    return day.weekday() < 5 and day.month * 100 + day.day not in _NSE_CLOSURES.get(day.year, ())


def is_nse_equity_session_open(now_dt: datetime) -> bool:
    """Return True during NSE equity CNC session (Mon-Fri, 09:15-15:30 IST)."""
    ist = now_dt.astimezone(IST_ZONE)
    if not is_nse_session_day(ist.date()):
        return False
    hm = ist.hour * 60 + ist.minute
    return (9 * 60 + 15) <= hm < (15 * 60 + 30)

# Canonical active NSE equity -> sector classification
NSE_SYMBOL_SECTORS: Dict[str, str] = {
    "TCS": "IT",
    "INFY": "IT",
    "WIPRO": "IT",
    "HCLTECH": "IT",
    "TECHM": "IT",
    "LTIM": "IT",
    "PERSISTENT": "IT",
    "COFORGE": "IT",
    "SBIN": "BANKING_FINANCE",
    "ICICIBANK": "BANKING_FINANCE",
    "HDFCBANK": "BANKING_FINANCE",
    "BAJFINANCE": "BANKING_FINANCE",
    "AXISBANK": "BANKING_FINANCE",
    "KOTAKBANK": "BANKING_FINANCE",
    "BAJAJFINSV": "BANKING_FINANCE",
    "CHOLAFIN": "BANKING_FINANCE",
    "SHRIRAMFIN": "BANKING_FINANCE",
    "BANKBARODA": "BANKING_FINANCE",
    "PNB": "BANKING_FINANCE",
    "SBILIFE": "BANKING_FINANCE",
    "HDFCLIFE": "BANKING_FINANCE",
    "JIOFIN": "BANKING_FINANCE",
    "INDUSINDBK": "BANKING_FINANCE",
    "RELIANCE": "ENERGY_POWER",
    "NTPC": "ENERGY_POWER",
    "POWERGRID": "ENERGY_POWER",
    "COALINDIA": "ENERGY_POWER",
    "ONGC": "ENERGY_POWER",
    "TATAPOWER": "ENERGY_POWER",
    "GAIL": "ENERGY_POWER",
    "IOC": "ENERGY_POWER",
    "BPCL": "ENERGY_POWER",
    "MARUTI": "AUTO",
    "M&M": "AUTO",
    "EICHERMOT": "AUTO",
    "BAJAJ-AUTO": "AUTO",
    "HEROMOTOCO": "AUTO",
    "TVSMOTOR": "AUTO",
    "TATAMOTORS": "AUTO",
    "BOSCHLTD": "AUTO",
    "ITC": "CONSUMER",
    "TITAN": "CONSUMER",
    "ASIANPAINT": "CONSUMER",
    "HINDUNILVR": "CONSUMER",
    "NESTLEIND": "CONSUMER",
    "ZOMATO": "CONSUMER",
    "ETERNAL": "CONSUMER",
    "TRENT": "CONSUMER",
    "BRITANNIA": "CONSUMER",
    "GODREJCP": "CONSUMER",
    "DABUR": "CONSUMER",
    "VBL": "CONSUMER",
    "COLPAL": "CONSUMER",
    "TATACONSUM": "CONSUMER",
    "SUNPHARMA": "PHARMA",
    "DRREDDY": "PHARMA",
    "CIPLA": "PHARMA",
    "DIVISLAB": "PHARMA",
    "APOLLOHOSP": "PHARMA",
    "TORNTPHARM": "PHARMA",
    "LUPIN": "PHARMA",
    "AUROPHARMA": "PHARMA",
    "LT": "METALS_IND",
    "ULTRACEMCO": "METALS_IND",
    "TATASTEEL": "METALS_IND",
    "JSWSTEEL": "METALS_IND",
    "ADANIPORTS": "METALS_IND",
    "GRASIM": "METALS_IND",
    "BEL": "METALS_IND",
    "HINDALCO": "METALS_IND",
    "ADANIENT": "METALS_IND",
    "SHREECEM": "METALS_IND",
    "ACC": "METALS_IND",
    "AMBUJACEM": "METALS_IND",
    "HAL": "INDUSTRIALS",
    "SIEMENS": "INDUSTRIALS",
    "ABB": "INDUSTRIALS",
    "BHEL": "INDUSTRIALS",
    "PIDILITIND": "INDUSTRIALS",
    "HAVELLS": "INDUSTRIALS",
    "DLF": "REALTY",
    "INDIGO": "AVIATION",
    "BHARTIARTL": "TELECOM",
    "TMPV": "AUTO",
    "TMCV": "AUTO",
}

SYMBOL_SECTORS: Dict[str, str] = {**PIT_SYMBOL_SECTORS, **NSE_SYMBOL_SECTORS}

# Mapping from internal sector buckets to real NSE sectoral Yahoo indices
SECTOR_INDEX_TICKERS: Dict[str, str] = {
    "IT": "^CNXIT",
    "BANKING_FINANCE": "^NSEBANK",
    "AUTO": "^CNXAUTO",
    "PHARMA": "^CNXPHARMA",
    "CONSUMER": "^CNXFMCG",
    "METALS_IND": "^CNXMETAL",
    "ENERGY_POWER": "^CNXENERGY",
    "INDUSTRIALS": "^CNXINFRA",
    "REALTY": "^CNXREALTY",
}

# Major Nifty 50 / Next-50 stocks active on NSE Equity Derivatives (F&O segment)
FO_ELIGIBLE_SYMBOLS: frozenset[str] = frozenset(SYMBOL_SECTORS.keys()) - {"ZOMATO"}
