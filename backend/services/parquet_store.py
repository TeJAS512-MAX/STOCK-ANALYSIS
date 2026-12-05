"""
services/parquet_store.py — Timezone-aware Parquet OHLCV store for historical & intraday caches.

Stores normalized OHLCV candles in column-oriented Parquet partitions under
`backend/data/parquet/{interval}/{SYMBOL}.parquet` with schema:
    [timestamp, open, high, low, close, volume, symbol]
All timestamps are normalized to Asia/Kolkata (IST), deduplicated, and sorted ascending.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger(__name__)

IST_ZONE = ZoneInfo("Asia/Kolkata")
PARQUET_ROOT = Path(__file__).resolve().parent.parent / "data" / "parquet"
PARQUET_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "symbol"]


def _safe_symbol(symbol: str) -> str:
    clean = str(symbol or "").strip().upper()
    return "".join(ch for ch in clean if ch.isalnum() or ch in ("-", "_")) or "UNKNOWN"


def _normalize_timestamps_ist(series: pd.Series) -> pd.Series:
    """Parse timestamps robustly and convert to Asia/Kolkata timezone."""
    dt = pd.to_datetime(series, utc=True, errors="coerce")
    if dt.isna().any():
        # Handle mixed naive/aware ISO strings elementwise if bulk utc parsing dropped any
        parsed = pd.to_datetime(series, errors="coerce")
        if getattr(parsed.dt, "tz", None) is None:
            parsed = parsed.dt.tz_localize(IST_ZONE, nonexistent="shift_forward", ambiguous="NaT")
        else:
            parsed = parsed.dt.tz_convert(IST_ZONE)
        return parsed
    return dt.dt.tz_convert(IST_ZONE)


def normalize_candles_df(symbol: str, candles: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw candle dicts to a sorted, Asia/Kolkata, NaN-free OHLCV DataFrame."""
    sym_u = str(symbol or "").strip().upper()
    if not candles:
        return pd.DataFrame(columns=PARQUET_COLUMNS)

    df = pd.DataFrame(candles).copy()
    for col in ("timestamp", "open", "high", "low", "close", "volume"):
        if col not in df.columns:
            raise ValueError(f"Missing required candle column '{col}' for symbol '{sym_u}'.")

    df["timestamp"] = _normalize_timestamps_ist(df["timestamp"])
    df = df.dropna(subset=["timestamp"]).copy()
    for num_col in ("open", "high", "low", "close", "volume"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    # Forward-fill missing OHLC prices on thin intervals, keep volume non-negative integers
    for px_col in ("open", "high", "low", "close"):
        df[px_col] = df[px_col].ffill().bfill()
    df["volume"] = df["volume"].fillna(0).clip(lower=0).astype("int64")
    df["symbol"] = sym_u
    return df[PARQUET_COLUMNS].reset_index(drop=True)


def symbol_parquet_path(
    symbol: str,
    interval: str = "daily",
    parquet_root: Path | None = None,
) -> Path:
    """Return the partition file path for a symbol and candle interval."""
    root = parquet_root or PARQUET_ROOT
    interval_clean = "".join(ch for ch in str(interval).strip().lower() if ch.isalnum() or ch in ("-", "_")) or "daily"
    return root / interval_clean / f"{_safe_symbol(symbol)}.parquet"


def save_symbol_candles_parquet(
    symbol: str,
    candles: list[dict[str, Any]],
    *,
    interval: str = "daily",
    parquet_root: Path | None = None,
) -> Path:
    """Persist normalized OHLCV candles atomically as an IST Parquet file."""
    df = normalize_candles_df(symbol, candles)
    out_path = symbol_parquet_path(symbol, interval=interval, parquet_root=parquet_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, engine="pyarrow")
    tmp_path.replace(out_path)
    return out_path


def load_symbol_candles_parquet(
    symbol: str,
    *,
    interval: str = "daily",
    parquet_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Load one symbol's OHLCV candles from Parquet back into ISO-timestamp dicts."""
    path = symbol_parquet_path(symbol, interval=interval, parquet_root=parquet_root)
    if not path.is_file():
        return []
    df = pd.read_parquet(path, engine="pyarrow")
    if df.empty:
        return []
    df["timestamp"] = _normalize_timestamps_ist(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts_strs = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(
        r"([+-]\d{2})(\d{2})$", r"\1:\2", regex=True
    )
    df = df.assign(timestamp=ts_strs)
    return df[["timestamp", "open", "high", "low", "close", "volume"]].to_dict("records")


def save_universe_parquet(
    candles_by_symbol: dict[str, list[dict[str, Any]]],
    *,
    interval: str = "daily",
    parquet_root: Path | None = None,
) -> int:
    """Write a multi-symbol candle dictionary out to per-symbol Parquet files."""
    written = 0
    for symbol, candles in candles_by_symbol.items():
        if not candles:
            continue
        save_symbol_candles_parquet(
            symbol,
            candles,
            interval=interval,
            parquet_root=parquet_root,
        )
        written += 1
    return written


def load_universe_parquet(
    *,
    interval: str = "daily",
    parquet_root: Path | None = None,
    symbols: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load all (or requested) symbols from a Parquet interval folder."""
    root = (parquet_root or PARQUET_ROOT) / (
        "".join(ch for ch in str(interval).strip().lower() if ch.isalnum() or ch in ("-", "_")) or "daily"
    )
    if not root.is_dir():
        return {}
    wanted = {_safe_symbol(s) for s in symbols} if symbols else None
    out: dict[str, list[dict[str, Any]]] = {}
    for pfile in sorted(root.glob("*.parquet")):
        sym_stem = pfile.stem.upper()
        if wanted is not None and sym_stem not in wanted:
            continue
        rows = load_symbol_candles_parquet(sym_stem, interval=interval, parquet_root=parquet_root)
        if rows:
            out[sym_stem] = rows
    return out
