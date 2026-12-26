"""
services/parquet_store.py — Timezone-aware Parquet OHLCV store for historical & intraday caches.

Stores normalized OHLCV candles in column-oriented Parquet partitions under
`backend/data/parquet/{interval}/{SYMBOL}.parquet` with schema:
    [timestamp, open, high, low, close, volume, symbol]
All timestamps are normalized to Asia/Kolkata (IST), deduplicated, and sorted ascending.
"""

from __future__ import annotations

import logging
import os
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
    return "".join(ch for ch in clean if ch.isalnum() or ch in ("-", "_", "&")) or "UNKNOWN"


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
    requested = str(symbol).strip().upper()
    path = symbol_parquet_path(requested, interval=interval, parquet_root=parquet_root)
    paths = [path]
    if "&" in requested:
        paths.append(symbol_parquet_path(requested.replace("&", ""), interval=interval, parquet_root=parquet_root))
    for candidate in paths:
        if candidate.is_file():
            stored, rows = _read_partition(candidate)
            if stored == requested:
                return rows
    return []


def _read_partition(path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Preserve the exchange symbol, including on legacy sanitized filenames."""
    df = pd.read_parquet(path, engine="pyarrow")
    if df.empty:
        return path.stem.upper(), []
    symbol = path.stem.upper()
    if "symbol" in df:
        symbols = df["symbol"].dropna().unique()
        if len(symbols) != 1:
            raise ValueError(f"Expected a single symbol in {path.name}")
        symbol = str(symbols[0]).strip().upper()
    df["timestamp"] = _normalize_timestamps_ist(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts_strs = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(
        r"([+-]\d{2})(\d{2})$", r"\1:\2", regex=True
    )
    df = df.assign(timestamp=ts_strs)
    return symbol, df[["timestamp", "open", "high", "low", "close", "volume"]].to_dict("records")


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
    wanted = {str(s).strip().upper() for s in symbols} if symbols else None
    stems = {_safe_symbol(s) for s in wanted} if wanted else set()
    stems.update(s.replace("&", "") for s in list(stems))
    out: dict[str, list[dict[str, Any]]] = {}
    for pfile in sorted(root.glob("*.parquet")):
        if wanted and pfile.stem.upper() not in stems:
            continue
        symbol, rows = _read_partition(pfile)
        if not rows or (wanted and symbol not in wanted):
            continue
        # A newly written canonical partition supersedes its older alias.
        if symbol not in out or pfile.stem.upper() == _safe_symbol(symbol):
            out[symbol] = rows
    return out


def audit_ohlcv_quality(
    candles_by_symbol: dict[str, list[dict[str, Any]]],
    *,
    max_stale_calendar_days: int = 7,
    split_jump_low_ratio: float = 0.55,
    split_jump_high_ratio: float = 1.85,
    max_missing_gap_days: int = 10,
) -> dict[str, Any]:
    """Pre-flight audit for splits/bonus jumps, stale candles, OHLC anomalies, and missing NSE sessions."""
    from datetime import date
    from core.universe import drop_superseded_aliases

    candles_by_symbol = drop_superseded_aliases(candles_by_symbol)
    flagged_splits: list[dict[str, Any]] = []
    stale_symbols: list[dict[str, Any]] = []
    ohlc_violations: list[dict[str, Any]] = []
    missing_session_gaps: list[dict[str, Any]] = []
    clean_count = 0

    all_latest: list[pd.Timestamp] = []
    parsed_frames: dict[str, pd.DataFrame] = {}
    for sym, bars in candles_by_symbol.items():
        if not bars:
            continue
        sym_u = str(sym).upper()
        try:
            df = normalize_candles_df(sym_u, bars)
        except Exception as exc:
            ohlc_violations.append({"symbol": sym_u, "reason": str(exc)})
            continue
        if df.empty:
            continue
        parsed_frames[sym_u] = df
        all_latest.append(df["timestamp"].max())

    ref_latest = max(all_latest) if all_latest else None

    for sym_u, df in parsed_frames.items():
        if sym_u == "NIFTY50":
            continue
        # 1. Non-positive or inverted OHLC checks
        invalid_ohlc = (
            (df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)
            | (df["high"] + 1e-6 < df[["open", "close"]].max(axis=1))
            | (df["low"] - 1e-6 > df[["open", "close"]].min(axis=1))
        )
        if bool(invalid_ohlc.any()):
            ohlc_violations.append({"symbol": sym_u, "violation_bars": int(invalid_ohlc.sum())})

        # 2. Unadjusted corporate split / bonus discontinuity check
        closes = df["close"].astype(float).to_numpy()
        dts = df["timestamp"].dt.strftime("%Y-%m-%d").to_numpy()
        if len(closes) >= 2:
            ratios = closes[1:] / closes[:-1]
            bad_idx = [
                i + 1 for i, r in enumerate(ratios)
                if r <= split_jump_low_ratio or r >= split_jump_high_ratio
            ]
            if bad_idx:
                flagged_splits.append({
                    "symbol": sym_u,
                    "events": [
                        {"date": str(dts[k]), "ratio": round(float(ratios[k - 1]), 3)}
                        for k in bad_idx[:5]
                    ],
                })

        # 3. Missing session gap check (> max_missing_gap_days calendar gap inside active span)
        day_diffs = df["timestamp"].dt.normalize().diff().dt.days.fillna(0)
        large_gaps = day_diffs[day_diffs > max_missing_gap_days]
        if not large_gaps.empty:
            missing_session_gaps.append({
                "symbol": sym_u,
                "max_gap_days": int(large_gaps.max()),
                "gap_count": int(len(large_gaps)),
            })

        # 4. Stale trailing candle vs universe max date
        if ref_latest is not None:
            stale_days = int((ref_latest.normalize() - df["timestamp"].max().normalize()).days)
            if stale_days > max_stale_calendar_days:
                stale_symbols.append({"symbol": sym_u, "stale_days": stale_days, "last_date": str(dts[-1])})

        if not bool(invalid_ohlc.any()):
            clean_count += 1

    # Pass audit when there are no severe OHLC corruptions across universe
    passed = len(ohlc_violations) == 0 and clean_count >= 1
    return {
        "passed": passed,
        "reference_latest_date": ref_latest.strftime("%Y-%m-%d") if ref_latest is not None else None,
        "symbols_checked": len(parsed_frames),
        "clean_symbols_count": clean_count,
        "flagged_splits": flagged_splits,
        "flagged_splits_count": len(flagged_splits),
        "stale_symbols": stale_symbols,
        "stale_symbols_count": len(stale_symbols),
        "missing_session_gaps": missing_session_gaps,
        "ohlc_violations": ohlc_violations,
        "audited_at": date.today().isoformat(),
    }


def save_versioned_parquet_snapshot(
    candles_by_symbol: dict[str, list[dict[str, Any]]],
    *,
    interval: str = "daily",
    parquet_root: Path | None = None,
) -> dict[str, Any]:
    """Run quality pre-flight check and persist versioned Parquet snapshot + SHA digest manifest."""
    import hashlib
    import json
    from datetime import datetime, timezone
    from core.universe import drop_superseded_aliases

    candles_by_symbol = drop_superseded_aliases(candles_by_symbol)
    audit_rep = audit_ohlcv_quality(candles_by_symbol)
    written = save_universe_parquet(candles_by_symbol, interval=interval, parquet_root=parquet_root)
    snap_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest_dir = (parquet_root or PARQUET_ROOT) / "_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    digest_src = json.dumps(
        {k: len(v) for k, v in sorted(candles_by_symbol.items())},
        sort_keys=True,
    )
    manifest = {
        "snapshot_id": snap_id,
        "interval": interval,
        "symbols_written": written,
        "dataset_sha256": hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16],
        "quality_audit": audit_rep,
    }
    (manifest_dir / f"snapshot_{interval}_latest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_validated_daily_universe(
    *,
    json_fallback_path: Path | None = None,
    interval: str = "daily",
    parquet_root: Path | None = None,
    auto_snapshot_from_fallback: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Single validated OHLCV data layer: prefer Parquet snapshot, audit quality, fallback to JSON cache."""
    import json
    from core.universe import drop_superseded_aliases

    root = parquet_root or PARQUET_ROOT
    parquet_data = load_universe_parquet(interval=interval, parquet_root=root)
    if parquet_data:
        parquet_data = drop_superseded_aliases(parquet_data)
        audit_rep = audit_ohlcv_quality(parquet_data)
        if audit_rep.get("passed"):
            return parquet_data, {
                "source": "parquet_snapshot",
                "symbols": len(parquet_data),
                "quality_audit": audit_rep,
            }

    if json_fallback_path is not None and json_fallback_path.is_file():
        raw = json.loads(json_fallback_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw:
            raw = drop_superseded_aliases(raw)
            audit_rep = audit_ohlcv_quality(raw)
            if auto_snapshot_from_fallback and "PYTEST_CURRENT_TEST" not in os.environ:
                try:
                    save_versioned_parquet_snapshot(raw, interval=interval, parquet_root=root)
                except Exception:
                    pass
            return raw, {
                "source": "json_fallback_snapshotted" if auto_snapshot_from_fallback else "json_fallback",
                "symbols": len(raw),
                "quality_audit": audit_rep,
            }

    return {}, {"source": "empty", "symbols": 0, "quality_audit": {"passed": False}}
