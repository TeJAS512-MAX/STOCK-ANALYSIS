"""
intelligence/feature_store.py — Pure-pandas technical indicators and zero-leakage live FeatureStore.

All core indicators (RSI, MACD, Bollinger Bands, ATR, VWAP, volume ratio,
order-book imbalance, rolling volatility, multi-horizon EMA trends, intraday
range position, volume z-score, and IST session features) are implemented
directly from OHLCV primitives with zero `ta` library dependency, strictly
causal rolling windows, and NaN-free outputs.
"""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from typing import Any

import numpy as np
import pandas as pd


def rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute bounded [0, 100] Relative Strength Index directly from close prices."""
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    delta = close.diff()
    gain = delta.where(delta > 0.0, 0.0)
    loss = (-delta).where(delta < 0.0, 0.0)

    avg_gain = gain.ewm(alpha=1.0 / max(1, period), min_periods=1, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / max(1, period), min_periods=1, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    zero_loss_pos = (avg_loss <= 1e-12) & (avg_gain > 1e-12)
    flat_mask = (avg_loss <= 1e-12) & (avg_gain <= 1e-12)
    out = out.where(~zero_loss_pos, 100.0)
    out = out.where(~flat_mask, 50.0)
    return out.fillna(50.0).clip(0.0, 100.0)


def macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (macd_line, signal_line, histogram) computed causally from close prices."""
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    ema_fast = close.ewm(span=max(1, fast), adjust=False).mean()
    ema_slow = close.ewm(span=max(1, slow), adjust=False).mean()
    macd_line = (ema_fast - ema_slow).fillna(0.0)
    signal_line = macd_line.ewm(span=max(1, signal), adjust=False).mean().fillna(0.0)
    histogram = (macd_line - signal_line).fillna(0.0)
    return macd_line, signal_line, histogram


def bollinger_bands(
    df: pd.DataFrame,
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return (upper_band, middle_band, lower_band, pct_b) without warmup NaNs."""
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    middle = close.rolling(window=max(1, period), min_periods=1).mean()
    rolling_sd = close.rolling(window=max(1, period), min_periods=1).std(ddof=0).fillna(0.0)
    upper = middle + num_std * rolling_sd
    lower = middle - num_std * rolling_sd
    span = (upper - lower).replace(0.0, np.nan)
    pct_b = ((close - lower) / span).fillna(0.5)
    return upper, middle, lower, pct_b


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute causal Average True Range >= 0 from high, low, close."""
    high = pd.to_numeric(df["high"], errors="coerce").astype(float)
    low = pd.to_numeric(df["low"], errors="coerce").astype(float)
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    prev_close = close.shift(1).fillna(close)

    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=max(1, period), min_periods=1).mean().fillna(0.0).clip(lower=0.0)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Compute cumulative Volume Weighted Average Price: cumsum(close*volume)/cumsum(volume)."""
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    volume = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)
    cum_vol = volume.cumsum()
    cum_pv = (close * volume).cumsum()
    raw_vwap = cum_pv / cum_vol.replace(0.0, np.nan)
    return raw_vwap.fillna(close)


def volume_ratio(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute volume / rolling_mean(volume, period) guarded against zero volume."""
    volume = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)
    avg_vol = volume.rolling(window=max(1, period), min_periods=1).mean().replace(0.0, np.nan)
    return (volume / avg_vol).fillna(1.0).clip(lower=0.0)


def order_book_imbalance(bid_qty: float, ask_qty: float) -> float:
    """Compute bounded [-1, 1] order-book pressure; neutral (0.0) when either side is empty."""
    b = max(0.0, float(bid_qty or 0.0))
    a = max(0.0, float(ask_qty or 0.0))
    if b <= 0.0 or a <= 0.0:
        return 0.0
    total = b + a
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    return round(max(-1.0, min(1.0, (b - a) / total)), 6)


def rolling_volatility(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute causal rolling percentage-return standard deviation."""
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0
    return rets.rolling(window=max(1, period), min_periods=1).std(ddof=0).fillna(0.0).clip(lower=0.0)


SHARED_MICRO_BASE_COLS = [
    "order_book_imbalance",
    "volume_ratio",
    "vol_zscore",
    "rsi",
    "rsi_delta",
    "macd_histogram_pct",
    "macd_hist_delta",
    "vwap_distance_pct",
    "pos_in_day_range",
    "day_range_pct",
    "ema9_dist_pct",
    "ema21_dist_pct",
    "ema50_dist_pct",
    "atr_pct",
    "rolling_volatility",
    "bb_pct_b",
    "bb_width_pct",
    "range_pct",
    "body_pct",
    "returns_1",
    "returns_3",
    "returns_5",
    "returns_10",
    "hour_ist",
    "is_closing_bar",
]


def compute_microstructure_indicators(
    df_in: pd.DataFrame,
    *,
    market_ret_1: pd.Series | float | None = None,
    market_ret_5: pd.Series | float | None = None,
) -> pd.DataFrame:
    """
    Shared causal single-symbol indicator pipeline used by both FeatureStore
    and MicrostructureAgent so live ticks & batch training stay bit-consistent.
    """
    df = df_in.copy().reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            df[col] = df.get("close", 0.0)
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    close = df["close"].replace(0.0, np.nan)
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    volume = df["volume"].fillna(0.0).clip(lower=0.0)

    df["rsi"] = rsi(df, period=14)
    df["rsi_delta"] = df["rsi"].diff(3).fillna(0.0)

    m_line, m_sig, m_hist = macd(df)
    df["macd_line"] = m_line
    df["macd_signal"] = m_sig
    df["macd_histogram"] = m_hist
    df["macd_histogram_pct"] = ((m_hist / close) * 100.0).fillna(0.0)
    df["macd_hist_delta"] = df["macd_histogram_pct"].diff(2).fillna(0.0)

    bb_up, bb_mid, bb_low, bb_pb = bollinger_bands(df)
    df["bb_upper"] = bb_up
    df["bb_middle"] = bb_mid
    df["bb_lower"] = bb_low
    df["bb_pct_b"] = bb_pb
    df["bb_width_pct"] = (((bb_up - bb_low) / bb_mid.replace(0.0, np.nan)) * 100.0).fillna(0.0)

    atr_val = atr(df, period=14)
    df["atr14"] = atr_val
    df["atr_pct"] = ((atr_val / close) * 100.0).fillna(0.30).clip(lower=0.01)

    vw = vwap(df)
    df["vwap"] = vw
    df["vwap_distance_pct"] = (((df["close"] - vw) / vw.replace(0.0, np.nan)) * 100.0).fillna(0.0)

    ema9 = df["close"].ewm(span=9, adjust=False).mean()
    ema21 = df["close"].ewm(span=21, adjust=False).mean()
    ema50 = df["close"].ewm(span=50, adjust=False).mean()
    df["ema9_dist_pct"] = (((df["close"] - ema9) / ema9.replace(0.0, np.nan)) * 100.0).fillna(0.0)
    df["ema21_dist_pct"] = (((df["close"] - ema21) / ema21.replace(0.0, np.nan)) * 100.0).fillna(0.0)
    df["ema50_dist_pct"] = (((df["close"] - ema50) / ema50.replace(0.0, np.nan)) * 100.0).fillna(0.0)

    df["volume_ratio"] = volume_ratio(df, period=20)
    vmean = volume.rolling(20, min_periods=1).mean()
    vstd = volume.rolling(20, min_periods=1).std(ddof=0).replace(0.0, np.nan)
    df["vol_zscore"] = (((volume - vmean) / vstd).clip(-4.0, 4.0)).fillna(0.0)
    df["rolling_volatility"] = rolling_volatility(df, period=20)

    df["returns_1"] = (df["close"].pct_change(1).replace([np.inf, -np.inf], np.nan) * 100.0).fillna(0.0)
    df["returns_3"] = (df["close"].pct_change(3).replace([np.inf, -np.inf], np.nan) * 100.0).fillna(0.0)
    df["returns_5"] = (df["close"].pct_change(5).replace([np.inf, -np.inf], np.nan) * 100.0).fillna(0.0)
    df["returns_10"] = (df["close"].pct_change(10).replace([np.inf, -np.inf], np.nan) * 100.0).fillna(0.0)

    df["range_pct"] = (((high - low) / close) * 100.0).fillna(0.0)
    df["body_pct"] = (((df["close"] - open_p) / close) * 100.0).fillna(0.0)

    # Purely causal intraday high/low position via cummax/cummin within IST calendar day
    if "timestamp" in df.columns:
        ts_dt = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        valid_ts = ts_dt.notna()
        if valid_ts.any():
            day_key = ts_dt.dt.tz_convert("Asia/Kolkata").dt.date.ffill().bfill()
            day_hi = high.groupby(day_key).cummax()
            day_lo = low.groupby(day_key).cummin()
            day_span = (day_hi - day_lo).replace(0.0, np.nan)
            df["pos_in_day_range"] = (((df["close"] - day_lo) / day_span).fillna(0.5)).clip(0.0, 1.0)
            df["day_range_pct"] = (((day_hi - day_lo) / close) * 100.0).fillna(0.0)
            df["hour_ist"] = (ts_dt.dt.hour + ts_dt.dt.minute / 60.0).fillna(12.0)
        else:
            df["pos_in_day_range"] = 0.5
            df["day_range_pct"] = df["range_pct"]
            df["hour_ist"] = 12.0
    else:
        df["pos_in_day_range"] = 0.5
        df["day_range_pct"] = df["range_pct"]
        df["hour_ist"] = 12.0

    df["is_closing_bar"] = (df["hour_ist"] >= 14.5).astype(float)

    # Depth imbalance: use real depth columns if present & non-trivial, else causal close-in-range pressure
    has_raw_imb = "order_book_imbalance" in df.columns and (df["order_book_imbalance"].abs() > 1e-9).any()
    has_bid_ask = (
        "bid_qty" in df.columns
        and "ask_qty" in df.columns
        and ((df["bid_qty"] > 0).any() or (df["ask_qty"] > 0).any())
    )
    if has_raw_imb:
        df["order_book_imbalance"] = pd.to_numeric(df["order_book_imbalance"], errors="coerce").fillna(0.0).clip(-1.0, 1.0)
    elif has_bid_ask:
        df["order_book_imbalance"] = [
            order_book_imbalance(b, a) for b, a in zip(df["bid_qty"], df["ask_qty"])
        ]
    else:
        hl_span = (high - low).replace(0.0, np.nan)
        candle_pressure = ((2.0 * df["close"] - high - low) / hl_span).fillna(0.0)
        df["order_book_imbalance"] = candle_pressure.rolling(3, min_periods=1).mean().clip(-1.0, 1.0)

    df["mkt_ret_1"] = float(market_ret_1) if isinstance(market_ret_1, (int, float)) else (market_ret_1 if market_ret_1 is not None else 0.0)
    df["mkt_ret_5"] = float(market_ret_5) if isinstance(market_ret_5, (int, float)) else (market_ret_5 if market_ret_5 is not None else 0.0)
    df["rel_strength_1"] = df["returns_1"] - df["mkt_ret_1"]
    df["rel_strength_5"] = df["returns_5"] - df["mkt_ret_5"]

    all_clean_cols = [
        "open", "high", "low", "close", "volume",
        "macd_line", "macd_signal", "macd_histogram",
        "bb_upper", "bb_middle", "bb_lower", "atr14", "vwap",
        *SHARED_MICRO_BASE_COLS,
        "mkt_ret_1", "mkt_ret_5", "rel_strength_1", "rel_strength_5",
    ]
    for col in all_clean_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


class FeatureStore:
    """
    Bounded rolling-window live & historical feature engine.

    Maintains up to `window_size` (default 200) OHLCV + microstructure depth bars
    per symbol, guarantees zero NaN values and zero future data leakage, computes
    cross-sectional universe market context when multiple symbols are loaded,
    and mirrors the latest snapshot into Redis when supplied.
    """

    def __init__(
        self,
        *,
        window_size: int = 200,
        redis_client: Any = None,
        redis_prefix: str = "apex:features:",
    ) -> None:
        self.window_size = max(20, int(window_size))
        self.redis_client = redis_client
        self.redis_prefix = redis_prefix
        self._lock = threading.Lock()
        self._buffers: dict[str, deque[dict[str, Any]]] = {}
        self._latest_cache: dict[str, dict[str, float]] = {}

    def _normalize_row(self, symbol: str, raw: dict[str, Any]) -> dict[str, Any]:
        px = float(raw.get("close", raw.get("ltp", 0.0)) or 0.0)
        bid_qty = float(raw.get("bid_qty", 0.0) or 0.0)
        ask_qty = float(raw.get("ask_qty", 0.0) or 0.0)
        imb = raw.get("order_book_imbalance")
        imb_val = float(imb) if imb is not None and math.isfinite(float(imb)) else order_book_imbalance(bid_qty, ask_qty)
        return {
            "timestamp": str(raw.get("timestamp") or ""),
            "symbol": symbol,
            "open": float(raw.get("open", px) or px),
            "high": float(raw.get("high", px) or px),
            "low": float(raw.get("low", px) or px),
            "close": px,
            "volume": max(0.0, float(raw.get("volume", 0.0) or 0.0)),
            "bid_qty": max(0.0, bid_qty),
            "ask_qty": max(0.0, ask_qty),
            "order_book_imbalance": max(-1.0, min(1.0, imb_val)),
        }

    def load_candles(self, symbol: str, candles: list[dict[str, Any]]) -> int:
        """Load historical candles (keeping trailing `window_size` bars)."""
        sym_u = str(symbol).strip().upper()
        with self._lock:
            buf: deque[dict[str, Any]] = deque(maxlen=self.window_size)
            for c in candles[-self.window_size :]:
                buf.append(self._normalize_row(sym_u, c))
            self._buffers[sym_u] = buf
        feat_dict = self.get_feature_dict(sym_u)
        self._sync_redis(sym_u, feat_dict)
        return len(buf)

    def update(self, tick: dict[str, Any]) -> dict[str, float]:
        """Ingest a live tick or candle update and refresh Redis + cached features."""
        sym_u = str(tick.get("symbol") or "").strip().upper()
        if not sym_u:
            raise ValueError("Tick/candle update requires a non-empty 'symbol'.")
        row = self._normalize_row(sym_u, tick)
        ts_minute = row["timestamp"][:16] if row["timestamp"] else ""

        with self._lock:
            buf = self._buffers.setdefault(sym_u, deque(maxlen=self.window_size))
            if buf and ts_minute and str(buf[-1].get("timestamp", ""))[:16] == ts_minute:
                prev = buf[-1]
                prev["high"] = max(float(prev["high"]), row["close"], row["high"])
                prev["low"] = min(float(prev["low"]), row["close"], row["low"])
                prev["close"] = row["close"]
                if row["volume"] > 0:
                    prev["volume"] = row["volume"] if row["volume"] >= float(prev["volume"]) else float(prev["volume"]) + row["volume"]
                prev["bid_qty"] = row["bid_qty"]
                prev["ask_qty"] = row["ask_qty"]
                prev["order_book_imbalance"] = row["order_book_imbalance"]
                prev["timestamp"] = row["timestamp"] or prev["timestamp"]
            else:
                buf.append(row)

        feat_dict = self.get_feature_dict(sym_u)
        self._sync_redis(sym_u, feat_dict)
        return feat_dict

    def _sync_redis(self, symbol: str, feat_dict: dict[str, float]) -> None:
        with self._lock:
            self._latest_cache[symbol] = feat_dict
        if self.redis_client is not None and feat_dict:
            try:
                self.redis_client.set(f"{self.redis_prefix}{symbol}", json.dumps(feat_dict), ex=300)
            except Exception:
                pass

    def _market_return_snapshot(self, exclude_symbol: str) -> tuple[float, float]:
        """Compute causal cross-sectional mean 1-bar & 5-bar returns from loaded buffers."""
        r1s: list[float] = []
        r5s: list[float] = []
        with self._lock:
            snap = {s: list(b)[-6:] for s, b in self._buffers.items() if s != exclude_symbol and len(b) >= 2}
        for bars in snap.values():
            c_last = float(bars[-1]["close"])
            c_prev = float(bars[-2]["close"])
            if c_prev > 0:
                r1s.append((c_last / c_prev - 1.0) * 100.0)
            if len(bars) >= 6 and float(bars[-6]["close"]) > 0:
                r5s.append((c_last / float(bars[-6]["close"]) - 1.0) * 100.0)
        return (
            float(np.mean(r1s)) if r1s else 0.0,
            float(np.mean(r5s)) if r5s else 0.0,
        )

    def get_features(self, symbol: str) -> pd.DataFrame:
        """Compute full causal, NaN-free technical feature DataFrame for up to 200 bars."""
        sym_u = str(symbol).strip().upper()
        with self._lock:
            rows = list(self._buffers.get(sym_u, ()))
        if not rows:
            return pd.DataFrame()

        mkt_1, mkt_5 = self._market_return_snapshot(sym_u)
        df = pd.DataFrame(rows).reset_index(drop=True)
        out = compute_microstructure_indicators(df, market_ret_1=mkt_1, market_ret_5=mkt_5)
        for col in ("bid_qty", "ask_qty"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out

    def get_feature_dict(self, symbol: str) -> dict[str, float]:
        """Return the latest row's finite feature values as a clean float dict."""
        df = self.get_features(symbol)
        if df.empty:
            return {}
        last = df.iloc[-1]
        out: dict[str, float] = {}
        for col in df.columns:
            if col in ("timestamp", "symbol"):
                continue
            try:
                val = float(last[col])
                out[col] = val if math.isfinite(val) else 0.0
            except (TypeError, ValueError):
                continue
        return out

    def tracked_symbols(self) -> list[str]:
        """Return all symbols currently loaded in the live buffer."""
        with self._lock:
            return sorted(self._buffers.keys())


live_feature_store = FeatureStore(window_size=200)
