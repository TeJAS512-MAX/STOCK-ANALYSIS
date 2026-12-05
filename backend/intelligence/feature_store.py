"""
intelligence/feature_store.py — Pure-pandas technical indicators and zero-leakage live FeatureStore.

All core indicators (RSI, MACD, Bollinger Bands, ATR, VWAP, volume ratio,
order-book imbalance, rolling volatility) are implemented directly from OHLCV
primitives with zero `ta` library dependency, strictly causal rolling windows,
and NaN-free outputs.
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
    # Handle zero-loss / zero-movement edge cases deterministically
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
    """Compute bounded [-1, 1] order-book pressure (bid - ask) / (bid + ask)."""
    b = max(0.0, float(bid_qty or 0.0))
    a = max(0.0, float(ask_qty or 0.0))
    total = b + a
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    return round(max(-1.0, min(1.0, (b - a) / total)), 6)


def rolling_volatility(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute causal rolling percentage-return standard deviation."""
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    rets = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0
    return rets.rolling(window=max(1, period), min_periods=1).std(ddof=0).fillna(0.0).clip(lower=0.0)


class FeatureStore:
    """
    Bounded rolling-window live & historical feature engine.

    Maintains up to `window_size` (default 200) OHLCV + microstructure depth bars
    per symbol, guarantees zero NaN values and zero future data leakage, and mirrors
    the latest computed snapshot into Redis when an active client is supplied.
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

    def get_features(self, symbol: str) -> pd.DataFrame:
        """Compute full causal, NaN-free technical feature DataFrame for up to 200 bars."""
        sym_u = str(symbol).strip().upper()
        with self._lock:
            rows = list(self._buffers.get(sym_u, ()))
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).reset_index(drop=True)
        close = pd.to_numeric(df["close"], errors="coerce").astype(float)

        df["rsi"] = rsi(df, period=14)
        m_line, m_sig, m_hist = macd(df)
        df["macd_line"] = m_line
        df["macd_signal"] = m_sig
        df["macd_histogram"] = m_hist

        bb_up, bb_mid, bb_low, bb_pb = bollinger_bands(df)
        df["bb_upper"] = bb_up
        df["bb_middle"] = bb_mid
        df["bb_lower"] = bb_low
        df["bb_pct_b"] = bb_pb

        df["atr14"] = atr(df, period=14)
        vw = vwap(df)
        df["vwap"] = vw
        df["vwap_distance_pct"] = (((close - vw) / vw.replace(0.0, np.nan)) * 100.0).fillna(0.0)
        df["volume_ratio"] = volume_ratio(df, period=20)
        df["rolling_volatility"] = rolling_volatility(df, period=20)
        df["returns_1"] = (close.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0)
        df["returns_5"] = (close.pct_change(5).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0)

        numeric_cols = [
            "open", "high", "low", "close", "volume", "bid_qty", "ask_qty",
            "order_book_imbalance", "rsi", "macd_line", "macd_signal", "macd_histogram",
            "bb_upper", "bb_middle", "bb_lower", "bb_pct_b", "atr14", "vwap",
            "vwap_distance_pct", "volume_ratio", "rolling_volatility", "returns_1", "returns_5",
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return df

    def get_feature_dict(self, symbol: str) -> dict[str, float]:
        """Return the latest row's finite feature values as a clean float dict."""
        df = self.get_features(symbol)
        if df.empty:
            return {}
        last = df.iloc[-1]
        feature_keys = (
            "close", "volume", "rsi", "macd_line", "macd_signal", "macd_histogram",
            "bb_upper", "bb_middle", "bb_lower", "bb_pct_b", "atr14", "vwap",
            "vwap_distance_pct", "volume_ratio", "rolling_volatility",
            "returns_1", "returns_5", "order_book_imbalance",
        )
        return {k: round(float(last[k]), 6) for k in feature_keys}


live_feature_store = FeatureStore()
