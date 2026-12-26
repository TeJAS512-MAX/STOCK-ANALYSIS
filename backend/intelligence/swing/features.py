"""Causal Feature Engineering + Per-Date Cross-Sectional Normalization + Indian Factor Enrichment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.universe import SYMBOL_SECTORS

SWING_FEATURE_COLUMNS: list[str] = [
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_60",
    "ret_120",
    "vol_20",
    "vol_60",
    "sharpe_20",
    "sharpe_60",
    "pos_frac_20",
    "sma20_dist",
    "sma50_dist",
    "sma200_dist",
    "dist_20_high",
    "dist_60_high",
    "vol_ratio",
    "rsi14",
    "rsi2",
    "gap_pct",
    "sector_rel_mom_20",
    "sector_rel_mom_60",
    "amihud_illiq_20",
    "turnover_rank",
    "pead_surprise_proxy",
    "mkt_ret_1",
    "mkt_ret_5",
    "mkt_ret_20",
    "mkt_ret_60",
    "mkt_above_sma50",
    "mkt_above_sma200",
    "mkt_vol_20",
]

CROSS_SECTIONAL_NORM_COLS: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_20",
    "ret_60",
    "ret_120",
    "mom_12_1",
    "vol_20",
    "vol_60",
    "low_vol_quality",
    "sharpe_20",
    "sma20_dist",
    "sma200_dist",
    "vol_ratio",
    "rsi14",
    "sector_rel_mom_20",
    "sector_rel_mom_60",
    "amihud_illiq_20",
    "turnover_rank",
    "pead_surprise_proxy",
)


def compute_rsi(close: pd.Series, window: int) -> pd.Series:
    """Compute Wilder-style SMA RSI while guarding zero-loss/zero-gain edge cases."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask((loss == 0.0) & (gain > 0.0), 100.0)
    rsi = rsi.mask((gain == 0.0) & (loss > 0.0), 0.0)
    rsi = rsi.mask((gain == 0.0) & (loss == 0.0), 50.0)
    return rsi


def normalize_daily_candles(candles: list[dict[str, Any]]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(candles).copy()
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return pd.DataFrame()
    df["_raw_ts"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["dt"] = df["_raw_ts"].dt.tz_convert("Asia/Kolkata").dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["dt", "open", "high", "low", "close", "volume"])
    # Provider data can already contain today's still-open daily bar.
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    df = df[df["dt"] + pd.Timedelta(hours=15, minutes=30) <= now]
    valid = (df[["open", "high", "low", "close"]] > 0).all(axis=1) & (df["volume"] >= 0)
    return (
        df.loc[valid]
        .sort_values("_raw_ts")
        .drop_duplicates("dt", keep="last")
        .sort_values("dt")
        .drop(columns="_raw_ts")
        .reset_index(drop=True)
    )


def market_context_frame(candles: list[dict[str, Any]]) -> pd.DataFrame:
    df = normalize_daily_candles(candles)
    if len(df) < 200:
        return pd.DataFrame()
    cs = df["close"].astype(float)
    df["mkt_ret_1"] = cs.pct_change(1) * 100.0
    df["mkt_ret_5"] = cs.pct_change(5) * 100.0
    df["mkt_ret_20"] = cs.pct_change(20) * 100.0
    df["mkt_ret_60"] = cs.pct_change(60) * 100.0
    df["mkt_sma50"] = cs.rolling(50).mean()
    df["mkt_sma200"] = cs.rolling(200).mean()
    df["mkt_above_sma50"] = (cs > df["mkt_sma50"]).astype(float)
    df["mkt_above_sma200"] = (cs > df["mkt_sma200"]).astype(float)
    df["mkt_vol_20"] = cs.pct_change().rolling(20).std() * 100.0 * np.sqrt(252)
    return df[
        [
            "dt",
            "mkt_ret_1",
            "mkt_ret_5",
            "mkt_ret_20",
            "mkt_ret_60",
            "mkt_above_sma50",
            "mkt_above_sma200",
            "mkt_vol_20",
        ]
    ]


def cross_sectional_zscore_by_dt(
    panel: pd.DataFrame,
    cols: tuple[str, ...] | list[str] = CROSS_SECTIONAL_NORM_COLS,
) -> pd.DataFrame:
    """Compute strictly per-date z-scores (clipped +-3.5 sigma) so models don't learn market beta."""
    out = pd.DataFrame(index=panel.index)
    for c in cols:
        if c not in panel.columns:
            continue
        grp = panel.groupby("dt")[c]
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0.0, np.nan)
        z = ((panel[c] - mu) / sd).fillna(0.0).clip(-3.5, 3.5)
        out[f"{c}_cs_z"] = z
    return out


def build_swing_feature_panel(
    historical_data: dict[str, list[dict[str, Any]]],
    include_targets: bool = True,
    horizon_sessions: int = 15,
    pit_filter: bool = False,
) -> pd.DataFrame:
    """Build causal cross-sectional panel decoupled from trading engine."""
    horizon = max(1, int(horizon_sessions))
    mkt_candles = historical_data.get("NIFTY50") or []
    nifty = market_context_frame(mkt_candles)
    if nifty.empty:
        raise ValueError("NIFTY50 daily market context (>=200 sessions) is required for swing features.")

    frames: list[pd.DataFrame] = []
    has_eternal = "ETERNAL" in historical_data
    for sym, candles in historical_data.items():
        sym_u = sym.upper()
        if sym_u == "NIFTY50":
            continue
        if sym_u == "ZOMATO" and has_eternal:
            continue
        df = normalize_daily_candles(candles)
        if len(df) < 220:
            continue

        cs = df["close"].astype(float)
        os_ = df["open"].astype(float)
        vs = df["volume"].astype(float)

        df["ret_1"] = cs.pct_change(1) * 100.0
        df["ret_3"] = cs.pct_change(3) * 100.0
        df["ret_5"] = cs.pct_change(5) * 100.0
        df["ret_10"] = cs.pct_change(10) * 100.0
        df["ret_20"] = cs.pct_change(20) * 100.0
        df["ret_60"] = cs.pct_change(60) * 100.0
        df["ret_120"] = cs.pct_change(120) * 100.0
        # Classical 12-1m momentum (skips most recent month to avoid short-term reversal); gracefully falls back when <252 bars
        mom_12_1 = (cs.shift(21) / cs.shift(252) - 1.0) * 100.0
        df["mom_12_1"] = mom_12_1.fillna(df["ret_120"] - df["ret_20"]).fillna(0.0)
        df["vol_20"] = cs.pct_change().rolling(20).std() * 100.0
        df["vol_60"] = cs.pct_change().rolling(60).std() * 100.0
        df["low_vol_quality"] = -df["vol_60"]
        df["sharpe_20"] = df["ret_20"] / df["vol_20"].replace(0.0, np.nan)
        df["sharpe_60"] = df["ret_60"] / df["vol_60"].replace(0.0, np.nan)
        df["pos_frac_20"] = (cs.pct_change(1) > 0).rolling(20).mean()
        df["sma20_dist"] = (cs / cs.rolling(20).mean() - 1.0) * 100.0
        df["sma50_dist"] = (cs / cs.rolling(50).mean() - 1.0) * 100.0
        df["sma200_dist"] = (cs / cs.rolling(200).mean() - 1.0) * 100.0
        df["dist_20_high"] = (cs / cs.rolling(20).max() - 1.0) * 100.0
        df["dist_60_high"] = (cs / cs.rolling(60).max() - 1.0) * 100.0
        vol_ma20 = vs.rolling(20).mean()
        df["vol_ratio"] = np.where(vol_ma20 > 0, vs / vol_ma20.replace(0.0, np.nan), 1.0)
        df["rsi14"] = compute_rsi(cs, 14)
        df["rsi2"] = compute_rsi(cs, 2)
        df["gap_pct"] = (os_ / cs.shift(1) - 1.0) * 100.0

        rupee_vol = (cs * vs).astype(float)
        df["addv_20_inr"] = rupee_vol.rolling(20, min_periods=5).mean().fillna(0.0)
        rupee_vol_cr = (rupee_vol / 1e7).clip(lower=1e-3)
        df["amihud_illiq_20"] = (-np.log1p(df["ret_1"].abs() / rupee_vol_cr)).rolling(20, min_periods=5).mean()
        df["pead_surprise_proxy"] = (
            df["gap_pct"] * pd.Series(df["vol_ratio"], index=df.index).clip(lower=0.0, upper=5.0)
        ).rolling(20, min_periods=5).mean()

        df["symbol"] = sym_u
        df["sector"] = SYMBOL_SECTORS.get(sym_u, f"UNMAPPED:{sym_u}")
        if include_targets:
            df["label_end"] = df["dt"].shift(-horizon)
            entry_open = os_.shift(-1)
            exit_close = cs.shift(-horizon)
            fwd_ret = (exit_close / entry_open - 1.0) * 100.0
            df[f"fwd_{horizon}d"] = fwd_ret
            if horizon != 15:
                df["fwd_15d"] = fwd_ret

        df = df.merge(nifty, on="dt", how="left")
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True).sort_values(["dt", "symbol"]).reset_index(drop=True)

    # Keep individual trailing histories intact but never use a future constituent
    # to normalize today's eligible universe or to calculate its target baseline.
    removed = 0
    if pit_filter:
        from backtesting.historical_constituents import NIFTY50_CONSTITUENT_WINDOWS, is_pit_constituent
        before = len(panel)
        mask = [
            s in NIFTY50_CONSTITUENT_WINDOWS and is_pit_constituent(s, d, strict=True)
            for s, d in zip(panel["symbol"], panel["dt"])
        ]
        panel = panel.loc[mask].copy()
        removed = before - len(panel)

    sec_mean_20 = panel.groupby(["dt", "sector"])["ret_20"].transform("mean")
    sec_mean_60 = panel.groupby(["dt", "sector"])["ret_60"].transform("mean")
    panel["sector_rel_mom_20"] = (panel["ret_20"] - sec_mean_20).fillna(0.0)
    panel["sector_rel_mom_60"] = (panel["ret_60"] - sec_mean_60).fillna(0.0)
    panel["turnover_rank"] = panel.groupby("dt")["addv_20_inr"].rank(pct=True).fillna(0.5)

    # Append strictly per-date normalized cross-sectional z-score columns (used by LambdaRank & baselines)
    cs_norm = cross_sectional_zscore_by_dt(panel)
    panel = pd.concat([panel, cs_norm], axis=1)
    if {"sector_rel_mom_60_cs_z", "ret_60_cs_z", "low_vol_quality_cs_z", "mom_12_1_cs_z"}.issubset(panel.columns):
        panel["quality_reversal"] = (
            -panel["sector_rel_mom_60_cs_z"]
            - 0.5 * panel["ret_60_cs_z"]
            + 0.5 * panel["low_vol_quality_cs_z"]
            + 0.5 * panel["mom_12_1_cs_z"]
        ).fillna(0.0)

    if include_targets:
        fwd_col = f"fwd_{horizon}d"
        ex_col = f"fwd_{horizon}d_excess"
        cs_mean = panel.groupby("dt")[fwd_col].transform("mean")
        panel[f"cross_sectional_mean_{horizon}d"] = cs_mean
        panel[ex_col] = panel[fwd_col] - cs_mean
        if horizon != 15:
            panel["cross_sectional_mean_15d"] = cs_mean
            panel["fwd_15d_excess"] = panel[ex_col]
    panel.attrs["pit_removed"] = removed
    return panel
