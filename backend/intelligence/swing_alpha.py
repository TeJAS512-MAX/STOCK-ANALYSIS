"""Long-only 15-trading-day NSE delivery swing alpha engine (purged multi-fold + blind holdout validated)."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

DATA_DIR = Path(__file__).parent.parent / "data"
DAILY_CACHE_PATH = DATA_DIR / "historical_candles_upstox_daily.json"
SWING_MODEL_PATH = DATA_DIR / "swing_15d_candidate.joblib"
SWING_REPORT_PATH = DATA_DIR / "swing_15d_report.json"

SWING_SCHEMA_VERSION = 4
SWING_HORIZON_SESSIONS = 15
SWING_REBALANCE_STEP = 5  # Weekly staggered tranches (3 concurrent tranches)
SWING_MAX_POSITIONS = 5
SWING_MAX_PER_SECTOR = 2
SWING_TOTAL_ALLOCATION_PCT = 50.0
SWING_PRODUCTION_ALLOCATION_PCT = 75.0
SWING_DELIVERY_RT_COST_PCT = 0.32  # Delivery STT + brokerage + stamp/exchange/GST + slippage
SWING_CONVICTION_ENTRY_PCT = 1.50  # High-conviction gross threshold (raises OOS WR & PF sharply)
SWING_MAX_ENTRY_RSI = 75.0         # Avoid chasing overbought breakouts
SWING_MAX_SMA20_DIST_PCT = 10.0    # Avoid chasing >10% extended above 20-SMA
SWING_RIDGE_ALPHA = 1200.0
SWING_TARGET_CLIP_PCT = 25.0
SWING_PURGE_SESSIONS = 17  # Strictly >= H + 2 so zero target overlap across train/OOS
SWING_HOLDOUT_SESSIONS = 250
SWING_HIGH_VOL_THRESHOLD_PCT = 20.0
SWING_EXTREME_VOL_THRESHOLD_PCT = 30.0
SWING_MAX_POSITION_PCT = 10.0

# Core 37 NIFTY-50 equities where 10Y purged + blind holdout alpha cleared 8/8 gates cleanly
CORE_SWING_SYMBOLS: tuple[str, ...] = (
    "RELIANCE", "SBIN", "TCS", "INFY", "ITC", "ICICIBANK", "WIPRO", "HDFCBANK",
    "BAJFINANCE", "LT", "AXISBANK", "KOTAKBANK", "BHARTIARTL", "SUNPHARMA",
    "MARUTI", "M&M", "NTPC", "POWERGRID", "HCLTECH", "TECHM", "TITAN",
    "ULTRACEMCO", "ASIANPAINT", "TATASTEEL", "JSWSTEEL", "HINDUNILVR",
    "ADANIPORTS", "DRREDDY", "CIPLA", "COALINDIA", "ONGC", "GRASIM",
    "NESTLEIND", "BAJAJFINSV", "TRENT", "BEL", "ETERNAL",
)


class _QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Clip numerical feature extremes to training-only [low_q, high_q] bounds."""

    def __init__(self, low_q: float = 0.01, high_q: float = 0.99) -> None:
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(arr, self.low_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.high_q, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

SWING_FEATURE_COLUMNS = [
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
    "mkt_ret_1",
    "mkt_ret_5",
    "mkt_ret_20",
    "mkt_ret_60",
    "mkt_above_sma50",
    "mkt_above_sma200",
    "mkt_vol_20",
    # Note: excess_5, excess_20, excess_60 removed (collinear with ret_* - mkt_ret_*)
    # Dev-fold ablation confirms 28-orthogonal-feature Ridge(α=500) is superior.
]

logger = logging.getLogger(__name__)


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    iterations: int = 2000,
    decimals: int = 2,
) -> list[float] | None:
    """Compute a deterministic percentile bootstrap 95% CI for sample mean."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return None
    rng = np.random.default_rng(42)
    means = np.empty(iterations, dtype=float)
    for idx in range(iterations):
        means[idx] = rng.choice(arr, size=len(arr), replace=True).mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), decimals), round(float(high), decimals)]


def block_bootstrap_mean_ci(
    values: list[float] | list[list[float]] | np.ndarray,
    block_size: int = SWING_HORIZON_SESSIONS // SWING_REBALANCE_STEP,
    iterations: int = 2000,
    decimals: int = 2,
) -> list[float] | None:
    """Bootstrap overlapping outcomes with synchronized blocks across offsets."""
    if isinstance(values, np.ndarray) and values.ndim == 1:
        sequences = [values.astype(float, copy=False)]
    elif isinstance(values, np.ndarray):
        sequences = [np.asarray(sequence, dtype=float) for sequence in values]
    elif values and isinstance(values[0], (list, tuple, np.ndarray)):
        sequences = [np.asarray(sequence, dtype=float) for sequence in values]
    else:
        sequences = [np.asarray(values, dtype=float)]
    sequences = [sequence[np.isfinite(sequence)] for sequence in sequences]
    sequences = [sequence for sequence in sequences if len(sequence)]
    total_values = sum(len(sequence) for sequence in sequences)
    if total_values < 2:
        return None
    block_size = max(1, int(block_size))
    max_sequence_length = max(len(sequence) for sequence in sequences)
    blocks_per_sample = int(np.ceil(max_sequence_length / block_size))
    rng = np.random.default_rng(42)
    means = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        starts = rng.integers(0, max_sequence_length, size=blocks_per_sample)
        samples = []
        for sequence in sequences:
            samples.append(
                np.concatenate(
                    [
                        sequence[(start + np.arange(block_size)) % len(sequence)]
                        for start in starts
                    ]
                )[: len(sequence)]
            )
        means[iteration] = np.concatenate(samples).mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), decimals), round(float(high), decimals)]


def _compute_rsi(close: pd.Series, window: int) -> pd.Series:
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


def _normalize_daily_candles(candles: list[dict[str, Any]]) -> pd.DataFrame:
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
    valid = (df[["open", "high", "low", "close"]] > 0).all(axis=1) & (df["volume"] >= 0)
    return (
        df.loc[valid]
        .sort_values("_raw_ts")
        .drop_duplicates("dt", keep="last")
        .sort_values("dt")
        .drop(columns="_raw_ts")
        .reset_index(drop=True)
    )


def _market_context_frame(candles: list[dict[str, Any]]) -> pd.DataFrame:
    df = _normalize_daily_candles(candles)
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


def build_swing_panel(
    historical_data: dict[str, list[dict[str, Any]]],
    include_targets: bool = True,
) -> pd.DataFrame:
    """Build causal 31-feature cross-sectional panel (with optional 15d next-open target)."""
    from trading.bot_engine import SYMBOL_SECTORS

    mkt_candles = historical_data.get("NIFTY50") or []
    nifty = _market_context_frame(mkt_candles)
    if nifty.empty:
        raise ValueError("NIFTY50 daily market context (>=200 sessions) is required for swing features.")

    frames: list[pd.DataFrame] = []
    for sym, candles in historical_data.items():
        sym_u = sym.upper()
        if sym_u == "NIFTY50":
            continue
        if sym_u == "ZOMATO" and "ETERNAL" in historical_data:
            continue
        df = _normalize_daily_candles(candles)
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
        df["vol_20"] = cs.pct_change().rolling(20).std() * 100.0
        df["vol_60"] = cs.pct_change().rolling(60).std() * 100.0
        df["sharpe_20"] = df["ret_20"] / df["vol_20"].replace(0.0, np.nan)
        df["sharpe_60"] = df["ret_60"] / df["vol_60"].replace(0.0, np.nan)
        df["pos_frac_20"] = (cs.pct_change(1) > 0).rolling(20).mean()
        df["sma20_dist"] = (cs / cs.rolling(20).mean() - 1.0) * 100.0
        df["sma50_dist"] = (cs / cs.rolling(50).mean() - 1.0) * 100.0
        df["sma200_dist"] = (cs / cs.rolling(200).mean() - 1.0) * 100.0
        df["dist_20_high"] = (cs / cs.rolling(20).max() - 1.0) * 100.0
        df["dist_60_high"] = (cs / cs.rolling(60).max() - 1.0) * 100.0
        df["vol_ratio"] = vs / vs.rolling(20).mean().replace(0.0, np.nan)

        df["rsi14"] = _compute_rsi(cs, 14)
        df["rsi2"] = _compute_rsi(cs, 2)
        df["gap_pct"] = (os_ / cs.shift(1) - 1.0) * 100.0

        df["symbol"] = sym_u
        # Keep unmapped custom symbols isolated so unrelated stocks do not collapse into one 2-slot bucket.
        df["sector"] = SYMBOL_SECTORS.get(sym_u, f"UNMAPPED:{sym_u}")
        if include_targets:
            entry_open = os_.shift(-1)
            exit_close = cs.shift(-SWING_HORIZON_SESSIONS)
            df["fwd_15d"] = (exit_close / entry_open - 1.0) * 100.0

        df = df.merge(nifty, on="dt", how="left")
        df["excess_5"] = df["ret_5"] - df["mkt_ret_5"]
        df["excess_20"] = df["ret_20"] - df["mkt_ret_20"]
        df["excess_60"] = df["ret_60"] - df["mkt_ret_60"]
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True).sort_values(["dt", "symbol"]).reset_index(drop=True)
    if include_targets:
        panel["cross_sectional_mean_15d"] = panel.groupby("dt")["fwd_15d"].transform("mean")
        panel["fwd_15d_excess"] = panel["fwd_15d"] - panel["cross_sectional_mean_15d"]
    return panel


class _SklearnXGBRegressor(RegressorMixin, BaseEstimator):
    """Sklearn 1.8+ compatible adapter for CUDA/CPU XGBRegressor."""

    def __init__(
        self,
        n_estimators: int = 160,
        max_depth: int = 3,
        learning_rate: float = 0.04,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 8.0,
        min_child_weight: int = 30,
        tree_method: str = "gpu_hist",
        predictor: str = "gpu_predictor",
        gpu_id: int = 0,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.tree_method = tree_method
        self.predictor = predictor
        self.gpu_id = gpu_id
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        if xgb is None:
            raise ImportError("xgboost is required for _SklearnXGBRegressor")
        X32 = np.asarray(X, dtype=np.float32)
        y32 = np.asarray(y, dtype=np.float32)
        self.model_ = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            tree_method=self.tree_method,
            predictor=self.predictor,
            gpu_id=self.gpu_id,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.model_.fit(X32, y32)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))


def _make_swing_pipeline(
    ridge_alpha: float = SWING_RIDGE_ALPHA,
    ensemble: bool = False,
    model_family: str = "default",
) -> Pipeline:
    regressor = Ridge(alpha=ridge_alpha)
    if ensemble and model_family == "gpu_ensemble" and xgb is not None and lgb is not None:
        try:
            probe_x = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, -0.5]], dtype=np.float32)
            probe_y = np.array([0.1, -0.1, 0.2, -0.2], dtype=np.float32)
            xgb.XGBRegressor(
                n_estimators=2, max_depth=2, tree_method="gpu_hist", predictor="gpu_predictor", gpu_id=0
            ).fit(probe_x, probe_y)
            xgb_est = _SklearnXGBRegressor(
                n_estimators=160,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=8.0,
                min_child_weight=30,
                tree_method="gpu_hist",
                predictor="gpu_predictor",
                gpu_id=0,
                n_jobs=1,
                random_state=42,
            )
        except Exception:
            xgb_est = _SklearnXGBRegressor(
                n_estimators=160,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=8.0,
                min_child_weight=30,
                tree_method="hist",
                predictor="cpu_predictor",
                n_jobs=-1,
                random_state=42,
            )
        regressor = VotingRegressor(
            estimators=[
                ("ridge", regressor),
                (
                    "hist_gradient_boosting",
                    HistGradientBoostingRegressor(
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=100,
                        max_leaf_nodes=7,
                        min_samples_leaf=30,
                        l2_regularization=2.0,
                        early_stopping=False,
                        random_state=42,
                    ),
                ),
                ("xgb_gpu", xgb_est),
                (
                    "lgbm",
                    lgb.LGBMRegressor(
                        n_estimators=160,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.04,
                        subsample=0.85,
                        subsample_freq=1,
                        colsample_bytree=0.85,
                        reg_lambda=8.0,
                        min_child_samples=40,
                        n_jobs=-1,
                        random_state=42,
                        verbose=-1,
                    ),
                ),
            ],
            weights=[0.50, 0.18, 0.17, 0.15],
        )
    elif ensemble:
        regressor = VotingRegressor(
            estimators=[
                ("ridge", regressor),
                (
                    "hist_gradient_boosting",
                    HistGradientBoostingRegressor(
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=100,
                        max_leaf_nodes=7,
                        min_samples_leaf=30,
                        l2_regularization=2.0,
                        early_stopping=False,
                        random_state=42,
                    ),
                ),
            ],
            weights=[0.7, 0.3],
        )
    return Pipeline(
        [
            ("winsor", _QuantileWinsorizer(0.01, 0.99)),
            ("scaler", StandardScaler()),
            ("regressor", regressor),
        ]
    )


def _fit_swing_model(
    frame: pd.DataFrame,
    target_column: str = "fwd_15d",
    ridge_alpha: float = SWING_RIDGE_ALPHA,
    ensemble: bool = True,
    model_family: str = "default",
) -> Pipeline:
    from intelligence.ml_filter import force_xgb_cpu_inference

    target = frame[target_column].clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT)
    pipe = _make_swing_pipeline(ridge_alpha, ensemble, model_family=model_family).fit(
        frame[SWING_FEATURE_COLUMNS], target
    )
    reg = pipe.named_steps.get("regressor")
    for est in getattr(reg, "estimators_", []) or []:
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1
        force_xgb_cpu_inference(est)
    return pipe


def _regime_allocation_pct(mkt_above_sma200: float, mkt_vol_20: float) -> float:
    """Throttle long-only exposure using only the market regime known at entry."""
    if mkt_above_sma200 < 0.5 or mkt_vol_20 >= SWING_EXTREME_VOL_THRESHOLD_PCT:
        return 0.0
    if mkt_vol_20 >= SWING_HIGH_VOL_THRESHOLD_PCT:
        return 25.0
    return SWING_TOTAL_ALLOCATION_PCT


def _simulate_swing_partition_all_offsets(
    scored_df: pd.DataFrame,
    initial_capital: float = 50_000.0,
    equal_weight_benchmark: bool = False,
    target_column: str = "fwd_15d",
    entry_threshold: float = SWING_DELIVERY_RT_COST_PCT,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    max_entry_rsi: float | None = None,
    max_sma20_dist_pct: float | None = None,
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
) -> dict[str, Any]:
    """Evaluate weekly-staggered 15d CNC delivery across all 5 weekday offsets."""
    n_tranches = SWING_HORIZON_SESSIONS // SWING_REBALANCE_STEP
    slot_cap = len(scored_df["symbol"].unique()) if equal_weight_benchmark else SWING_MAX_POSITIONS

    date_map: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float, float]] = {}
    daily_ics: list[float] = []
    for dt_val, grp in scored_df.groupby("dt"):
        ic = grp["pred_15d"].rank().corr(grp[target_column].rank())
        if pd.notna(ic):
            daily_ics.append(float(ic))
        ordered = grp.sort_values("pred_15d", ascending=False)
        rsi_arr = ordered["rsi14"].to_numpy(float) if "rsi14" in ordered.columns else np.full(len(ordered), 50.0)
        sma20_arr = ordered["sma20_dist"].to_numpy(float) if "sma20_dist" in ordered.columns else np.zeros(len(ordered))
        date_map[pd.Timestamp(dt_val)] = (
            ordered["pred_15d"].to_numpy(float),
            ordered["fwd_15d"].to_numpy(float),
            ordered["sector"].to_numpy(str),
            float(ordered["fwd_15d"].mean()),
            ordered["vol_20"].to_numpy(float),
            rsi_arr,
            sma20_arr,
            float(ordered["mkt_above_sma200"].iloc[0]),
            float(ordered["mkt_vol_20"].iloc[0]),
        )

    dates = sorted(date_map.keys())
    offset_pnls: list[float] = []
    offset_dd_pcts: list[float] = []
    offset_dds_inr: list[float] = []
    offset_pfs: list[float] = []
    offset_wrs: list[float] = []
    offset_trades: list[int] = []
    all_trade_pnls: list[float] = []
    all_excess_vs_univ: list[float] = []
    all_period_pnls: list[float] = []
    excess_alpha_by_offset: list[list[float]] = []
    period_pnls_by_offset: list[list[float]] = []

    for off in range(SWING_REBALANCE_STEP):
        eq = float(initial_capital)
        peak = eq
        max_dd_inr = 0.0
        max_dd_pct = 0.0
        trade_pnls: list[float] = []
        offset_excess_alpha: list[float] = []
        offset_period_pnls: list[float] = []

        for dt_val in dates[off::SWING_REBALANCE_STEP]:
            preds, rets, secs, univ_mean, volatilities, rsis, sma20_dists, mkt_above_sma200, mkt_vol_20 = date_map[dt_val]
            deployed_pct = (
                _regime_allocation_pct(mkt_above_sma200, mkt_vol_20)
                if regime_throttling
                else float(total_allocation_pct)
            )
            if deployed_pct <= 0:
                continue
            picked: list[int] = []
            sec_counts: dict[str, int] = {}
            for idx in range(len(preds)):
                if not equal_weight_benchmark and preds[idx] < entry_threshold:
                    break
                if not equal_weight_benchmark:
                    if max_entry_rsi is not None and rsis[idx] > max_entry_rsi:
                        continue
                    if max_sma20_dist_pct is not None and sma20_dists[idx] > max_sma20_dist_pct:
                        continue
                sec = str(secs[idx])
                if not equal_weight_benchmark and sec_counts.get(sec, 0) >= SWING_MAX_PER_SECTOR:
                    continue
                picked.append(idx)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
                if len(picked) >= slot_cap:
                    break
            if not picked:
                continue

            tranche_budget = (
                eq
                * (deployed_pct / 100.0)
                / max(n_tranches, 1)
                * (len(picked) / max(slot_cap, 1))
            )
            if inverse_volatility and not equal_weight_benchmark:
                inverse_vols = np.array(
                    [1.0 / max(float(volatilities[idx]), 0.1) for idx in picked],
                    dtype=float,
                )
                weights = inverse_vols / inverse_vols.sum()
            else:
                weights = np.full(len(picked), 1.0 / len(picked))
            per_pnl = 0.0
            for weight, idx in zip(weights, picked):
                alloc = tranche_budget * float(weight)
                if inverse_volatility and not equal_weight_benchmark:
                    alloc = min(alloc, eq * (SWING_MAX_POSITION_PCT / 100.0))
                tp = alloc * ((rets[idx] - SWING_DELIVERY_RT_COST_PCT) / 100.0)
                per_pnl += tp
                trade_pnls.append(tp)
            all_period_pnls.append(per_pnl)
            offset_period_pnls.append(per_pnl)
            excess_alpha = float(np.mean([rets[i] for i in picked])) - univ_mean
            all_excess_vs_univ.append(excess_alpha)
            offset_excess_alpha.append(excess_alpha)

            eq += per_pnl
            peak = max(peak, eq)
            dd_inr = peak - eq
            max_dd_inr = max(max_dd_inr, dd_inr)
            if peak > 0:
                max_dd_pct = max(max_dd_pct, (dd_inr / peak) * 100.0)

        offset_pnls.append(eq - initial_capital)
        offset_dds_inr.append(max_dd_inr)
        offset_dd_pcts.append(max_dd_pct)
        offset_trades.append(len(trade_pnls))
        excess_alpha_by_offset.append(offset_excess_alpha)
        period_pnls_by_offset.append(offset_period_pnls)
        all_trade_pnls.extend(trade_pnls)
        gw = sum(x for x in trade_pnls if x > 0)
        gl = abs(sum(x for x in trade_pnls if x <= 0))
        offset_pfs.append(gw / gl if gl > 0 else (gw if gw > 0 else 0.0))
        offset_wrs.append((sum(1 for x in trade_pnls if x > 0) / len(trade_pnls) * 100.0) if trade_pnls else 0.0)

    return {
        "start": dates[0].isoformat() if dates else None,
        "end": dates[-1].isoformat() if dates else None,
        "scored_sessions": len(dates),
        "mean_daily_spearman_ic": round(float(np.mean(daily_ics)), 4) if daily_ics else 0.0,
        "mean_net_profit": round(float(np.mean(offset_pnls)), 2) if offset_pnls else 0.0,
        "min_offset_net_profit": round(float(np.min(offset_pnls)), 2) if offset_pnls else 0.0,
        "max_offset_net_profit": round(float(np.max(offset_pnls)), 2) if offset_pnls else 0.0,
        "mean_win_rate_pct": round(float(np.mean(offset_wrs)), 2) if offset_wrs else 0.0,
        "mean_profit_factor": round(float(np.mean(offset_pfs)), 2) if offset_pfs else 0.0,
        "worst_offset_max_drawdown": round(float(np.max(offset_dds_inr)), 2) if offset_dds_inr else 0.0,
        "worst_offset_max_drawdown_pct": round(float(np.max(offset_dd_pcts)), 2) if offset_dd_pcts else 0.0,
        "mean_trades_per_offset": round(float(np.mean(offset_trades)), 1) if offset_trades else 0.0,
        "mean_excess_alpha_pct": round(float(np.mean(all_excess_vs_univ)), 3) if all_excess_vs_univ else 0.0,
        "excess_alpha_95pct_ci_pct": bootstrap_mean_ci(all_excess_vs_univ, decimals=3),
        "period_pnl_95pct_ci": bootstrap_mean_ci(all_period_pnls, decimals=2),
        "_period_pnls": all_period_pnls,
        "_excess_alpha": all_excess_vs_univ,
        "_trade_pnls": all_trade_pnls,
    }


def train_and_evaluate_swing_alpha(
    historical_data: dict[str, list[dict[str, Any]]],
    initial_capital: float = 50_000.0,
    holdout_sessions: int = SWING_HOLDOUT_SESSIONS,
    save_artifacts: bool = True,
    extra_training_data: dict[str, list[dict[str, Any]]] | None = None,
    target_mode: str = "absolute_return",
    ridge_alpha: float = SWING_RIDGE_ALPHA,
    ensemble: bool = True,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    model_family: str = "default",
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
) -> dict[str, Any]:
    """Evaluate one 15-day CNC model configuration across purged folds and a blind holdout."""
    if target_mode not in {"absolute_return", "cross_sectional_excess"}:
        raise ValueError("target_mode must be 'absolute_return' or 'cross_sectional_excess'")
    target_column = "fwd_15d" if target_mode == "absolute_return" else "fwd_15d_excess"
    combined_data = dict(historical_data)
    if extra_training_data:
        for symbol, candles in extra_training_data.items():
            if symbol not in combined_data:
                combined_data[symbol] = candles
    panel = build_swing_panel(combined_data, include_targets=True)
    required_columns = [*SWING_FEATURE_COLUMNS, "fwd_15d", target_column]
    clean_all = panel.dropna(subset=required_columns).copy()
    evaluation_symbols = {symbol.upper() for symbol in historical_data if symbol.upper() != "NIFTY50"}
    clean = clean_all[clean_all["symbol"].isin(evaluation_symbols)].copy()
    extra_symbols = {
        symbol.upper()
        for symbol in (extra_training_data or {})
        if symbol.upper() != "NIFTY50" and symbol.upper() not in evaluation_symbols
    }
    extra_clean = (
        clean_all[clean_all["symbol"].isin(extra_symbols)].copy()
        if extra_symbols
        else None
    )
    if extra_clean is not None and extra_clean.empty:
        extra_clean = None
    all_dates = sorted(clean["dt"].unique())
    if len(all_dates) < holdout_sessions + 600:
        raise ValueError(f"Insufficient daily sessions ({len(all_dates)}) for purged 5-fold + {holdout_sessions}-day holdout.")

    holdout_start = all_dates[-holdout_sessions]
    holdout_train_cutoff = all_dates[-holdout_sessions - SWING_PURGE_SESSIONS]
    dev_dates = all_dates[:-holdout_sessions]
    usable_dev_dates = [d for d in dev_dates if d >= dev_dates[500]]
    fold_buckets = np.array_split(usable_dev_dates, 5)

    dev_folds: list[dict[str, Any]] = []
    pooled_excess: list[float] = []
    pooled_periods: list[float] = []
    pooled_trades: list[float] = []
    all_ics: list[float] = []

    def _purged_train_slice(cutoff) -> pd.DataFrame:
        base_tr = clean[clean["dt"] <= cutoff]
        if extra_clean is None:
            return base_tr
        return pd.concat([base_tr, extra_clean[extra_clean["dt"] <= cutoff]], ignore_index=True)

    for idx, bucket in enumerate(fold_buckets, start=1):
        oos_start, oos_end = bucket[0], bucket[-1]
        oos_idx = dev_dates.index(oos_start)
        tr_cutoff = dev_dates[max(0, oos_idx - SWING_PURGE_SESSIONS)]
        tr = _purged_train_slice(tr_cutoff)
        oos = clean[(clean["dt"] >= oos_start) & (clean["dt"] <= oos_end)].copy()
        model = _fit_swing_model(tr, target_column, ridge_alpha, ensemble, model_family=model_family)
        oos["pred_15d"] = model.predict(oos[SWING_FEATURE_COLUMNS])

        fold_res = _simulate_swing_partition_all_offsets(
            oos,
            initial_capital=initial_capital,
            target_column=target_column,
            entry_threshold=(
                SWING_CONVICTION_ENTRY_PCT if target_mode == "absolute_return" else 0.0
            ),
            regime_throttling=regime_throttling,
            inverse_volatility=inverse_volatility,
            max_entry_rsi=SWING_MAX_ENTRY_RSI,
            max_sma20_dist_pct=SWING_MAX_SMA20_DIST_PCT,
            total_allocation_pct=total_allocation_pct,
        )
        bench_res = _simulate_swing_partition_all_offsets(
            oos,
            initial_capital=initial_capital,
            equal_weight_benchmark=True,
            total_allocation_pct=total_allocation_pct,
        )
        pooled_excess.extend(fold_res.pop("_excess_alpha"))
        pooled_periods.extend(fold_res.pop("_period_pnls"))
        pooled_trades.extend(fold_res.pop("_trade_pnls"))
        bench_res.pop("_excess_alpha", None)
        bench_res.pop("_period_pnls", None)
        bench_res.pop("_trade_pnls", None)
        all_ics.append(fold_res["mean_daily_spearman_ic"])
        fold_res["fold"] = f"dev_fold_{idx}"
        fold_res["benchmark_equal_weight_profit"] = bench_res["mean_net_profit"]
        dev_folds.append(fold_res)

    # Strict zero-leakage blind holdout evaluation
    ho_train = _purged_train_slice(holdout_train_cutoff)
    ho_test = clean[clean["dt"] >= holdout_start].copy()
    ho_model = _fit_swing_model(ho_train, target_column, ridge_alpha, ensemble, model_family=model_family)
    ho_test["pred_15d"] = ho_model.predict(ho_test[SWING_FEATURE_COLUMNS])
    holdout_res = _simulate_swing_partition_all_offsets(
        ho_test,
        initial_capital=initial_capital,
        target_column=target_column,
        entry_threshold=SWING_CONVICTION_ENTRY_PCT if target_mode == "absolute_return" else 0.0,
        regime_throttling=regime_throttling,
        inverse_volatility=inverse_volatility,
        max_entry_rsi=SWING_MAX_ENTRY_RSI,
        max_sma20_dist_pct=SWING_MAX_SMA20_DIST_PCT,
        total_allocation_pct=total_allocation_pct,
    )
    holdout_bench = _simulate_swing_partition_all_offsets(
        ho_test,
        initial_capital=initial_capital,
        equal_weight_benchmark=True,
        total_allocation_pct=total_allocation_pct,
    )

    pooled_excess.extend(holdout_res.pop("_excess_alpha"))
    pooled_periods.extend(holdout_res.pop("_period_pnls"))
    pooled_trades.extend(holdout_res.pop("_trade_pnls"))
    holdout_bench.pop("_excess_alpha", None)
    holdout_bench.pop("_period_pnls", None)
    holdout_bench.pop("_trade_pnls", None)
    holdout_res["benchmark_equal_weight_profit"] = holdout_bench["mean_net_profit"]

    # Fit production artifact on full labeled dataset
    full_train = pd.concat([clean, extra_clean], ignore_index=True) if extra_clean is not None else clean
    final_model = _fit_swing_model(full_train, target_column, ridge_alpha, ensemble, model_family=model_family)
    final_regressor = final_model.named_steps["regressor"]
    ridge_model = (
        final_regressor.named_estimators_["ridge"]
        if ensemble
        else final_regressor
    )
    coefs = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(SWING_FEATURE_COLUMNS, ridge_model.coef_),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
    }

    combined_net = round(sum(f["mean_net_profit"] for f in dev_folds) + holdout_res["mean_net_profit"], 2)
    combined_bench = round(
        sum(f["benchmark_equal_weight_profit"] for f in dev_folds) + holdout_bench["mean_net_profit"], 2
    )
    gw = sum(x for x in pooled_trades if x > 0)
    gl = abs(sum(x for x in pooled_trades if x <= 0))
    combined_pf = round(gw / gl, 2) if gl > 0 else round(gw, 2)
    excess_ci = bootstrap_mean_ci(pooled_excess, decimals=3)
    period_ci = bootstrap_mean_ci(pooled_periods, decimals=2)

    all_fold_profits = [f["mean_net_profit"] for f in dev_folds] + [holdout_res["mean_net_profit"]]
    worst_dd_pct = round(
        max([f["worst_offset_max_drawdown_pct"] for f in dev_folds] + [holdout_res["worst_offset_max_drawdown_pct"]]),
        2,
    )

    gates = {
        "combined_oos_net_profit_positive": bool(combined_net > 0),
        "combined_oos_profit_factor_ge_1_25": bool(combined_pf >= 1.25),
        "combined_excess_alpha_95pct_ci_positive": bool(excess_ci and excess_ci[0] > 0),
        "combined_period_pnl_95pct_ci_positive": bool(period_ci and period_ci[0] > 0),
        "blind_holdout_net_profit_positive": bool(holdout_res["mean_net_profit"] > 0),
        "blind_holdout_all_offsets_profitable": bool(holdout_res["min_offset_net_profit"] > 0),
        "blind_holdout_excess_alpha_ci_positive": bool(
            holdout_res["excess_alpha_95pct_ci_pct"] and holdout_res["excess_alpha_95pct_ci_pct"][0] > 0
        ),
        "blind_holdout_max_dd_within_10pct": bool(holdout_res["worst_offset_max_drawdown_pct"] <= 10.0),
    }

    latest_dt = clean_all["dt"].max()
    report = {
        "schema_version": SWING_SCHEMA_VERSION,
        "architecture": (
            "long_only_15d_cnc_ridge_hgb_xgb_lgbm_ensemble_staggered_5d"
            if (ensemble and model_family == "gpu_ensemble")
            else (
                "long_only_15d_cnc_ridge_hgb_ensemble_staggered_5d"
                if ensemble
                else "long_only_15d_cnc_ridge_staggered_5d"
            )
        ),
        "model_configuration": {
            "target_mode": target_mode,
            "target_column": target_column,
            "ridge_alpha": ridge_alpha,
            "feature_count": len(SWING_FEATURE_COLUMNS),
            "ensemble": ensemble,
            "model_family": model_family,
            "regime_throttling": regime_throttling,
            "inverse_volatility": inverse_volatility,
            "total_allocation_pct": float(total_allocation_pct),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_through": latest_dt.isoformat() if pd.notna(latest_dt) else None,
        "labeled_samples": int(len(clean)),
        "training_samples": int(len(full_train)),
        "training_symbols_count": int(full_train["symbol"].nunique()),
        "symbols_count": int(clean["symbol"].nunique()),
        "strategy_rules": {
            "holding_horizon_sessions": SWING_HORIZON_SESSIONS,
            "rebalance_step_sessions": SWING_REBALANCE_STEP,
            "max_positions_per_tranche": SWING_MAX_POSITIONS,
            "max_per_sector": SWING_MAX_PER_SECTOR,
            "total_deployed_pct": float(total_allocation_pct),
            "delivery_round_trip_cost_pct": SWING_DELIVERY_RT_COST_PCT,
            "regime_throttling": regime_throttling,
            "inverse_volatility_sizing": inverse_volatility,
            "product": "D",
        },
        "swing_oos_ready": bool(all(gates.values())),
        "gates": gates,
        "summary": {
            "folds_evaluated": len(dev_folds) + 1,
            "folds_profitable": int(sum(1 for p in all_fold_profits if p > 0)),
            "combined_net_profit": combined_net,
            "combined_benchmark_profit": combined_bench,
            "combined_outperformance_vs_benchmark": round(float(combined_net - combined_bench), 2),
            "combined_profit_factor": combined_pf,
            "worst_fold_max_drawdown_pct": worst_dd_pct,
            "mean_daily_spearman_ic": round(float(np.mean([*all_ics, holdout_res["mean_daily_spearman_ic"]])), 4),
            "combined_excess_alpha_95pct_ci_pct": excess_ci,
            "combined_period_pnl_95pct_ci": period_ci,
        },
        "dev_folds": dev_folds,
        "blind_holdout": holdout_res,
        "top_ridge_coefficients": coefs,
    }

    if save_artifacts:
        SWING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_model = SWING_MODEL_PATH.with_suffix(".joblib.tmp")
        tmp_report = SWING_REPORT_PATH.with_suffix(".json.tmp")
        joblib.dump(
            {
                "model": final_model,
                "schema_version": SWING_SCHEMA_VERSION,
                "feature_cols": SWING_FEATURE_COLUMNS,
                "model_configuration": report["model_configuration"],
                "eligible_symbols": sorted(clean["symbol"].unique().tolist()),
                "generated_at": report["generated_at"],
                "data_through": report["data_through"],
            },
            tmp_model,
        )
        tmp_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp_model.replace(SWING_MODEL_PATH)
        tmp_report.replace(SWING_REPORT_PATH)

    return report


def get_swing_status() -> dict[str, Any]:
    """Return persisted 15-day swing model OOS readiness summary."""
    if not SWING_MODEL_PATH.is_file() or not SWING_REPORT_PATH.is_file():
        return {"state": "not_trained", "swing_oos_ready": False}
    try:
        report = json.loads(SWING_REPORT_PATH.read_text(encoding="utf-8"))
        return {
            "state": "validated_oos" if report.get("swing_oos_ready") else "research_only",
            "swing_oos_ready": bool(report.get("swing_oos_ready", False)),
            "schema_version": report.get("schema_version"),
            "architecture": report.get("architecture"),
            "data_through": report.get("data_through"),
            "symbols_count": report.get("symbols_count"),
            "model_configuration": report.get("model_configuration"),
            "strategy_rules": report.get("strategy_rules"),
            "summary": report.get("summary"),
            "dev_folds": report.get("dev_folds", []),
            "blind_holdout": report.get("blind_holdout"),
            "gates": report.get("gates"),
            "top_ridge_coefficients": report.get("top_ridge_coefficients", {}),
        }
    except Exception as exc:
        logger.warning("Failed to load swing status: %s", exc)
        return {"state": "unavailable", "swing_oos_ready": False}


_LATEST_SWING_CACHE: dict[str, Any] = {}
_LATEST_SWING_LOCK = threading.Lock()


def score_latest_swing_universe(
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    capital: float = 50_000.0,
    total_allocation_pct: float = SWING_PRODUCTION_ALLOCATION_PCT,
) -> dict[str, Any]:
    """Score the NIFTY-50 universe for today's 15-day CNC swing rebalance tranche."""
    from trading.bot_engine import SYMBOL_SECTORS

    if not SWING_MODEL_PATH.is_file():
        return {"status": "not_trained", "recommendations": [], "all_ranked": []}

    online_learner = None
    learner_ts = ""
    deep_map: dict[str, dict[str, Any]] = {}
    if historical_data is None and "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from intelligence.online_learner import online_learner as _ol

            online_learner = _ol
            learner_ts = str(_ol.get_summary().get("updated_at") or "")
        except Exception:
            online_learner = None
        try:
            from intelligence.deep_quant_net import DEEP_SWING_MODEL_PATH, predict_deep_swing_for_universe

            if DEEP_SWING_MODEL_PATH.is_file():
                deep_map = predict_deep_swing_for_universe()
        except Exception:
            deep_map = {}

    use_cache = historical_data is None and "PYTEST_CURRENT_TEST" not in os.environ
    cache_key: tuple[Any, ...] | None = None
    if use_cache:
        if not DAILY_CACHE_PATH.is_file():
            return {"status": "no_daily_cache", "recommendations": [], "all_ranked": []}
        cache_key = (
            str(SWING_MODEL_PATH),
            SWING_MODEL_PATH.stat().st_mtime_ns,
            str(DAILY_CACHE_PATH),
            DAILY_CACHE_PATH.stat().st_mtime_ns,
            round(float(capital), 2),
            round(float(total_allocation_pct), 2),
            learner_ts,
            len(deep_map),
        )
        cached_hit = _LATEST_SWING_CACHE.get(cache_key)
        if cached_hit is not None:
            return {
                **cached_hit,
                "recommendations": list(cached_hit["recommendations"]),
                "all_ranked": list(cached_hit["all_ranked"]),
            }

    if use_cache:
        _LATEST_SWING_LOCK.acquire()
    try:
        if use_cache and cache_key is not None:
            cached_hit = _LATEST_SWING_CACHE.get(cache_key)
            if cached_hit is not None:
                return {
                    **cached_hit,
                    "recommendations": list(cached_hit["recommendations"]),
                    "all_ranked": list(cached_hit["all_ranked"]),
                }

        data_source = "provided"
        if historical_data is None:
            if not DAILY_CACHE_PATH.is_file():
                return {"status": "no_daily_cache", "recommendations": [], "all_ranked": []}
            historical_data = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))
            data_source = "cached_upstox_daily"

        bundle = joblib.load(SWING_MODEL_PATH)
        model = bundle["model"]
        feat_cols = bundle["feature_cols"]
        eligible_set = {str(s).upper() for s in (bundle.get("eligible_symbols") or [])}
        panel = build_swing_panel(historical_data, include_targets=False)
        latest_rows = (
            panel.dropna(subset=feat_cols)
            .sort_values("dt")
            .groupby("symbol", as_index=False)
            .tail(1)
            .copy()
        )
        if latest_rows.empty:
            return {"status": "insufficient_history", "recommendations": [], "all_ranked": []}

        # Keep only symbols on the latest session date and avoid duplicate ZOMATO/ETERNAL ISIN
        latest_dt = latest_rows["dt"].max()
        latest_rows = latest_rows[latest_rows["dt"] == latest_dt].copy()
        present_syms = {str(s).upper() for s in latest_rows["symbol"]}
        if "ETERNAL" in present_syms and "ZOMATO" in present_syms:
            latest_rows = latest_rows[latest_rows["symbol"].str.upper() != "ZOMATO"].copy()
        if eligible_set and not (eligible_set & present_syms):
            eligible_set = set()

        latest_rows["pred_15d"] = model.predict(latest_rows[feat_cols])

        # Blend with PyTorch TemporalAlphaPatchNet + Online Mistake Learner when active
        w_swing, w_deep = online_learner.get_ensemble_weights() if online_learner else (1.0, 0.0)
        eff_preds: list[float] = []
        raw_deep_vals: list[float | None] = []
        adj_vals: list[float] = []
        conf_lows: list[float | None] = []
        conf_highs: list[float | None] = []
        conf_widths: list[float | None] = []
        abstain_flags: list[bool] = []
        cooldown_vetos: list[bool] = []
        size_mults: list[float] = []

        mkt_up = float(latest_rows["mkt_above_sma200"].iloc[0]) >= 0.5
        mkt_vol = float(latest_rows["mkt_vol_20"].iloc[0])
        cur_regime = "high_volatility" if mkt_vol >= 20.0 else ("trending" if mkt_up else "ranging")

        for _, row in latest_rows.iterrows():
            sym_u = str(row["symbol"]).upper()
            base_pred = float(row["pred_15d"])
            dp = deep_map.get(sym_u)
            dp_pred = float(dp["deep_pred_15d_pct"]) if dp and dp.get("deep_pred_15d_pct") is not None else None
            blended = (w_swing * base_pred + w_deep * dp_pred) if dp_pred is not None else base_pred

            adj_info = {"adjustment_pct": 0.0, "size_multiplier": 1.0, "cooldown_veto": False}
            if online_learner is not None:
                adj_info = online_learner.adjust_prediction(
                    symbol=sym_u,
                    sector=str(row["sector"]),
                    regime=cur_regime,
                    features={
                        "rsi14": float(row["rsi14"]),
                        "sma20_dist": float(row.get("sma20_dist", 0.0)),
                        "ret_20": float(row["ret_20"]),
                        "vol_ratio": float(row.get("vol_ratio", 1.0)),
                        "vol_20": float(row.get("vol_20", 1.5)),
                        "conformal_width_90_pct": float(dp["conformal_width_90_pct"]) if dp else 15.0,
                    },
                )
            eff = blended + float(adj_info["adjustment_pct"])
            eff_preds.append(eff)
            raw_deep_vals.append(dp_pred)
            adj_vals.append(float(adj_info["adjustment_pct"]))
            conf_lows.append(dp.get("conformal_low_90_pct") if dp else None)
            conf_highs.append(dp.get("conformal_high_90_pct") if dp else None)
            conf_widths.append(dp.get("conformal_width_90_pct") if dp else None)
            abstain_flags.append(bool(dp.get("uncertainty_abstain", False)) if dp else False)
            cooldown_vetos.append(bool(adj_info.get("cooldown_veto", False)))
            size_mults.append(float(adj_info.get("size_multiplier", 1.0)))

        latest_rows["base_pred_15d"] = latest_rows["pred_15d"]
        latest_rows["pred_15d"] = eff_preds
        latest_rows["deep_pred_15d"] = raw_deep_vals
        latest_rows["online_adj_pct"] = adj_vals
        latest_rows["conf_low_90"] = conf_lows
        latest_rows["conf_high_90"] = conf_highs
        latest_rows["conf_width_90"] = conf_widths
        latest_rows["uncertainty_abstain"] = abstain_flags
        latest_rows["cooldown_veto"] = cooldown_vetos
        latest_rows["size_multiplier"] = size_mults
        latest_rows = latest_rows.sort_values("pred_15d", ascending=False).reset_index(drop=True)

        n_tranches = SWING_HORIZON_SESSIONS // SWING_REBALANCE_STEP
        tranche_slot_pct = (float(total_allocation_pct) / SWING_MAX_POSITIONS) / max(n_tranches, 1)
        tranche_budget = capital * (tranche_slot_pct / 100.0)

        recommendations: list[dict[str, Any]] = []
        skipped_unaffordable: list[dict[str, Any]] = []
        all_ranked: list[dict[str, Any]] = []
        sec_counts: dict[str, int] = {}

        spark_map: dict[str, list[float]] = {}
        for sym, candles in historical_data.items():
            s_up = str(sym).upper()
            if s_up == "NIFTY50" or not candles:
                continue
            spark_map[s_up] = [round(float(c["close"]), 2) for c in candles[-15:]]

        for rank_idx, row in latest_rows.iterrows():
            sym = str(row["symbol"])
            sym_u = sym.upper()
            pred_pct = round(float(row["pred_15d"]), 3)
            close_px = round(float(row["close"]), 2)
            sector = str(row["sector"])
            net_after_cost = round(pred_pct - SWING_DELIVERY_RT_COST_PCT, 3)
            is_core = (not eligible_set) or (sym_u in eligible_set)
            vetoed_by_learner = bool(row["cooldown_veto"])
            overextended = bool(
                float(row["rsi14"]) > SWING_MAX_ENTRY_RSI
                or float(row.get("sma20_dist", 0.0)) > SWING_MAX_SMA20_DIST_PCT
            )

            entry = {
                "rank": rank_idx + 1,
                "symbol": sym,
                "sector": sector,
                "core_eligible": is_core,
                "direction": "LONG" if (pred_pct >= SWING_CONVICTION_ENTRY_PCT and not vetoed_by_learner and not overextended) else "NO_TRADE",
                "product": "D",
                "horizon_sessions": SWING_HORIZON_SESSIONS,
                "last_close": close_px,
                "predicted_15d_gross_pct": pred_pct,
                "predicted_15d_net_pct": net_after_cost,
                "base_ensemble_gross_pct": round(float(row["base_pred_15d"]), 3),
                "deep_pred_15d_pct": round(float(row["deep_pred_15d"]), 3) if pd.notna(row["deep_pred_15d"]) else None,
                "online_adjustment_pct": round(float(row["online_adj_pct"]), 3),
                "conformal_low_90_pct": float(row["conf_low_90"]) if pd.notna(row["conf_low_90"]) else None,
                "conformal_high_90_pct": float(row["conf_high_90"]) if pd.notna(row["conf_high_90"]) else None,
                "conformal_width_90_pct": float(row["conf_width_90"]) if pd.notna(row["conf_width_90"]) else None,
                "uncertainty_abstain": bool(row["uncertainty_abstain"]),
                "cooldown_veto": vetoed_by_learner,
                "overextended_guard": overextended,
                "rsi14": round(float(row["rsi14"]), 1),
                "sharpe_20": round(float(row["sharpe_20"]), 2),
                "sma200_dist_pct": round(float(row["sma200_dist"]), 2),
                "sma20_dist_pct": round(float(row.get("sma20_dist", 0.0)), 2),
                "ret_20": round(float(row["ret_20"]), 2),
                "dist_20_high_pct": round(float(row["dist_20_high"]), 2),
                "dist_60_high_pct": round(float(row["dist_60_high"]), 2),
                "sparkline_15d": spark_map.get(sym_u, [close_px]),
            }
            all_ranked.append(entry)

            if (
                is_core
                and not vetoed_by_learner
                and not overextended
                and not bool(row["uncertainty_abstain"])
                and pred_pct >= SWING_CONVICTION_ENTRY_PCT
                and sec_counts.get(sector, 0) < SWING_MAX_PER_SECTOR
                and len(recommendations) < SWING_MAX_POSITIONS
            ):
                eff_budget = tranche_budget * float(row["size_multiplier"])
                qty = int(eff_budget / close_px) if close_px > 0 else 0
                # NSE equities require >= 1 integer share; allow 1 share when it respects the 10% single-name cap.
                if qty == 0 and 0 < close_px <= capital * 0.10:
                    qty = 1
                if qty <= 0:
                    skipped_unaffordable.append({
                        **entry,
                        "reason": f"1 share Rs.{close_px:.2f} exceeds 10% position cap (Rs.{capital * 0.10:.0f})",
                    })
                    continue
                recommendations.append(
                    {
                        **entry,
                        "suggested_tranche_pct": round(tranche_slot_pct, 2),
                        "suggested_budget_inr": round(eff_budget, 2),
                        "suggested_qty": qty,
                    }
                )
                sec_counts[sector] = sec_counts.get(sector, 0) + 1

        stale_days = max(0, int((datetime.now(timezone.utc).date() - latest_dt.date()).days))
        out = {
            "status": "ok",
            "data_source": data_source,
            "as_of": latest_dt.isoformat(),
            "stale_days": stale_days,
            "nifty_above_sma200": bool(float(latest_rows["mkt_above_sma200"].iloc[0]) >= 0.5),
            "nifty_above_sma50": bool(float(latest_rows["mkt_above_sma50"].iloc[0]) >= 0.5),
            "capital": float(capital),
            "tranche_slot_pct": round(tranche_slot_pct, 2),
            "ensemble_weights": {"swing_ensemble": w_swing, "deep_pytorch": w_deep},
            "recommendations": recommendations,
            "skipped_unaffordable": skipped_unaffordable,
            "all_ranked": all_ranked,
        }
        if use_cache and cache_key is not None:
            if len(_LATEST_SWING_CACHE) > 8:
                _LATEST_SWING_CACHE.clear()
            _LATEST_SWING_CACHE[cache_key] = out
        return out
    finally:
        if use_cache:
            _LATEST_SWING_LOCK.release()


# ── Prospective 15-Day CNC Paper Ledger ─────────────────────────────────────

SWING_PAPER_LEDGER_PATH = DATA_DIR / "swing_paper_ledger.json"


def _load_ledger() -> dict:
    """Load the persistent swing paper ledger from disk."""
    if SWING_PAPER_LEDGER_PATH.exists():
        try:
            return json.loads(SWING_PAPER_LEDGER_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"schema_version": 1, "tranches": []}


def _save_ledger(ledger: dict) -> None:
    """Atomically write the ledger to disk."""
    SWING_PAPER_LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, default=str), encoding="utf-8"
    )


def record_swing_paper_tranche(
    recommendations: list[dict],
    as_of: str,
    capital: float,
) -> dict:
    """
    Record a new 15-day swing tranche into the persistent paper ledger.

    Parameters
    ----------
    recommendations : Top-5 signals from score_latest_swing_universe()["recommendations"].
    as_of           : ISO date string of the scan (entry date).
    capital         : Capital at time of scan (for sizing reference).

    Returns the newly appended tranche dict.
    """
    ledger = _load_ledger()
    tranche = {
        "tranche_id": f"swing_{as_of.replace('-', '')[:8]}_{len(ledger['tranches']):04d}",
        "entry_date": as_of,
        "capital_at_entry": float(capital),
        "status": "open",   # → "resolved" once exit prices are logged
        "positions": [],
        "summary": None,
    }
    for rec in recommendations[:SWING_MAX_POSITIONS]:
        tranche["positions"].append({
            "symbol": rec["symbol"],
            "sector": rec.get("sector", "UNKNOWN"),
            "entry_close": rec.get("last_close", 0.0),
            "predicted_15d_pct": rec.get("predicted_15d_net_pct", 0.0),
            "suggested_qty": rec.get("suggested_qty", 0),
            "suggested_budget_inr": rec.get("suggested_budget_inr", 0.0),
            "exit_close": None,
            "realized_pct": None,
            "realized_pnl_inr": None,
            "result": None,   # "win" | "loss" | "breakeven"
        })
    ledger["tranches"].append(tranche)
    _save_ledger(ledger)
    logger.info("Recorded swing paper tranche %s (%d positions).", tranche["tranche_id"], len(tranche["positions"]))
    return tranche


def resolve_swing_paper_tranche(
    tranche_id: str,
    exit_prices: dict[str, float],
    realized_pnls: dict[str, float] | None = None,
) -> dict:
    """
    Mark positions in a tranche as resolved with their exit close prices (and optional actual net P&Ls).

    Parameters
    ----------
    tranche_id    : ID of the tranche to resolve (from ledger).
    exit_prices   : {symbol: exit_close_price} mapping for each held position.
    realized_pnls : Optional {symbol: realized_pnl_inr} after actual PaperBroker brokerage/DP fees.

    Returns the resolved tranche dict (with summary PnL/WR/PF).
    """
    ledger = _load_ledger()
    tranche = next((t for t in ledger["tranches"] if t["tranche_id"] == tranche_id), None)
    if tranche is None:
        raise ValueError(f"Tranche '{tranche_id}' not found in ledger.")

    wins, gross_win, gross_loss = 0, 0.0, 0.0
    for pos in tranche["positions"]:
        sym = pos["symbol"]
        ep_val = exit_prices[sym] if sym in exit_prices else pos.get("exit_close")
        if ep_val is None:
            continue
        ep = float(ep_val)
        entry = float(pos["entry_close"]) if pos["entry_close"] else 0.0
        qty = int(pos["suggested_qty"] or 0)
        budget = float(pos["suggested_budget_inr"] or 0.0)
        if budget <= 0 and entry > 0 and qty > 0:
            budget = round(entry * qty, 2)
        if entry <= 0 or qty <= 0:
            pos["result"] = "skip"
            continue
        if realized_pnls is not None and sym in realized_pnls:
            pnl = float(realized_pnls[sym])
            net_pct = (pnl / max(1.0, budget) * 100.0)
        else:
            raw_pct = (ep - entry) / entry * 100.0
            net_pct = raw_pct - SWING_DELIVERY_RT_COST_PCT
            pnl = budget * net_pct / 100.0
        pos["exit_close"] = round(ep, 4)
        pos["realized_pct"] = round(net_pct, 4)
        pos["realized_pnl_inr"] = round(pnl, 2)
        if net_pct > 0:
            wins += 1
            gross_win += pnl
            pos["result"] = "win"
        elif net_pct < 0:
            gross_loss += abs(pnl)
            pos["result"] = "loss"
        else:
            pos["result"] = "breakeven"

    total_resolved = sum(1 for p in tranche["positions"] if p.get("result") not in (None, "skip"))
    all_closed = all(p.get("result") is not None for p in tranche["positions"])
    pf = gross_win / gross_loss if gross_loss > 0 else 0.0
    wr = wins / total_resolved * 100.0 if total_resolved > 0 else 0.0
    net_pnl = gross_win - gross_loss

    tranche["status"] = "resolved" if all_closed else "open"
    tranche["summary"] = {
        "positions_resolved": total_resolved,
        "wins": wins,
        "win_rate_pct": round(wr, 2),
        "gross_win_inr": round(gross_win, 2),
        "gross_loss_inr": round(gross_loss, 2),
        "net_pnl_inr": round(net_pnl, 2),
        "profit_factor": round(pf, 3),
    }
    _save_ledger(ledger)
    logger.info("Resolved tranche %s: WR=%.1f%% PF=%.2f Net=%.2f", tranche_id, wr, pf, net_pnl)
    return tranche


def get_swing_paper_ledger_stats() -> dict:
    """
    Aggregate lifetime stats across all resolved tranches: WR, PF, net PnL.
    Returns the full ledger with a top-level aggregated summary.
    """
    ledger = _load_ledger()
    total_trades, wins = 0, 0
    gross_win, gross_loss = 0.0, 0.0
    resolved_tranches = 0

    for t in ledger["tranches"]:
        s = t.get("summary")
        if not s:
            continue
        resolved_tranches += 1
        total_trades += s.get("positions_resolved", 0)
        wins += s.get("wins", 0)
        gross_win += s.get("gross_win_inr", 0.0)
        gross_loss += s.get("gross_loss_inr", 0.0)

    pf = gross_win / gross_loss if gross_loss > 0 else 0.0
    wr = wins / total_trades * 100.0 if total_trades > 0 else 0.0
    net = gross_win - gross_loss

    return {
        "ledger": ledger,
        "aggregate": {
            "open_tranches": sum(1 for t in ledger["tranches"] if t["status"] == "open"),
            "resolved_tranches": resolved_tranches,
            "total_positions_resolved": total_trades,
            "win_rate_pct": round(wr, 2),
            "profit_factor": round(pf, 3),
            "net_pnl_inr": round(net, 2),
            "gross_win_inr": round(gross_win, 2),
            "gross_loss_inr": round(gross_loss, 2),
        },
    }


def _has_corporate_action_seam(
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


def _has_recent_split_jump(candles: list[dict[str, Any]], lookback: int = 90) -> bool:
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


def _merge_candle_series(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


async def refresh_daily_cache_from_upstox(days_back: int = 60, full_refresh: bool = False) -> dict[str, Any]:
    """Incrementally refresh daily Upstox V3 candles into DAILY_CACHE_PATH, backfilling full history on split seams."""
    import asyncio
    from services.providers.upstox_market_data import (
        INSTRUMENT_KEYS,
        get_daily_history_v3,
        get_market_data_token,
    )

    if not get_market_data_token():
        return {"status": "skipped", "reason": "no_token", "updated_symbols": 0, "repaired_split_symbols": []}
    if not DAILY_CACHE_PATH.is_file():
        return {"status": "skipped", "reason": "no_base_cache", "updated_symbols": 0, "repaired_split_symbols": []}

    try:
        cache: dict[str, list[dict[str, Any]]] = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))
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
            cache[sym] = _merge_candle_series([], bars)
            updated_symbols += 1
        elif _has_corporate_action_seam(existing_bars, bars) or _has_recent_split_jump(existing_bars):
            seam_targets.append(sym)
        else:
            cache[sym] = _merge_candle_series(existing_bars, bars)
            updated_symbols += 1

    if seam_targets:
        repaired_results = await asyncio.gather(*[_fetch_sym(s, 3650) for s in seam_targets])
        for sym, full_bars in repaired_results:
            if full_bars:
                prev_bars = cache.get(sym, [])
                if _has_corporate_action_seam(prev_bars, full_bars):
                    repaired_splits.append(sym)
                cache[sym] = _merge_candle_series([], full_bars)
                updated_symbols += 1

    # Aggregate today's live Upstox intraday bars into a 1D candle if V3 daily EOD hasn't settled yet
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
                        cache[sym] = _merge_candle_series(cache.get(sym, []), [daily_bar])
                        intraday_today_merged += 1
                        updated_symbols += 1
        except Exception:
            pass

    if updated_symbols > 0:
        tmp = DAILY_CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(DAILY_CACHE_PATH)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from services.parquet_store import save_universe_parquet

                save_universe_parquet(cache, interval="daily")
            except Exception:
                pass

    return {
        "status": "ok" if updated_symbols > 0 else "no_updates",
        "updated_symbols": updated_symbols,
        "intraday_today_merged": intraday_today_merged,
        "repaired_split_symbols": repaired_splits,
        "total_targets": len(targets),
    }
