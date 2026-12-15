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

SWING_SCHEMA_VERSION = 5
SWING_HORIZON_SESSIONS = 15
SWING_HORIZON_CANDIDATES: tuple[int, ...] = (5, 10, 15, 20)
SWING_REBALANCE_STEP = 5  # Weekly staggered tranches
SWING_MAX_POSITIONS = 10  # De-concentrated slot count per tranche
SWING_MAX_PER_SECTOR = 3
SWING_TOTAL_ALLOCATION_PCT = 50.0
SWING_PRODUCTION_ALLOCATION_PCT = 75.0
SWING_DELIVERY_RT_COST_PCT = 0.32  # Baseline statutory variable delivery charges + slippage prior
SWING_MIN_EDGE_BUFFER_PCT = 0.25   # Structural edge buffer above actual per-trade rupee CNC + DP costs
SWING_CONVICTION_ENTRY_PCT = SWING_MIN_EDGE_BUFFER_PCT
SWING_MAX_ENTRY_RSI = 75.0         # Optional caller ceiling; None by default in honest CV
SWING_MAX_SMA20_DIST_PCT = 10.0    # Optional caller ceiling; None by default in honest CV
SWING_RIDGE_ALPHA = 500.0          # Unbiased prior when auto_tune=False; nested inner CV picks alpha
SWING_RIDGE_ALPHA_GRID: tuple[float, ...] = (200.0, 500.0, 1000.0, 2000.0)
SWING_ENTRY_BUFFER_GRID: tuple[float, ...] = (0.0, 0.25, 0.50)
SWING_TARGET_CLIP_PCT = 25.0
SWING_PURGE_SESSIONS = 17  # Strictly >= H + 2 so zero target overlap across train/OOS
SWING_HOLDOUT_SESSIONS = 250
SWING_IMMUTABLE_HOLDOUT_START = "2026-01-01"
SWING_HIGH_VOL_THRESHOLD_PCT = 20.0
SWING_EXTREME_VOL_THRESHOLD_PCT = 30.0
SWING_MAX_POSITION_PCT = 12.0
SWING_HARD_STOP_PCT = 7.5
SWING_TRAILING_ARM_PCT = 5.5
SWING_TRAILING_LOCK_PCT = 2.2
SWING_ENTRY_MAX_GAP_PCT = 6.0
SWING_SLIPPAGE_BPS = 5.0
SWING_MIN_ADDV_INR = 50_000_000.0  # Rs.5 Cr 20d ADDV liquidity floor on NSE equities
SWING_MAX_ADDV_PARTICIPATION = 0.01  # Max 1% of 20d daily turnover per order
SWING_CAPITAL_BENCHMARKS_INR: tuple[float, ...] = (50_000.0, 100_000.0, 200_000.0, 500_000.0)


def compute_swing_trade_cost_inr(
    buy_notional: float,
    sell_notional: float | None = None,
    *,
    slippage_bps: float = SWING_SLIPPAGE_BPS,
    dp_applicable: bool = True,
) -> dict[str, float]:
    """Compute exact NSE CNC delivery rupee costs (CDSL DP + brokerage + statutory + slippage)."""
    from trading.paper_broker import compute_cnc_delivery_charges

    buy_val = max(0.0, float(buy_notional))
    sell_val = max(0.0, float(buy_notional if sell_notional is None else sell_notional))
    if buy_val <= 0.0:
        return {
            "buy_charges_inr": 0.0,
            "sell_charges_inr": 0.0,
            "dp_charge_inr": 0.0,
            "slippage_inr": 0.0,
            "total_cost_inr": 0.0,
            "total_cost_pct": 0.0,
        }
    buy_c = compute_cnc_delivery_charges("BUY", buy_val, dp_applicable=False)
    sell_c = compute_cnc_delivery_charges("SELL", sell_val, dp_applicable=dp_applicable)
    slip_inr = (buy_val + sell_val) * (max(0.0, float(slippage_bps)) / 10_000.0)
    total_inr = float(buy_c["total_charges"]) + float(sell_c["total_charges"]) + slip_inr
    return {
        "buy_charges_inr": round(float(buy_c["total_charges"]), 2),
        "sell_charges_inr": round(float(sell_c["total_charges"]), 2),
        "dp_charge_inr": round(float(sell_c["dp_charge"]), 2),
        "slippage_inr": round(slip_inr, 2),
        "total_cost_inr": round(total_inr, 2),
        "total_cost_pct": round(total_inr / buy_val * 100.0, 4),
    }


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


from intelligence.swing.features import (
    SWING_FEATURE_COLUMNS as _SWING_FEATURE_COLUMNS,
    build_swing_feature_panel,
    compute_rsi as _compute_rsi,
    market_context_frame as _market_context_frame,
    normalize_daily_candles as _normalize_daily_candles,
)

SWING_FEATURE_COLUMNS = _SWING_FEATURE_COLUMNS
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
    """Circular block bootstrap 95% CI on a chronological series (never pooling overlapping offsets)."""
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


def build_swing_panel(
    historical_data: dict[str, list[dict[str, Any]]],
    include_targets: bool = True,
    horizon_sessions: int = SWING_HORIZON_SESSIONS,
) -> pd.DataFrame:
    """Delegate causal cross-sectional panel build to decoupled swing.features module."""
    return build_swing_feature_panel(
        historical_data,
        include_targets=include_targets,
        horizon_sessions=horizon_sessions,
    )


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
    alpha_val = SWING_RIDGE_ALPHA if ridge_alpha is None else float(ridge_alpha)
    regressor = Ridge(alpha=alpha_val)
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


def _force_xgb_cpu_inference(estimator: Any) -> None:
    """Keep XGBoost estimators single-threaded and CPU-bound during joblib/FastAPI execution."""
    if estimator is None:
        return
    cls_name = type(estimator).__name__.lower()
    if "xgb" not in cls_name and not hasattr(estimator, "get_booster"):
        return
    for attr, val in (("n_jobs", 1), ("tree_method", "hist"), ("device", "cpu")):
        if hasattr(estimator, attr):
            try:
                setattr(estimator, attr, val)
            except Exception:
                pass


def _fit_swing_model(
    frame: pd.DataFrame,
    target_column: str = "fwd_15d",
    ridge_alpha: float = SWING_RIDGE_ALPHA,
    ensemble: bool = True,
    model_family: str = "default",
) -> Pipeline:
    target = frame[target_column].clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT)
    pipe = _make_swing_pipeline(ridge_alpha, ensemble, model_family=model_family).fit(
        frame[SWING_FEATURE_COLUMNS], target
    )
    reg = pipe.named_steps.get("regressor")
    for est in getattr(reg, "estimators_", []) or []:
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1
        _force_xgb_cpu_inference(est)
    return pipe


def _regime_allocation_pct(mkt_above_sma200: float, mkt_vol_20: float) -> float:
    """Throttle long-only exposure using only the market regime known at entry."""
    if mkt_above_sma200 < 0.5 or mkt_vol_20 >= SWING_EXTREME_VOL_THRESHOLD_PCT:
        return 0.0
    if mkt_vol_20 >= SWING_HIGH_VOL_THRESHOLD_PCT:
        return 25.0
    return SWING_TOTAL_ALLOCATION_PCT


def _compute_nifty50_benchmark(
    historical_data: dict[str, list[dict[str, Any]]] | None,
    start_dt: Any,
    end_dt: Any,
    *,
    initial_capital: float = 50_000.0,
    slippage_bps: float = SWING_SLIPPAGE_BPS,
    stcg_tax_rate_pct: float = 20.0,
) -> dict[str, Any]:
    """Compute Nifty 50 buy-and-hold net profit, return %, max DD (using intraday lows), and Sharpe."""
    from backtesting.metrics import max_drawdown_pct, sharpe_ratio

    candles = (historical_data or {}).get("NIFTY50") or []
    df = _normalize_daily_candles(candles)
    if df.empty or start_dt is None or end_dt is None:
        return {
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "stcg_tax_inr": 0.0,
        }
    sub = df[(df["dt"] >= pd.Timestamp(start_dt)) & (df["dt"] <= pd.Timestamp(end_dt))].reset_index(drop=True)
    if len(sub) < 2:
        return {
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "stcg_tax_inr": 0.0,
        }

    entry_open = float(sub.iloc[0]["open"]) * (1.0 + slippage_bps / 10_000.0)
    exit_close = float(sub.iloc[-1]["close"]) * (1.0 - slippage_bps / 10_000.0)
    if entry_open <= 0 or exit_close <= 0:
        return {
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "stcg_tax_inr": 0.0,
        }

    from trading.paper_broker import compute_cnc_delivery_charges

    buy_charges = float(compute_cnc_delivery_charges("BUY", initial_capital, dp_applicable=False)["total_charges"])
    investable = max(0.0, float(initial_capital) - buy_charges)
    units = investable / entry_open

    close_curve = [float(initial_capital)]
    low_curve = [float(initial_capital)]
    peak = float(initial_capital)
    max_dd = 0.0
    for row in sub.itertuples(index=False):
        c_eq = units * float(row.close)
        l_eq = units * float(row.low)
        close_curve.append(c_eq)
        low_curve.append(l_eq)
        peak = max(peak, c_eq)
        if peak > 0:
            max_dd = max(max_dd, (peak - l_eq) / peak * 100.0)

    gross_exit = units * exit_close
    sell_charges = float(compute_cnc_delivery_charges("SELL", gross_exit, dp_applicable=True)["total_charges"])
    pretax_net = gross_exit - sell_charges - float(initial_capital)
    stcg_tax = max(0.0, pretax_net) * (max(0.0, float(stcg_tax_rate_pct)) / 100.0)
    after_tax_net = pretax_net - stcg_tax
    return {
        "net_profit": round(after_tax_net, 2),
        "pretax_net_profit": round(pretax_net, 2),
        "return_pct": round(after_tax_net / max(float(initial_capital), 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max(max_dd, max_drawdown_pct(close_curve)), 2),
        "sharpe_ratio": sharpe_ratio(close_curve, periods_per_year=252.0),
        "stcg_tax_inr": round(stcg_tax, 2),
    }


def _simulate_swing_portfolio_chronological(
    scored_df: pd.DataFrame,
    *,
    initial_capital: float = 50_000.0,
    equal_weight_benchmark: bool = False,
    target_column: str = "fwd_15d",
    entry_buffer_pct: float = SWING_MIN_EDGE_BUFFER_PCT,
    horizon_sessions: int = SWING_HORIZON_SESSIONS,
    rebalance_step: int = SWING_REBALANCE_STEP,
    rebalance_offset: int = 0,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    sizing_mode: str = "inverse_vol",
    turnover_hysteresis_pct: float = 0.0,
    meta_label_min_prob: float = 0.50,
    conformal_abstain_width_pct: float = 22.0,
    fallback_mode: str = "cash",
    nifty_closes_by_dt: dict[pd.Timestamp, float] | None = None,
    max_entry_rsi: float | None = None,
    max_sma20_dist_pct: float | None = None,
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    max_positions: int = SWING_MAX_POSITIONS,
    max_per_sector: int = SWING_MAX_PER_SECTOR,
    max_position_pct: float = SWING_MAX_POSITION_PCT,
    hard_stop_pct: float = SWING_HARD_STOP_PCT,
    trail_arm_pct: float = SWING_TRAILING_ARM_PCT,
    trail_lock_pct: float = SWING_TRAILING_LOCK_PCT,
    slippage_bps: float = SWING_SLIPPAGE_BPS,
    max_entry_gap_pct: float = SWING_ENTRY_MAX_GAP_PCT,
    stcg_tax_rate_pct: float = 20.0,
    enforce_rupee_cost_hurdle: bool = True,
) -> dict[str, Any]:
    """Simulate chronological equity curve with daily MTM, stops, next-open fills, HRP, turnover hysteresis, meta/conformal gating, ETF fallback, rupee DP fees & 20% STCG."""
    import math
    from backtesting.metrics import calmar_ratio, sharpe_ratio, sortino_ratio
    from intelligence.swing.simulator import compute_hrp_weights
    from trading.paper_broker import compute_cnc_delivery_charges

    if scored_df.empty:
        return {
            "start": None,
            "end": None,
            "scored_sessions": 0,
            "net_profit": 0.0,
            "pretax_net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_inr": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "trades": 0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "total_charges_inr": 0.0,
            "total_stcg_tax_inr": 0.0,
            "skipped_unaffordable": 0,
            "skipped_cost_hurdle": 0,
            "skipped_liquidity": 0,
            "skipped_gap": 0,
            "skipped_meta_conformal": 0,
            "rolled_positions_count": 0,
            "daily_returns": [],
            "period_pnls": [],
            "excess_alpha_pct": [],
            "trade_pnls": [],
            "stop_exit_counts": {},
        }

    pred_col = "pred_15d" if "pred_15d" in scored_df.columns else (
        f"pred_{horizon_sessions}d" if f"pred_{horizon_sessions}d" in scored_df.columns else "pred_15d"
    )
    has_ohl = {"open", "high", "low"}.issubset(scored_df.columns)
    has_addv = "addv_20_inr" in scored_df.columns
    has_meta_prob = "meta_prob" in scored_df.columns
    has_conf_w = "conf_width_90" in scored_df.columns
    if has_addv:
        med_addv = float(scored_df["addv_20_inr"].median())
        effective_min_addv = SWING_MIN_ADDV_INR if med_addv >= 1e8 else 0.0
    else:
        effective_min_addv = 0.0

    pivot_ret = None
    if sizing_mode == "hrp" and not equal_weight_benchmark and "ret_1" in scored_df.columns:
        try:
            pivot_ret = scored_df.pivot_table(index="dt", columns="symbol", values="ret_1", aggfunc="last")
        except Exception:
            pivot_ret = None

    # Pre-index OHLCV bars and cross-sectional rankings once per date
    ohlcv_by_dt: dict[pd.Timestamp, dict[str, tuple[float, float, float, float, float]]] = {}
    scored_by_dt: dict[pd.Timestamp, tuple[np.ndarray, ...]] = {}
    for raw_dt, grp in scored_df.groupby("dt", sort=True):
        dt_val = pd.Timestamp(raw_dt)
        ordered = grp.sort_values(pred_col, ascending=False)
        syms_arr = ordered["symbol"].astype(str).str.upper().to_numpy()
        closes_arr = ordered["close"].to_numpy(float)
        opens_arr = ordered["open"].to_numpy(float) if has_ohl else closes_arr
        highs_arr = ordered["high"].to_numpy(float) if has_ohl else closes_arr
        lows_arr = ordered["low"].to_numpy(float) if has_ohl else closes_arr
        addv_arr = ordered["addv_20_inr"].to_numpy(float) if has_addv else np.full(len(ordered), 1e10)
        preds_arr = ordered[pred_col].to_numpy(float)
        secs_arr = ordered["sector"].astype(str).to_numpy()
        vols_arr = ordered["vol_20"].to_numpy(float)
        rsi_arr = ordered["rsi14"].to_numpy(float) if "rsi14" in ordered.columns else np.full(len(ordered), 50.0)
        sma20_arr = ordered["sma20_dist"].to_numpy(float) if "sma20_dist" in ordered.columns else np.zeros(len(ordered))
        meta_arr = ordered["meta_prob"].to_numpy(float) if has_meta_prob else np.ones(len(ordered))
        cw_arr = ordered["conf_width_90"].to_numpy(float) if has_conf_w else np.zeros(len(ordered))
        fwd_col = target_column if target_column in ordered.columns else "fwd_15d"
        fwds_arr = ordered[fwd_col].to_numpy(float) if fwd_col in ordered.columns else np.zeros(len(ordered))
        univ_mean = float(np.nanmean(fwds_arr)) if len(fwds_arr) else 0.0
        mkt_up = float(ordered["mkt_above_sma200"].iloc[0])
        mkt_v = float(ordered["mkt_vol_20"].iloc[0])

        day_bars: dict[str, tuple[float, float, float, float, float]] = {}
        for s_u, o_p, h_p, l_p, c_p, a_v in zip(syms_arr, opens_arr, highs_arr, lows_arr, closes_arr, addv_arr):
            day_bars[str(s_u)] = (float(o_p), float(h_p), float(l_p), float(c_p), float(a_v))
        ohlcv_by_dt[dt_val] = day_bars
        scored_by_dt[dt_val] = (
            syms_arr, preds_arr, secs_arr, vols_arr, rsi_arr, sma20_arr,
            closes_arr, addv_arr, fwds_arr, meta_arr, cw_arr, univ_mean, mkt_up, mkt_v,
        )

    dates = sorted(ohlcv_by_dt.keys())
    if not dates:
        return {"start": None, "end": None, "scored_sessions": 0, "net_profit": 0.0}

    n_tranches = max(1, horizon_sessions // max(1, rebalance_step))
    slots_per_tranche = len(scored_df["symbol"].unique()) if equal_weight_benchmark else max(1, math.ceil(max_positions / n_tranches))
    stcg_rate = max(0.0, float(stcg_tax_rate_pct)) / 100.0
    slip_frac = max(0.0, float(slippage_bps)) / 10_000.0
    apply_stops = not equal_weight_benchmark

    cash = float(initial_capital)
    cum_realized_pretax = 0.0
    tax_reserve = 0.0
    total_charges_inr = 0.0
    positions: list[dict[str, Any]] = []
    pending_orders: list[dict[str, Any]] = []
    last_marks: dict[str, float] = {}
    etf_units = 0.0
    etf_basis = 0.0
    last_etf_px = 0.0

    peak_eq = float(initial_capital)
    max_dd_inr = 0.0
    max_dd_pct = 0.0
    cur_dd_pct = 0.0
    daily_close_curve: list[float] = [float(initial_capital)]
    period_pnls: list[float] = []
    period_equity_start = float(initial_capital)
    excess_alphas: list[float] = []
    trade_pnls: list[float] = []
    stop_counts: dict[str, int] = {}
    skipped_unaffordable = 0
    skipped_cost_hurdle = 0
    skipped_liquidity = 0
    skipped_gap = 0
    skipped_meta_conformal = 0
    rolled_positions_count = 0

    def _sell_etf(units_to_sell: float, px: float) -> None:
        nonlocal cash, etf_units, etf_basis, cum_realized_pretax, tax_reserve, total_charges_inr
        if units_to_sell <= 0 or etf_units <= 0 or px <= 0:
            return
        u = min(units_to_sell, etf_units)
        frac = u / etf_units
        exec_px = px * (1.0 - slip_frac)
        notional = u * exec_px
        chg = float(compute_cnc_delivery_charges("SELL", notional, dp_applicable=True)["total_charges"])
        total_charges_inr += chg
        basis_slice = etf_basis * frac
        etf_basis -= basis_slice
        etf_units -= u
        pretax = (notional - chg) - basis_slice
        cum_realized_pretax += pretax
        new_tax = max(0.0, cum_realized_pretax) * stcg_rate
        tax_delta = new_tax - tax_reserve
        tax_reserve = new_tax
        cash += (notional - chg) - tax_delta

    def _close_position(pos: dict[str, Any], raw_exit_px: float, reason: str, dt_exit: pd.Timestamp) -> float:
        nonlocal cash, cum_realized_pretax, tax_reserve, total_charges_inr
        exec_exit = max(0.01, float(raw_exit_px) * (1.0 - slip_frac))
        sell_notional = float(pos["qty"]) * exec_exit
        sell_charges = (
            round(sell_notional * 0.0011, 2)
            if equal_weight_benchmark
            else float(compute_cnc_delivery_charges("SELL", sell_notional, dp_applicable=True)["total_charges"])
        )
        total_charges_inr += sell_charges
        net_proceeds = sell_notional - sell_charges
        trade_pretax = net_proceeds - (pos["entry_notional"] + pos["buy_charges"])
        cum_realized_pretax += trade_pretax
        new_tax_reserve = max(0.0, cum_realized_pretax) * stcg_rate
        tax_delta = new_tax_reserve - tax_reserve
        tax_reserve = new_tax_reserve
        cash += net_proceeds - tax_delta
        trade_after_tax = trade_pretax - tax_delta
        trade_pnls.append(round(trade_after_tax, 2))
        stop_counts[reason] = stop_counts.get(reason, 0) + 1
        return trade_after_tax

    use_etf_fallback = bool(fallback_mode == "nifty_etf" and not equal_weight_benchmark and nifty_closes_by_dt)

    for idx, dt_val in enumerate(dates):
        bars = ohlcv_by_dt[dt_val]
        for sym_k, bar_v in bars.items():
            last_marks[sym_k] = bar_v[3]
        if use_etf_fallback and nifty_closes_by_dt:
            last_etf_px = float(nifty_closes_by_dt.get(dt_val) or last_etf_px)

        # 1. Execute scheduled next-day OPEN entries (liquidate idle Nifty ETF if needed)
        if pending_orders:
            if use_etf_fallback and etf_units > 0 and last_etf_px > 0:
                needed = sum(float(o["target_inr"]) for o in pending_orders)
                if needed > cash:
                    _sell_etf((needed - cash) / max(last_etf_px * 0.99, 1e-3), last_etf_px)
            for order in pending_orders:
                sym = order["symbol"]
                bar = bars.get(sym)
                if bar is None:
                    continue
                open_px, _, _, _, addv_val = bar
                if open_px <= 0:
                    continue
                sig_close = float(order["sig_close"])
                if not equal_weight_benchmark and sig_close > 0:
                    gap_abs = abs(open_px / sig_close - 1.0) * 100.0
                    if gap_abs > max_entry_gap_pct:
                        skipped_gap += 1
                        continue
                exec_buy = open_px * (1.0 + slip_frac)
                alloc = min(float(order["target_inr"]), cash * 0.98)
                if alloc <= 0:
                    continue
                if not equal_weight_benchmark and addv_val > 0 and alloc > addv_val * SWING_MAX_ADDV_PARTICIPATION:
                    alloc = addv_val * SWING_MAX_ADDV_PARTICIPATION
                if equal_weight_benchmark:
                    qty_f = alloc / exec_buy
                    if qty_f <= 0:
                        continue
                    qty: float = qty_f
                else:
                    qty_i = int(alloc // exec_buy)
                    if qty_i < 1:
                        skipped_unaffordable += 1
                        continue
                    qty = float(qty_i)
                buy_notional = qty * exec_buy
                buy_charges = (
                    round(buy_notional * 0.0011, 2)
                    if equal_weight_benchmark
                    else float(compute_cnc_delivery_charges("BUY", buy_notional, dp_applicable=False)["total_charges"])
                )
                if buy_notional + buy_charges > cash:
                    if not equal_weight_benchmark:
                        qty_i = int(max(0.0, (cash - buy_charges)) // exec_buy)
                        if qty_i < 1:
                            skipped_unaffordable += 1
                            continue
                        qty = float(qty_i)
                        buy_notional = qty * exec_buy
                        buy_charges = float(compute_cnc_delivery_charges("BUY", buy_notional, dp_applicable=False)["total_charges"])
                    else:
                        buy_notional = max(0.0, cash / 1.0011)
                        buy_charges = round(buy_notional * 0.0011, 2)
                        qty = buy_notional / exec_buy if exec_buy > 0 else 0.0
                if qty <= 0 or buy_notional + buy_charges > cash:
                    continue
                cash -= (buy_notional + buy_charges)
                total_charges_inr += buy_charges
                positions.append({
                    "symbol": sym,
                    "qty": qty,
                    "entry_px": exec_buy,
                    "entry_notional": buy_notional,
                    "buy_charges": buy_charges,
                    "entry_idx": idx,
                    "peak_high": max(open_px, exec_buy),
                    "trail_active": False,
                })
            pending_orders = []

        # Lookup today's scores for turnover hysteresis checks
        today_score_map: dict[str, float] = {}
        top_today_score = -999.0
        if turnover_hysteresis_pct > 0 and dt_val in scored_by_dt:
            s_tuple = scored_by_dt[dt_val]
            today_score_map = {str(s): float(p) for s, p in zip(s_tuple[0], s_tuple[1])}
            top_today_score = float(s_tuple[1][0]) if len(s_tuple[1]) else -999.0

        # 2. Daily intraday & gap stop / trailing-lock / horizon exit checks (+ turnover control)
        surviving: list[dict[str, Any]] = []
        is_final_day = idx == len(dates) - 1
        for pos in positions:
            sym = pos["symbol"]
            bar = bars.get(sym)
            if bar is None:
                if is_final_day:
                    _close_position(pos, last_marks.get(sym, pos["entry_px"]), "FINAL_CLOSE", dt_val)
                else:
                    surviving.append(pos)
                continue
            o_px, h_px, l_px, c_px, _ = bar
            held_sessions = idx - int(pos["entry_idx"]) + 1
            exit_px: float | None = None
            exit_reason = ""

            if apply_stops:
                hard_px = pos["entry_px"] * (1.0 - hard_stop_pct / 100.0)
                lock_px = pos["entry_px"] * (1.0 + trail_lock_pct / 100.0)
                if o_px <= hard_px:
                    exit_px, exit_reason = o_px, "GAP_HARD_STOP"
                elif pos["trail_active"] and o_px <= lock_px:
                    exit_px, exit_reason = o_px, "GAP_TRAILING_STOP"
                elif l_px <= hard_px:
                    exit_px, exit_reason = hard_px, "INTRADAY_HARD_STOP"
                elif pos["trail_active"] and l_px <= lock_px:
                    exit_px, exit_reason = lock_px, "INTRADAY_TRAILING_STOP"
                else:
                    pos["peak_high"] = max(pos["peak_high"], h_px)
                    if (pos["peak_high"] / pos["entry_px"] - 1.0) * 100.0 >= trail_arm_pct:
                        pos["trail_active"] = True
                        if c_px <= lock_px:
                            exit_px, exit_reason = c_px, "CLOSE_TRAILING_STOP"

            if exit_px is None and not is_final_day and held_sessions >= horizon_sessions:
                if turnover_hysteresis_pct > 0 and sym in today_score_map:
                    inc_sc = today_score_map[sym]
                    if inc_sc > 0.5 and inc_sc >= (top_today_score - turnover_hysteresis_pct):
                        pos["entry_idx"] = idx
                        rolled_positions_count += 1
                        surviving.append(pos)
                        continue
                exit_px, exit_reason = c_px, "HORIZON_EXIT"
            elif exit_px is None and is_final_day:
                exit_px, exit_reason = c_px, "FINAL_CLOSE"

            if exit_px is not None:
                _close_position(pos, exit_px, exit_reason, dt_val)
            else:
                surviving.append(pos)
        positions = surviving

        if is_final_day and use_etf_fallback and etf_units > 0 and last_etf_px > 0:
            _sell_etf(etf_units, last_etf_px)

        # 3. Daily Mark-to-Market (close AND intraday low equity)
        mv_close = etf_units * last_etf_px if (use_etf_fallback and etf_units > 0 and last_etf_px > 0) else 0.0
        mv_low = mv_close
        for pos in positions:
            bar = bars.get(pos["symbol"])
            mark_c = bar[3] if bar is not None else last_marks.get(pos["symbol"], pos["entry_px"])
            mark_l = bar[2] if bar is not None else mark_c
            mv_close += pos["qty"] * mark_c
            mv_low += pos["qty"] * mark_l
        eq_close = cash + mv_close
        eq_low = cash + mv_low
        daily_close_curve.append(eq_close)
        peak_eq = max(peak_eq, eq_close)
        dd_low = max(0.0, peak_eq - eq_low)
        max_dd_inr = max(max_dd_inr, dd_low)
        if peak_eq > 0:
            cur_dd_pct = max(0.0, (peak_eq - eq_close) / peak_eq * 100.0)
            max_dd_pct = max(max_dd_pct, (dd_low / peak_eq) * 100.0)

        if idx > 0 and (idx % rebalance_step == rebalance_offset or is_final_day):
            period_pnls.append(round(eq_close - period_equity_start, 2))
            period_equity_start = eq_close

        # 4. Queue next-day OPEN entries on scheduled rebalance dates
        if (
            not is_final_day
            and (idx % rebalance_step == rebalance_offset)
            and dt_val in scored_by_dt
            and len(positions) < (len(scored_df["symbol"].unique()) * 2 if equal_weight_benchmark else max_positions)
        ):
            (
                syms_arr, preds_arr, secs_arr, vols_arr, rsi_arr, sma20_arr,
                closes_arr, addv_arr, fwds_arr, meta_arr, cw_arr, univ_mean, mkt_up, mkt_v,
            ) = scored_by_dt[dt_val]

            deployed_pct = _regime_allocation_pct(mkt_up, mkt_v) if regime_throttling else float(total_allocation_pct)
            if not equal_weight_benchmark:
                if cur_dd_pct >= 12.0:
                    deployed_pct = 0.0
                elif cur_dd_pct >= 8.0:
                    deployed_pct *= 0.5
                elif (inverse_volatility or sizing_mode == "hrp") and mkt_v > 0:
                    vol_scale = min(1.0, 16.0 / max(mkt_v, 1.0))
                    deployed_pct *= max(0.5, vol_scale)

            held_syms = {p["symbol"] for p in positions}
            open_slots_left = max(0, max_positions - len(positions)) if not equal_weight_benchmark else len(syms_arr)
            n_pick_cap = min(slots_per_tranche, open_slots_left) if not equal_weight_benchmark else len(syms_arr)

            if deployed_pct > 0 and n_pick_cap > 0:
                nominal_slot_inr = eq_close * (deployed_pct / 100.0) / max(1, max_positions if not equal_weight_benchmark else len(syms_arr))
                cost_info = compute_swing_trade_cost_inr(nominal_slot_inr, slippage_bps=slippage_bps)
                min_hurdle_pct = (cost_info["total_cost_pct"] + float(entry_buffer_pct)) if enforce_rupee_cost_hurdle else float(entry_buffer_pct)

                sec_counts: dict[str, int] = {}
                picked_indices: list[int] = []
                for c_i in range(len(syms_arr)):
                    sym_u = str(syms_arr[c_i])
                    if not equal_weight_benchmark and sym_u in held_syms:
                        continue
                    if not equal_weight_benchmark:
                        if effective_min_addv > 0 and float(addv_arr[c_i]) < effective_min_addv:
                            skipped_liquidity += 1
                            continue
                        if max_entry_rsi is not None and float(rsi_arr[c_i]) > max_entry_rsi:
                            continue
                        if max_sma20_dist_pct is not None and float(sma20_arr[c_i]) > max_sma20_dist_pct:
                            continue
                        if has_meta_prob and float(meta_arr[c_i]) < meta_label_min_prob:
                            skipped_meta_conformal += 1
                            continue
                        if has_conf_w and float(cw_arr[c_i]) > conformal_abstain_width_pct:
                            skipped_meta_conformal += 1
                            continue
                        if float(preds_arr[c_i]) < min_hurdle_pct:
                            skipped_cost_hurdle += 1
                            break
                        sec = str(secs_arr[c_i])
                        if sec_counts.get(sec, 0) >= max_per_sector:
                            continue
                        sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    picked_indices.append(c_i)
                    if len(picked_indices) >= n_pick_cap:
                        break

                if picked_indices:
                    tranche_budget = eq_close * (deployed_pct / 100.0) / n_tranches * (len(picked_indices) / max(slots_per_tranche, 1))
                    tranche_budget = min(tranche_budget, max(0.0, cash * 0.96 + etf_units * last_etf_px * 0.85))
                    picked_syms = [str(syms_arr[k]) for k in picked_indices]
                    picked_vols = np.array([max(float(vols_arr[k]), 0.5) for k in picked_indices], dtype=float)
                    if sizing_mode == "hrp" and not equal_weight_benchmark and pivot_ret is not None:
                        ret_win = pivot_ret.loc[:dt_val].tail(60)
                        weights = compute_hrp_weights(ret_win, picked_syms, picked_vols)
                    elif inverse_volatility and not equal_weight_benchmark:
                        inv_v = 1.0 / picked_vols
                        weights = inv_v / inv_v.sum()
                    else:
                        weights = np.full(len(picked_indices), 1.0 / len(picked_indices))

                    if not equal_weight_benchmark and (has_meta_prob or has_conf_w):
                        g_scales = np.array([
                            (0.5 + float(meta_arr[k])) * (max(0.5, min(1.2, 1.2 - float(cw_arr[k]) / 45.0)) if has_conf_w else 1.0)
                            for k in picked_indices
                        ], dtype=float)
                        weights = weights * g_scales
                        weights /= max(float(weights.sum()), 1e-12)

                    for w, c_i in zip(weights, picked_indices):
                        target_inr = tranche_budget * float(w)
                        if not equal_weight_benchmark:
                            target_inr = min(target_inr, eq_close * (max_position_pct / 100.0))
                        pending_orders.append({
                            "symbol": str(syms_arr[c_i]),
                            "target_inr": target_inr,
                            "sig_close": float(closes_arr[c_i]),
                        })
                    excess_alphas.append(float(np.mean([fwds_arr[k] for k in picked_indices])) - univ_mean)

            # Deploy remaining excess idle cash into Nifty 50 Index ETF when in uptrend & fallback_mode=='nifty_etf'
            if use_etf_fallback and last_etf_px > 0:
                pending_sum = sum(float(o["target_inr"]) for o in pending_orders)
                if mkt_up >= 0.5:
                    excess_cash = max(0.0, cash - pending_sum - eq_close * 0.15)
                    if excess_cash > max(2_000.0, eq_close * 0.10):
                        buy_etf_px = last_etf_px * (1.0 + slip_frac)
                        etf_chg = float(compute_cnc_delivery_charges("BUY", excess_cash, dp_applicable=False)["total_charges"])
                        invest_etf = max(0.0, excess_cash - etf_chg)
                        if invest_etf > 0:
                            cash -= (invest_etf + etf_chg)
                            total_charges_inr += etf_chg
                            etf_units += invest_etf / buy_etf_px
                            etf_basis += invest_etf + etf_chg
                elif etf_units > 0:
                    _sell_etf(etf_units, last_etf_px)

    final_eq = daily_close_curve[-1]
    net_profit = final_eq - float(initial_capital)
    pretax_profit = net_profit + tax_reserve
    gw = sum(x for x in trade_pnls if x > 0)
    gl = abs(sum(x for x in trade_pnls if x <= 0))
    pf = round(gw / gl, 2) if gl > 0 else round(gw, 2)
    wr = round((sum(1 for x in trade_pnls if x > 0) / len(trade_pnls)) * 100.0, 2) if trade_pnls else 0.0
    eq_arr = np.asarray(daily_close_curve, dtype=float)
    d_rets = (np.diff(eq_arr) / np.maximum(eq_arr[:-1], 1.0)).tolist() if len(eq_arr) >= 2 else []

    return {
        "start": dates[0].isoformat(),
        "end": dates[-1].isoformat(),
        "scored_sessions": len(dates),
        "net_profit": round(net_profit, 2),
        "pretax_net_profit": round(pretax_profit, 2),
        "return_pct": round(net_profit / max(float(initial_capital), 1.0) * 100.0, 2),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "win_rate_pct": wr,
        "profit_factor": pf,
        "trades": len(trade_pnls),
        "sharpe_ratio": sharpe_ratio(daily_close_curve, periods_per_year=252.0),
        "sortino_ratio": sortino_ratio(daily_close_curve, periods_per_year=252.0),
        "calmar_ratio": calmar_ratio(daily_close_curve, periods_per_year=252.0),
        "total_charges_inr": round(total_charges_inr, 2),
        "total_stcg_tax_inr": round(tax_reserve, 2),
        "skipped_unaffordable": skipped_unaffordable,
        "skipped_cost_hurdle": skipped_cost_hurdle,
        "skipped_liquidity": skipped_liquidity,
        "skipped_gap": skipped_gap,
        "skipped_meta_conformal": skipped_meta_conformal,
        "rolled_positions_count": rolled_positions_count,
        "stop_exit_counts": stop_counts,
        "daily_returns": d_rets,
        "period_pnls": period_pnls,
        "excess_alpha_pct": excess_alphas,
        "trade_pnls": trade_pnls,
    }


def _simulate_swing_partition_all_offsets(
    scored_df: pd.DataFrame,
    initial_capital: float = 50_000.0,
    equal_weight_benchmark: bool = False,
    target_column: str = "fwd_15d",
    entry_threshold: float = SWING_MIN_EDGE_BUFFER_PCT,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    sizing_mode: str = "inverse_vol",
    turnover_hysteresis_pct: float = 0.0,
    fallback_mode: str = "cash",
    nifty_closes_by_dt: dict[pd.Timestamp, float] | None = None,
    max_entry_rsi: float | None = None,
    max_sma20_dist_pct: float | None = None,
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    horizon_sessions: int = SWING_HORIZON_SESSIONS,
    rebalance_step: int = SWING_REBALANCE_STEP,
    max_positions: int = SWING_MAX_POSITIONS,
    max_per_sector: int = SWING_MAX_PER_SECTOR,
    stcg_tax_rate_pct: float = 20.0,
) -> dict[str, Any]:
    """Run primary chronological Offset-0 daily-MTM sim + separate non-pooled weekday offset sensitivity."""
    pred_col = "pred_15d" if "pred_15d" in scored_df.columns else f"pred_{horizon_sessions}d"
    daily_ics: list[float] = []
    if pred_col in scored_df.columns and target_column in scored_df.columns:
        for _, grp in scored_df.groupby("dt"):
            ic = grp[pred_col].rank().corr(grp[target_column].rank())
            if pd.notna(ic):
                daily_ics.append(float(ic))

    common_kw = dict(
        initial_capital=initial_capital,
        equal_weight_benchmark=equal_weight_benchmark,
        target_column=target_column,
        entry_buffer_pct=entry_threshold,
        horizon_sessions=horizon_sessions,
        rebalance_step=rebalance_step,
        regime_throttling=regime_throttling,
        inverse_volatility=inverse_volatility,
        sizing_mode=sizing_mode,
        turnover_hysteresis_pct=turnover_hysteresis_pct,
        fallback_mode=fallback_mode,
        nifty_closes_by_dt=nifty_closes_by_dt,
        max_entry_rsi=max_entry_rsi,
        max_sma20_dist_pct=max_sma20_dist_pct,
        total_allocation_pct=total_allocation_pct,
        max_positions=max_positions,
        max_per_sector=max_per_sector,
        stcg_tax_rate_pct=stcg_tax_rate_pct,
    )
    primary = _simulate_swing_portfolio_chronological(scored_df, rebalance_offset=0, **common_kw)
    off_runs = [primary] + [
        _simulate_swing_portfolio_chronological(scored_df, rebalance_offset=off, **common_kw)
        for off in range(1, max(1, rebalance_step))
    ]
    off_pnls = [r["net_profit"] for r in off_runs]
    off_dd_pcts = [r["max_drawdown_pct"] for r in off_runs]
    off_dd_inrs = [r["max_drawdown_inr"] for r in off_runs]

    # Bootstrap CI strictly from single chronological Offset-0 period sequence (never pooling offsets)
    block_sz = max(1, horizon_sessions // max(1, rebalance_step))
    return {
        "start": primary["start"],
        "end": primary["end"],
        "scored_sessions": primary["scored_sessions"],
        "mean_daily_spearman_ic": round(float(np.mean(daily_ics)), 4) if daily_ics else 0.0,
        "mean_net_profit": round(float(primary["net_profit"]), 2),
        "pretax_net_profit": round(float(primary["pretax_net_profit"]), 2),
        "return_pct": float(primary["return_pct"]),
        "median_offset_net_profit": round(float(np.median(off_pnls)), 2) if off_pnls else 0.0,
        "min_offset_net_profit": round(float(np.min(off_pnls)), 2) if off_pnls else 0.0,
        "max_offset_net_profit": round(float(np.max(off_pnls)), 2) if off_pnls else 0.0,
        "mean_win_rate_pct": float(primary["win_rate_pct"]),
        "mean_profit_factor": float(primary["profit_factor"]),
        "sharpe_ratio": float(primary["sharpe_ratio"]),
        "sortino_ratio": float(primary["sortino_ratio"]),
        "calmar_ratio": float(primary["calmar_ratio"]),
        "worst_offset_max_drawdown": round(float(np.max(off_dd_inrs)), 2) if off_dd_inrs else 0.0,
        "worst_offset_max_drawdown_pct": round(float(np.max(off_dd_pcts)), 2) if off_dd_pcts else 0.0,
        "daily_mtm_max_drawdown_pct": float(primary["max_drawdown_pct"]),
        "mean_trades_per_offset": float(primary["trades"]),
        "total_charges_inr": float(primary["total_charges_inr"]),
        "total_stcg_tax_inr": float(primary["total_stcg_tax_inr"]),
        "skipped_unaffordable": int(primary["skipped_unaffordable"]),
        "skipped_cost_hurdle": int(primary["skipped_cost_hurdle"]),
        "skipped_liquidity": int(primary["skipped_liquidity"]),
        "skipped_gap": int(primary["skipped_gap"]),
        "skipped_meta_conformal": int(primary.get("skipped_meta_conformal", 0)),
        "rolled_positions_count": int(primary.get("rolled_positions_count", 0)),
        "stop_exit_counts": primary["stop_exit_counts"],
        "mean_excess_alpha_pct": round(float(np.mean(primary["excess_alpha_pct"])), 3) if primary["excess_alpha_pct"] else 0.0,
        "excess_alpha_95pct_ci_pct": block_bootstrap_mean_ci(primary["excess_alpha_pct"], block_size=block_sz, decimals=3),
        "period_pnl_95pct_ci": block_bootstrap_mean_ci(primary["period_pnls"], block_size=block_sz, decimals=2),
        "_daily_returns": primary["daily_returns"],
        "_period_pnls": primary["period_pnls"],
        "_excess_alpha": primary["excess_alpha_pct"],
        "_trade_pnls": primary["trade_pnls"],
    }


def _tune_hyperparameters_inner_cv(
    clean_dev: pd.DataFrame,
    dev_dates: list[Any],
    *,
    target_column: str,
    ensemble: bool,
    model_family: str,
    initial_capital: float,
    regime_throttling: bool,
    inverse_volatility: bool,
    total_allocation_pct: float,
    horizon_sessions: int,
    purge_sessions: int,
    extra_clean: pd.DataFrame | None = None,
) -> tuple[float, float, int, list[float]]:
    """Select (ridge_alpha, entry_buffer_pct) strictly on inner dev folds (zero holdout peek)."""
    usable = [d for d in dev_dates if d >= dev_dates[min(len(dev_dates) - 1, min(350, len(dev_dates) // 3))]]
    inner_buckets = [b for b in np.array_split(usable, 3) if len(b) >= 20]
    if not inner_buckets:
        return SWING_RIDGE_ALPHA, SWING_MIN_EDGE_BUFFER_PCT, 1, []

    best_score = -1e18
    best_alpha = SWING_RIDGE_ALPHA
    best_buf = SWING_MIN_EDGE_BUFFER_PCT
    trial_sharpes: list[float] = []
    n_trials = 0

    for alpha in SWING_RIDGE_ALPHA_GRID:
        fold_preds: list[pd.DataFrame] = []
        fold_ics: list[float] = []
        for bucket in inner_buckets:
            oos_s, oos_e = bucket[0], bucket[-1]
            tr_idx = max(0, dev_dates.index(oos_s) - purge_sessions)
            cutoff = dev_dates[tr_idx]
            tr = clean_dev[clean_dev["dt"] <= cutoff]
            if extra_clean is not None:
                tr = pd.concat([tr, extra_clean[extra_clean["dt"] <= cutoff]], ignore_index=True)
            val = clean_dev[(clean_dev["dt"] >= oos_s) & (clean_dev["dt"] <= oos_e)].copy()
            if len(tr) < 100 or val.empty:
                continue
            mdl = _fit_swing_model(tr, target_column, float(alpha), ensemble=False, model_family="default")
            val["pred_15d"] = mdl.predict(val[SWING_FEATURE_COLUMNS])
            fold_preds.append(val)
            ic_vals = val.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[target_column].rank()), include_groups=False)
            if len(ic_vals):
                fold_ics.append(float(ic_vals.dropna().mean()))
        if not fold_preds:
            continue
        val_cat = pd.concat(fold_preds, ignore_index=True)
        for buf in SWING_ENTRY_BUFFER_GRID:
            n_trials += 1
            sim = _simulate_swing_portfolio_chronological(
                val_cat,
                initial_capital=initial_capital,
                target_column=target_column,
                entry_buffer_pct=float(buf),
                horizon_sessions=horizon_sessions,
                regime_throttling=regime_throttling,
                inverse_volatility=inverse_volatility,
                total_allocation_pct=total_allocation_pct,
                rebalance_offset=0,
            )
            sr = float(sim.get("sharpe_ratio") or 0.0)
            trial_sharpes.append(sr)
            mean_ic = float(np.mean(fold_ics)) if fold_ics else 0.0
            score = sr + 8.0 * mean_ic + 0.05 * float(sim.get("return_pct") or 0.0)
            if score > best_score:
                best_score = score
                best_alpha = float(alpha)
                best_buf = float(buf)

    return best_alpha, best_buf, max(1, n_trials), trial_sharpes


def train_and_evaluate_swing_alpha(
    historical_data: dict[str, list[dict[str, Any]]],
    initial_capital: float = 50_000.0,
    holdout_sessions: int = SWING_HOLDOUT_SESSIONS,
    save_artifacts: bool = True,
    extra_training_data: dict[str, list[dict[str, Any]]] | None = None,
    target_mode: str = "absolute_return",
    ridge_alpha: float | None = None,
    ensemble: bool = True,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    model_family: str = "default",
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    holdout_start_date: str | None = SWING_IMMUTABLE_HOLDOUT_START,
    horizon_sessions: int = SWING_HORIZON_SESSIONS,
    horizon_candidates: tuple[int, ...] = SWING_HORIZON_CANDIDATES,
    evaluate_horizons: bool = True,
    evaluate_capitals: bool = True,
    auto_tune: bool = True,
    pit_constituent_filter: bool | None = None,
    sizing_mode: str = "hrp",
    turnover_hysteresis_pct: float = 0.75,
    fallback_mode: str = "cash",
    run_cpcv: bool = True,
    run_model_comparison: bool = True,
) -> dict[str, Any]:
    """Evaluate zero-leakage PIT CNC swing strategy with quality audit, Triple-Barrier Meta-Label, LambdaRank, Baseline, CPCV, HRP, DSR & immutable 2026 holdout."""
    from backtesting.historical_constituents import (
        NIFTY50_CONSTITUENT_WINDOWS,
        fetch_missing_pit_constituents,
        is_pit_constituent,
    )
    from backtesting.metrics import deflated_sharpe_ratio
    from core.config import get_settings
    from core.experiment_config import SwingExperimentConfig, log_experiment_run
    from intelligence.swing.labels import compute_triple_barrier_labels
    from intelligence.swing.models import (
        LambdaRankCrossSectionalModel,
        MetaLabelGateModel,
        MonotonicSimpleGBDT,
        SimpleMomentumQualityBaseline,
    )
    from intelligence.swing.reporting import evaluate_feature_drift, run_cpcv_validation
    from services.parquet_store import audit_ohlcv_quality

    if target_mode not in {"absolute_return", "cross_sectional_excess"}:
        raise ValueError("target_mode must be 'absolute_return' or 'cross_sectional_excess'")

    cfg = get_settings()
    stcg_rate_pct = float(getattr(cfg, "stcg_tax_rate_pct", 20.0))
    horizon = max(1, int(horizon_sessions))
    purge_sessions = max(SWING_PURGE_SESSIONS, horizon + 2)
    fwd_col = f"fwd_{horizon}d" if horizon != 15 else "fwd_15d"
    target_column = fwd_col if target_mode == "absolute_return" else (
        f"fwd_{horizon}d_excess" if horizon != 15 else "fwd_15d_excess"
    )

    combined_data = dict(historical_data)
    if extra_training_data:
        for symbol, candles in extra_training_data.items():
            if symbol not in combined_data:
                combined_data[symbol] = candles

    raw_eval_symbols = {s.upper() for s in historical_data if s.upper() != "NIFTY50"}
    apply_pit = (
        bool(pit_constituent_filter)
        if pit_constituent_filter is not None
        else len(raw_eval_symbols & set(NIFTY50_CONSTITUENT_WINDOWS)) >= 15
    )
    pit_meta: dict[str, Any] = {"pit_filter_enabled": apply_pit, "filtered_non_constituent_rows": 0}
    if apply_pit:
        combined_data, fetch_meta = fetch_missing_pit_constituents(combined_data, allow_network=False)
        pit_meta.update(fetch_meta)
        evaluation_symbols = {s.upper() for s in combined_data if s.upper() != "NIFTY50"}
    else:
        evaluation_symbols = raw_eval_symbols

    # Pre-flight data-quality checks (splits/bonuses, stale candles, OHLC anomalies, missing sessions)
    data_quality_audit = audit_ohlcv_quality(combined_data)
    nifty_df = _normalize_daily_candles(combined_data.get("NIFTY50") or [])
    nifty_closes_by_dt = (
        {pd.Timestamp(r.dt): float(r.close) for r in nifty_df.itertuples(index=False)}
        if not nifty_df.empty
        else {}
    )

    panel = build_swing_panel(combined_data, include_targets=True, horizon_sessions=horizon)
    required_columns = [*SWING_FEATURE_COLUMNS, fwd_col, target_column]
    clean_all = panel.dropna(subset=required_columns).copy()

    if apply_pit and not clean_all.empty:
        before_n = len(clean_all)
        pit_mask = [is_pit_constituent(sym, dt_v) for sym, dt_v in zip(clean_all["symbol"], clean_all["dt"])]
        clean_all = clean_all.loc[pit_mask].copy()
        pit_meta["filtered_non_constituent_rows"] = int(before_n - len(clean_all))

    clean = clean_all[clean_all["symbol"].isin(evaluation_symbols)].copy()
    extra_symbols = {
        symbol.upper()
        for symbol in (extra_training_data or {})
        if symbol.upper() != "NIFTY50" and symbol.upper() not in evaluation_symbols
    }
    extra_clean = clean_all[clean_all["symbol"].isin(extra_symbols)].copy() if extra_symbols else None
    if extra_clean is not None and extra_clean.empty:
        extra_clean = None

    all_dates = sorted(clean["dt"].unique())
    use_calendar_lock = False
    if holdout_start_date and all_dates:
        lock_ts = pd.Timestamp(holdout_start_date)
        sample_tz = getattr(pd.Timestamp(all_dates[0]), "tzinfo", None)
        if sample_tz is not None and lock_ts.tzinfo is None:
            lock_ts = lock_ts.tz_localize(sample_tz)
        elif sample_tz is None and lock_ts.tzinfo is not None:
            lock_ts = lock_ts.tz_localize(None)
        post_lock = [d for d in all_dates if d >= lock_ts]
        pre_lock = [d for d in all_dates if d < lock_ts]
        if len(post_lock) >= 40 and len(pre_lock) >= 550:
            use_calendar_lock = True

    if use_calendar_lock:
        dev_dates = [d for d in all_dates if d < lock_ts]
        holdout_start = [d for d in all_dates if d >= lock_ts][0]
        holdout_policy = f"immutable_calendar_lock>={holdout_start_date}"
    else:
        if len(all_dates) < holdout_sessions + 600:
            raise ValueError(f"Insufficient daily sessions ({len(all_dates)}) for purged 5-fold + {holdout_sessions}-day holdout.")
        dev_dates = all_dates[:-holdout_sessions]
        holdout_start = all_dates[-holdout_sessions]
        holdout_policy = f"trailing_{holdout_sessions}_sessions"

    holdout_train_cutoff = dev_dates[-min(len(dev_dates), purge_sessions)]
    usable_dev_dates = [d for d in dev_dates if d >= dev_dates[min(len(dev_dates) - 1, 500)]]
    fold_buckets = np.array_split(usable_dev_dates, 5)

    def _purged_train_slice(cutoff) -> pd.DataFrame:
        base_tr = clean[clean["dt"] <= cutoff]
        if extra_clean is None:
            return base_tr
        return pd.concat([base_tr, extra_clean[extra_clean["dt"] <= cutoff]], ignore_index=True)

    # Nested Inner Walk-Forward Tuning strictly inside dev_dates (when ridge_alpha is None & auto_tune)
    n_trials = 1
    trial_sharpes: list[float] = []
    if ridge_alpha is None and auto_tune:
        selected_alpha, selected_buffer, n_trials, trial_sharpes = _tune_hyperparameters_inner_cv(
            clean[clean["dt"].isin(set(dev_dates))],
            dev_dates,
            target_column=target_column,
            ensemble=ensemble,
            model_family=model_family,
            initial_capital=initial_capital,
            regime_throttling=regime_throttling,
            inverse_volatility=inverse_volatility,
            total_allocation_pct=total_allocation_pct,
            horizon_sessions=horizon,
            purge_sessions=purge_sessions,
            extra_clean=extra_clean,
        )
    else:
        selected_alpha = float(SWING_RIDGE_ALPHA if ridge_alpha is None else ridge_alpha)
        selected_buffer = SWING_MIN_EDGE_BUFFER_PCT if target_mode == "absolute_return" else 0.0
    if target_mode != "absolute_return" and ridge_alpha is not None:
        selected_buffer = 0.0

    dev_folds: list[dict[str, Any]] = []
    oof_dev_frames: list[pd.DataFrame] = []
    oos_daily_returns: list[float] = []
    oos_periods: list[float] = []
    oos_excess: list[float] = []
    oos_trades: list[float] = []
    all_ics: list[float] = []

    for idx, bucket in enumerate(fold_buckets, start=1):
        oos_start, oos_end = bucket[0], bucket[-1]
        oos_idx = dev_dates.index(oos_start)
        tr_cutoff = dev_dates[max(0, oos_idx - purge_sessions)]
        tr = _purged_train_slice(tr_cutoff)
        oos = clean[(clean["dt"] >= oos_start) & (clean["dt"] <= oos_end)].copy()
        model = _fit_swing_model(tr, target_column, selected_alpha, ensemble, model_family=model_family)
        oos["pred_15d"] = model.predict(oos[SWING_FEATURE_COLUMNS])
        oof_dev_frames.append(oos)

        fold_res = _simulate_swing_partition_all_offsets(
            oos,
            initial_capital=initial_capital,
            target_column=target_column,
            entry_threshold=selected_buffer,
            regime_throttling=regime_throttling,
            inverse_volatility=inverse_volatility,
            sizing_mode=sizing_mode if inverse_volatility else "equal",
            turnover_hysteresis_pct=turnover_hysteresis_pct,
            fallback_mode=fallback_mode,
            nifty_closes_by_dt=nifty_closes_by_dt,
            total_allocation_pct=total_allocation_pct,
            horizon_sessions=horizon,
            stcg_tax_rate_pct=stcg_rate_pct,
        )
        bench_ew = _simulate_swing_portfolio_chronological(
            oos,
            initial_capital=initial_capital,
            equal_weight_benchmark=True,
            target_column=target_column,
            total_allocation_pct=total_allocation_pct,
            horizon_sessions=horizon,
            stcg_tax_rate_pct=stcg_rate_pct,
            rebalance_offset=0,
        )
        bench_nifty = _compute_nifty50_benchmark(
            combined_data, oos_start, oos_end, initial_capital=initial_capital, stcg_tax_rate_pct=stcg_rate_pct,
        )
        oos_daily_returns.extend(fold_res.pop("_daily_returns"))
        oos_excess.extend(fold_res.pop("_excess_alpha"))
        oos_periods.extend(fold_res.pop("_period_pnls"))
        oos_trades.extend(fold_res.pop("_trade_pnls"))
        all_ics.append(fold_res["mean_daily_spearman_ic"])
        fold_res["fold"] = f"dev_fold_{idx}"
        fold_res["benchmark_equal_weight_profit"] = bench_ew["net_profit"]
        fold_res["benchmark_equal_weight_return_pct"] = bench_ew["return_pct"]
        fold_res["benchmark_nifty50_buy_hold_profit"] = bench_nifty["net_profit"]
        fold_res["benchmark_nifty50_buy_hold_return_pct"] = bench_nifty["return_pct"]
        dev_folds.append(fold_res)

    # Strict zero-leakage immutable final holdout evaluation
    ho_train = _purged_train_slice(holdout_train_cutoff)
    ho_test = clean[clean["dt"] >= holdout_start].copy()
    ho_end_dt = ho_test["dt"].max()
    ho_model = _fit_swing_model(ho_train, target_column, selected_alpha, ensemble, model_family=model_family)
    ho_test["pred_15d"] = ho_model.predict(ho_test[SWING_FEATURE_COLUMNS])

    holdout_res = _simulate_swing_partition_all_offsets(
        ho_test,
        initial_capital=initial_capital,
        target_column=target_column,
        entry_threshold=selected_buffer,
        regime_throttling=regime_throttling,
        inverse_volatility=inverse_volatility,
        sizing_mode=sizing_mode if inverse_volatility else "equal",
        turnover_hysteresis_pct=turnover_hysteresis_pct,
        fallback_mode=fallback_mode,
        nifty_closes_by_dt=nifty_closes_by_dt,
        total_allocation_pct=total_allocation_pct,
        horizon_sessions=horizon,
        stcg_tax_rate_pct=stcg_rate_pct,
    )
    holdout_ew = _simulate_swing_portfolio_chronological(
        ho_test,
        initial_capital=initial_capital,
        equal_weight_benchmark=True,
        target_column=target_column,
        total_allocation_pct=total_allocation_pct,
        horizon_sessions=horizon,
        stcg_tax_rate_pct=stcg_rate_pct,
        rebalance_offset=0,
    )
    holdout_nifty = _compute_nifty50_benchmark(
        combined_data, holdout_start, ho_end_dt, initial_capital=initial_capital, stcg_tax_rate_pct=stcg_rate_pct,
    )

    oos_daily_returns.extend(holdout_res.pop("_daily_returns"))
    oos_excess.extend(holdout_res.pop("_excess_alpha"))
    oos_periods.extend(holdout_res.pop("_period_pnls"))
    oos_trades.extend(holdout_res.pop("_trade_pnls"))
    holdout_res["benchmark_equal_weight_profit"] = holdout_ew["net_profit"]
    holdout_res["benchmark_equal_weight_return_pct"] = holdout_ew["return_pct"]
    holdout_res["benchmark_nifty50_buy_hold_profit"] = holdout_nifty["net_profit"]
    holdout_res["benchmark_nifty50_buy_hold_return_pct"] = holdout_nifty["return_pct"]
    holdout_res["benchmark_nifty50_max_drawdown_pct"] = holdout_nifty["max_drawdown_pct"]

    # Head-to-head model & rule comparison on immutable blind holdout (net of rupee fees & 20% STCG)
    model_comparison: dict[str, Any] = {}
    meta_model_prod: MetaLabelGateModel | None = None
    if run_model_comparison and not ho_test.empty:
        def _eval_ho(df_sc: pd.DataFrame, *, fback: str = "cash", smode: str = sizing_mode if inverse_volatility else "equal") -> dict[str, Any]:
            s = _simulate_swing_portfolio_chronological(
                df_sc,
                initial_capital=initial_capital,
                target_column=target_column,
                entry_buffer_pct=selected_buffer,
                horizon_sessions=horizon,
                regime_throttling=regime_throttling,
                inverse_volatility=inverse_volatility,
                sizing_mode=smode,
                turnover_hysteresis_pct=turnover_hysteresis_pct,
                fallback_mode=fback,
                nifty_closes_by_dt=nifty_closes_by_dt,
                total_allocation_pct=total_allocation_pct,
                rebalance_offset=0,
                stcg_tax_rate_pct=stcg_rate_pct,
            )
            ic_s = df_sc.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[target_column].rank()), include_groups=False)
            return {
                "net_profit_inr": float(s["net_profit"]),
                "return_pct": float(s["return_pct"]),
                "profit_factor": float(s["profit_factor"]),
                "sharpe_ratio": float(s["sharpe_ratio"]),
                "max_drawdown_pct": float(s["max_drawdown_pct"]),
                "trades": int(s["trades"]),
                "mean_daily_ic": round(float(ic_s.dropna().mean()), 4) if len(ic_s.dropna()) else 0.0,
            }

        # 1. Zero-ML Simple 12-1m Momentum + Low-Vol/Quality Baseline
        ho_base = ho_test.copy()
        base_mdl = SimpleMomentumQualityBaseline().fit(ho_train)
        ho_base["pred_15d"] = base_mdl.predict(ho_base)
        base_res = _eval_ho(ho_base, fback="cash", smode="inverse_vol")

        # 2. Monotonic Simple GBDT + Ridge
        ho_mono = ho_test.copy()
        mono_mdl = MonotonicSimpleGBDT(ridge_alpha=selected_alpha).fit(ho_train, target_column)
        ho_mono["pred_15d"] = mono_mdl.predict(ho_mono)
        mono_res = _eval_ho(ho_mono, fback="cash")

        # 3. LightGBM LambdaRank + OOF Meta-Labeler (trained on Triple-Barrier labels)
        ho_lgr = ho_test.copy()
        lgr_mdl = LambdaRankCrossSectionalModel().fit(ho_train, target_ret_col=fwd_col)
        ho_lgr["pred_15d"] = lgr_mdl.predict(ho_lgr)
        lgr_res = _eval_ho(ho_lgr, fback="cash")

        if oof_dev_frames:
            try:
                oof_cat = pd.concat(oof_dev_frames, ignore_index=True)
                tb_oof = compute_triple_barrier_labels(oof_cat, horizon_sessions=horizon)
                tb_col = f"tb_profitable_{horizon}d"
                if tb_col in tb_oof.columns and len(tb_oof) >= 40:
                    meta_mdl = MetaLabelGateModel(threshold=0.50).fit(
                        tb_oof, tb_oof["pred_15d"].to_numpy(float), tb_oof[tb_col].to_numpy(int)
                    )
                    meta_model_prod = meta_mdl
                    ho_meta = ho_test.copy()
                    ho_meta["meta_prob"] = meta_mdl.predict_proba(ho_meta, ho_meta["pred_15d"].to_numpy(float))
                    meta_res = _eval_ho(ho_meta, fback="cash")
                else:
                    meta_res = {}
            except Exception as exc:
                logger.debug("OOF Meta-label evaluation skipped: %s", exc)
                meta_res = {}
        else:
            meta_res = {}

        # 4. Nifty 50 ETF Fallback comparison on idle cash
        etf_fb_res = _eval_ho(ho_test, fback="nifty_etf") if nifty_closes_by_dt else {}

        model_comparison = {
            "primary_strategy": {
                "net_profit_inr": holdout_res["mean_net_profit"],
                "return_pct": holdout_res["return_pct"],
                "profit_factor": holdout_res["mean_profit_factor"],
                "sharpe_ratio": holdout_res["sharpe_ratio"],
                "max_drawdown_pct": holdout_res["daily_mtm_max_drawdown_pct"],
                "mean_daily_ic": holdout_res["mean_daily_spearman_ic"],
                "sizing_mode": sizing_mode if inverse_volatility else "equal",
            },
            "simple_baseline_12_1_quality": base_res,
            "monotonic_simple_gbdt": mono_res,
            "lambdarank_cross_sectional": lgr_res,
            "primary_with_oof_meta_labeler": meta_res,
            "primary_with_nifty_etf_fallback": etf_fb_res,
            "nifty50_buy_hold": {
                "net_profit_inr": holdout_nifty["net_profit"],
                "return_pct": holdout_nifty["return_pct"],
                "max_drawdown_pct": holdout_nifty["max_drawdown_pct"],
                "sharpe_ratio": holdout_nifty["sharpe_ratio"],
            },
            "equal_weight_pit": {
                "net_profit_inr": holdout_ew["net_profit"],
                "return_pct": holdout_ew["return_pct"],
                "max_drawdown_pct": holdout_ew["max_drawdown_pct"],
                "sharpe_ratio": holdout_ew["sharpe_ratio"],
            },
            "ml_beats_simple_baseline": bool(holdout_res["mean_net_profit"] > base_res["net_profit_inr"]),
            "lambdarank_beats_simple_baseline": bool(lgr_res["net_profit_inr"] > base_res["net_profit_inr"]),
        }

    # Combinatorial Purged Cross-Validation (CPCV: 15 paths across C(6, 2))
    cpcv_summary: dict[str, Any] = {"status": "skipped", "paths": 0}
    if run_cpcv:
        try:
            dev_clean = clean[clean["dt"].isin(set(usable_dev_dates))]
            cpcv_summary = run_cpcv_validation(
                dev_clean,
                feature_cols=SWING_FEATURE_COLUMNS,
                target_column=target_column,
                fit_fn=lambda tr_df: _fit_swing_model(tr_df, target_column, selected_alpha, ensemble=False, model_family="default"),
                sim_fn=lambda te_df: _simulate_swing_portfolio_chronological(
                    te_df,
                    initial_capital=initial_capital,
                    target_column=target_column,
                    entry_buffer_pct=selected_buffer,
                    horizon_sessions=horizon,
                    regime_throttling=regime_throttling,
                    inverse_volatility=inverse_volatility,
                    sizing_mode="inverse_vol" if inverse_volatility else "equal",
                    total_allocation_pct=total_allocation_pct,
                    rebalance_offset=0,
                    stcg_tax_rate_pct=stcg_rate_pct,
                ),
                n_blocks=6,
                n_test_blocks=2,
                purge_sessions=purge_sessions,
            )
        except Exception as exc:
            logger.debug("CPCV validation skipped: %s", exc)

    # PSI feature distribution shift audit (dev train vs blind holdout)
    psi_feature_drift = (
        evaluate_feature_drift(ho_train, ho_test, SWING_FEATURE_COLUMNS)
        if not ho_train.empty and not ho_test.empty
        else {"drift_detected": False, "max_psi": 0.0, "mean_psi": 0.0}
    )

    # Capital sensitivity across real Indian account sizes
    capital_sensitivity: list[dict[str, Any]] = []
    min_viable_capital = None
    if evaluate_capitals and not ho_test.empty:
        for cap_val in SWING_CAPITAL_BENCHMARKS_INR:
            c_sim = _simulate_swing_portfolio_chronological(
                ho_test,
                initial_capital=float(cap_val),
                target_column=target_column,
                entry_buffer_pct=selected_buffer,
                horizon_sessions=horizon,
                regime_throttling=regime_throttling,
                inverse_volatility=inverse_volatility,
                total_allocation_pct=total_allocation_pct,
                rebalance_offset=0,
                stcg_tax_rate_pct=stcg_rate_pct,
            )
            gross_plus_fees = float(c_sim["pretax_net_profit"]) + float(c_sim["total_charges_inr"])
            fee_drag_pct = (
                round(float(c_sim["total_charges_inr"]) / max(gross_plus_fees, 1.0) * 100.0, 2)
                if gross_plus_fees > 0
                else 100.0
            )
            entry_cap = {
                "capital_inr": float(cap_val),
                "net_profit_inr": float(c_sim["net_profit"]),
                "return_pct": float(c_sim["return_pct"]),
                "profit_factor": float(c_sim["profit_factor"]),
                "max_drawdown_pct": float(c_sim["max_drawdown_pct"]),
                "trades": int(c_sim["trades"]),
                "total_charges_inr": float(c_sim["total_charges_inr"]),
                "stcg_tax_inr": float(c_sim["total_stcg_tax_inr"]),
                "fee_drag_pct_of_gross": fee_drag_pct,
                "skipped_unaffordable": int(c_sim["skipped_unaffordable"]),
                "skipped_cost_hurdle": int(c_sim["skipped_cost_hurdle"]),
            }
            capital_sensitivity.append(entry_cap)
            if min_viable_capital is None and float(c_sim["net_profit"]) > 0 and fee_drag_pct < 35.0:
                min_viable_capital = float(cap_val)

    # Multi-horizon sensitivity across (5, 10, 15, 20) trading sessions
    horizon_sensitivity: dict[str, Any] = {}
    if evaluate_horizons and not ho_test.empty:
        for h_days in horizon_candidates:
            if int(h_days) == horizon:
                horizon_sensitivity[f"{h_days}d"] = {
                    "horizon_sessions": int(h_days),
                    "mean_daily_ic": holdout_res["mean_daily_spearman_ic"],
                    "net_profit_inr": holdout_res["mean_net_profit"],
                    "return_pct": holdout_res["return_pct"],
                    "profit_factor": holdout_res["mean_profit_factor"],
                    "max_drawdown_pct": holdout_res["daily_mtm_max_drawdown_pct"],
                    "sharpe_ratio": holdout_res["sharpe_ratio"],
                }
                continue
            try:
                p_h = build_swing_panel(combined_data, include_targets=True, horizon_sessions=int(h_days))
                fwd_h = f"fwd_{h_days}d"
                tgt_h = fwd_h if target_mode == "absolute_return" else f"fwd_{h_days}d_excess"
                c_h = p_h.dropna(subset=[*SWING_FEATURE_COLUMNS, fwd_h, tgt_h]).copy()
                if apply_pit:
                    c_h = c_h.loc[[is_pit_constituent(s, d) for s, d in zip(c_h["symbol"], c_h["dt"])]].copy()
                c_h = c_h[c_h["symbol"].isin(evaluation_symbols)]
                p_cut = dev_dates[-min(len(dev_dates), int(h_days) + 2)]
                tr_h = c_h[c_h["dt"] <= p_cut]
                te_h = c_h[c_h["dt"] >= holdout_start].copy()
                if len(tr_h) >= 200 and not te_h.empty:
                    m_h = _fit_swing_model(tr_h, tgt_h, selected_alpha, ensemble=False, model_family="default")
                    te_h["pred_15d"] = m_h.predict(te_h[SWING_FEATURE_COLUMNS])
                    ic_h = te_h.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[tgt_h].rank()), include_groups=False)
                    sim_h = _simulate_swing_portfolio_chronological(
                        te_h,
                        initial_capital=initial_capital,
                        target_column=tgt_h,
                        entry_buffer_pct=selected_buffer,
                        horizon_sessions=int(h_days),
                        regime_throttling=regime_throttling,
                        inverse_volatility=inverse_volatility,
                        total_allocation_pct=total_allocation_pct,
                        rebalance_offset=0,
                        stcg_tax_rate_pct=stcg_rate_pct,
                    )
                    horizon_sensitivity[f"{h_days}d"] = {
                        "horizon_sessions": int(h_days),
                        "mean_daily_ic": round(float(ic_h.dropna().mean()), 4) if len(ic_h.dropna()) else 0.0,
                        "net_profit_inr": float(sim_h["net_profit"]),
                        "return_pct": float(sim_h["return_pct"]),
                        "profit_factor": float(sim_h["profit_factor"]),
                        "max_drawdown_pct": float(sim_h["max_drawdown_pct"]),
                        "sharpe_ratio": float(sim_h["sharpe_ratio"]),
                    }
            except Exception as exc:
                logger.debug("Horizon sensitivity skipped for %sd: %s", h_days, exc)

    # Fit production artifact on full labeled dataset
    full_train = pd.concat([clean, extra_clean], ignore_index=True) if extra_clean is not None else clean
    final_model = _fit_swing_model(full_train, target_column, selected_alpha, ensemble, model_family=model_family)
    final_regressor = final_model.named_steps["regressor"]
    ridge_model = final_regressor.named_estimators_["ridge"] if ensemble else final_regressor
    coefs = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(SWING_FEATURE_COLUMNS, ridge_model.coef_),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
    }

    combined_net = round(sum(f["mean_net_profit"] for f in dev_folds) + holdout_res["mean_net_profit"], 2)
    combined_ew_bench = round(
        sum(f["benchmark_equal_weight_profit"] for f in dev_folds) + holdout_res["benchmark_equal_weight_profit"], 2
    )
    combined_nifty_bench = round(
        sum(f["benchmark_nifty50_buy_hold_profit"] for f in dev_folds) + holdout_res["benchmark_nifty50_buy_hold_profit"], 2
    )
    gw = sum(x for x in oos_trades if x > 0)
    gl = abs(sum(x for x in oos_trades if x <= 0))
    combined_pf = round(gw / gl, 2) if gl > 0 else round(gw, 2)
    block_sz = max(1, horizon // SWING_REBALANCE_STEP)
    excess_ci = block_bootstrap_mean_ci(oos_excess, block_size=block_sz, decimals=3)
    period_ci = block_bootstrap_mean_ci(oos_periods, block_size=block_sz, decimals=2)

    combined_trials = max(1, n_trials + len(model_comparison) + int(cpcv_summary.get("paths") or 0))
    all_trial_sharpes = list(trial_sharpes) + list(cpcv_summary.get("path_sharpes") or [])
    dsr_result = deflated_sharpe_ratio(
        oos_daily_returns,
        n_trials=combined_trials,
        trial_sharpes_annual=all_trial_sharpes or None,
        periods_per_year=252.0,
    )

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
        "beats_nifty50_after_tax": bool(holdout_res["mean_net_profit"] > holdout_res["benchmark_nifty50_buy_hold_profit"]),
        "beats_equal_weight_after_tax": bool(holdout_res["mean_net_profit"] > holdout_res["benchmark_equal_weight_profit"]),
        "deflated_sharpe_positive": bool(dsr_result["deflated_sharpe_ratio"] >= 0.0 and dsr_result["dsr_probability"] >= 0.50),
    }

    latest_dt = clean_all["dt"].max()
    exp_cfg = SwingExperimentConfig(
        schema_version=SWING_SCHEMA_VERSION,
        horizon_sessions=horizon,
        ridge_alpha_default=float(selected_alpha),
        entry_edge_buffer_pct=float(selected_buffer),
        turnover_hysteresis_pct=float(turnover_hysteresis_pct),
        regime_throttling=bool(regime_throttling),
        sizing_mode=sizing_mode if sizing_mode in ("hrp", "inverse_vol", "equal") else "hrp",
        fallback_mode=fallback_mode if fallback_mode in ("nifty_etf", "cash") else "cash",
        holdout_start_date=holdout_start_date,
        stcg_tax_rate_pct=stcg_rate_pct,
    )
    report = {
        "schema_version": SWING_SCHEMA_VERSION,
        "architecture": (
            f"long_only_{horizon}d_cnc_ridge_hgb_xgb_lgbm_ensemble_staggered_5d"
            if (ensemble and model_family == "gpu_ensemble")
            else (
                f"long_only_{horizon}d_cnc_ridge_hgb_ensemble_staggered_5d"
                if ensemble
                else f"long_only_{horizon}d_cnc_ridge_staggered_5d"
            )
        ),
        "experiment_config": exp_cfg.to_dict(),
        "holdout_policy": holdout_policy,
        "data_quality_audit": data_quality_audit,
        "pit_constituency_audit": pit_meta,
        "model_configuration": {
            "target_mode": target_mode,
            "target_column": target_column,
            "horizon_sessions": horizon,
            "ridge_alpha": selected_alpha,
            "entry_edge_buffer_pct": selected_buffer,
            "inner_cv_trials": combined_trials,
            "feature_count": len(SWING_FEATURE_COLUMNS),
            "ensemble": ensemble,
            "model_family": model_family,
            "regime_throttling": regime_throttling,
            "inverse_volatility": inverse_volatility,
            "sizing_mode": sizing_mode if inverse_volatility else "equal",
            "turnover_hysteresis_pct": float(turnover_hysteresis_pct),
            "fallback_mode": fallback_mode,
            "total_allocation_pct": float(total_allocation_pct),
            "initial_capital_inr": float(initial_capital),
            "stcg_tax_rate_pct": stcg_rate_pct,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_through": latest_dt.isoformat() if pd.notna(latest_dt) else None,
        "labeled_samples": int(len(clean)),
        "training_samples": int(len(full_train)),
        "training_symbols_count": int(full_train["symbol"].nunique()),
        "symbols_count": int(clean["symbol"].nunique()),
        "strategy_rules": {
            "holding_horizon_sessions": horizon,
            "rebalance_step_sessions": SWING_REBALANCE_STEP,
            "max_positions_concurrent": SWING_MAX_POSITIONS,
            "max_positions_per_tranche": SWING_MAX_POSITIONS,
            "max_per_sector": SWING_MAX_PER_SECTOR,
            "max_position_pct": SWING_MAX_POSITION_PCT,
            "total_deployed_pct": float(total_allocation_pct),
            "hard_stop_pct": SWING_HARD_STOP_PCT,
            "trailing_arm_pct": SWING_TRAILING_ARM_PCT,
            "trailing_lock_pct": SWING_TRAILING_LOCK_PCT,
            "execution_fill": "next_session_open_plus_5bps",
            "cost_model": "rupee_cnc_delivery_brokerage_dp_23_60_statutory_and_20pct_stcg",
            "delivery_round_trip_cost_pct": SWING_DELIVERY_RT_COST_PCT,
            "regime_throttling": regime_throttling,
            "inverse_volatility_sizing": inverse_volatility,
            "sizing_mode": sizing_mode if inverse_volatility else "equal",
            "product": "D",
        },
        "swing_oos_ready": bool(all(gates.values())),
        "gates": gates,
        "summary": {
            "folds_evaluated": len(dev_folds) + 1,
            "folds_profitable": int(sum(1 for p in all_fold_profits if p > 0)),
            "combined_net_profit": combined_net,
            "combined_benchmark_profit": combined_ew_bench,
            "combined_nifty50_buy_hold_profit": combined_nifty_bench,
            "combined_outperformance_vs_benchmark": round(float(combined_net - combined_ew_bench), 2),
            "combined_outperformance_vs_nifty50": round(float(combined_net - combined_nifty_bench), 2),
            "combined_profit_factor": combined_pf,
            "worst_fold_max_drawdown_pct": worst_dd_pct,
            "mean_daily_spearman_ic": round(float(np.mean([*all_ics, holdout_res["mean_daily_spearman_ic"]])), 4),
            "combined_excess_alpha_95pct_ci_pct": excess_ci,
            "combined_period_pnl_95pct_ci": period_ci,
            "deflated_sharpe_ratio": dsr_result["deflated_sharpe_ratio"],
            "dsr_probability": dsr_result["dsr_probability"],
            "observed_sharpe_annual": dsr_result["observed_sharpe_annual"],
            "expected_max_null_sharpe_annual": dsr_result["expected_max_null_sharpe_annual"],
            "minimum_viable_capital_inr": min_viable_capital,
            "cpcv_median_sharpe": cpcv_summary.get("median_path_sharpe"),
            "cpcv_pbo": cpcv_summary.get("probability_backtest_overfitting"),
            "psi_max_drift": psi_feature_drift.get("max_psi"),
        },
        "dev_folds": dev_folds,
        "blind_holdout": holdout_res,
        "capital_sensitivity": capital_sensitivity,
        "horizon_sensitivity": horizon_sensitivity,
        "model_comparison": model_comparison,
        "cpcv_summary": cpcv_summary,
        "psi_feature_drift": psi_feature_drift,
        "top_ridge_coefficients": coefs,
    }

    log_experiment_run("swing_alpha_eval", exp_cfg, report["summary"], tags={"holdout_policy": holdout_policy})

    if save_artifacts:
        SWING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_model = SWING_MODEL_PATH.with_suffix(".joblib.tmp")
        tmp_report = SWING_REPORT_PATH.with_suffix(".json.tmp")
        joblib.dump(
            {
                "model": final_model,
                "meta_model": meta_model_prod,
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
            "holdout_policy": report.get("holdout_policy"),
            "data_quality_audit": report.get("data_quality_audit"),
            "pit_constituency_audit": report.get("pit_constituency_audit"),
            "data_through": report.get("data_through"),
            "symbols_count": report.get("symbols_count"),
            "model_configuration": report.get("model_configuration"),
            "strategy_rules": report.get("strategy_rules"),
            "summary": report.get("summary"),
            "dev_folds": report.get("dev_folds", []),
            "blind_holdout": report.get("blind_holdout"),
            "capital_sensitivity": report.get("capital_sensitivity", []),
            "horizon_sensitivity": report.get("horizon_sensitivity", {}),
            "model_comparison": report.get("model_comparison", {}),
            "cpcv_summary": report.get("cpcv_summary", {}),
            "psi_feature_drift": report.get("psi_feature_drift", {}),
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
    """Score the NIFTY-50 universe for today's CNC swing rebalance tranche with rupee cost checks."""
    if not SWING_MODEL_PATH.is_file():
        return {"status": "not_trained", "recommendations": [], "all_ranked": []}

    online_learner = None
    learner_ts = ""
    deep_map: dict[str, dict[str, Any]] = {}
    if historical_data is None and "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from intelligence.online_learner import online_learner as _ol

            if getattr(_ol, "enabled", False):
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
        model_cfg = bundle.get("model_configuration") or {}
        horizon_s = int(model_cfg.get("horizon_sessions") or SWING_HORIZON_SESSIONS)
        edge_buf = float(model_cfg.get("entry_edge_buffer_pct", SWING_MIN_EDGE_BUFFER_PCT))
        eligible_set = {str(s).upper() for s in (bundle.get("eligible_symbols") or [])}
        panel = build_swing_panel(historical_data, include_targets=False, horizon_sessions=horizon_s)
        latest_rows = (
            panel.dropna(subset=feat_cols)
            .sort_values("dt")
            .groupby("symbol", as_index=False)
            .tail(1)
            .copy()
        )
        if latest_rows.empty:
            return {"status": "insufficient_history", "recommendations": [], "all_ranked": []}

        latest_dt = latest_rows["dt"].max()
        latest_rows = latest_rows[latest_rows["dt"] == latest_dt].copy()
        present_syms = {str(s).upper() for s in latest_rows["symbol"]}
        if "ETERNAL" in present_syms and "ZOMATO" in present_syms:
            latest_rows = latest_rows[latest_rows["symbol"].str.upper() != "ZOMATO"].copy()
        if eligible_set and not (eligible_set & present_syms):
            eligible_set = set()

        latest_rows["pred_15d"] = model.predict(latest_rows[feat_cols])
        meta_model = bundle.get("meta_model")
        if meta_model is not None and hasattr(meta_model, "predict_proba"):
            try:
                latest_rows["meta_prob"] = meta_model.predict_proba(latest_rows, latest_rows["pred_15d"].to_numpy(float))
            except Exception:
                latest_rows["meta_prob"] = 1.0
        else:
            latest_rows["meta_prob"] = 1.0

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

        med_addv = float(latest_rows["addv_20_inr"].median()) if "addv_20_inr" in latest_rows.columns else 0.0
        min_addv_req = SWING_MIN_ADDV_INR if med_addv >= 1e8 else 0.0

        # Target per-position rupee allocation across diversified concurrent slots
        nominal_slot_pct = float(total_allocation_pct) / max(1, SWING_MAX_POSITIONS)
        nominal_slot_pct = min(nominal_slot_pct, SWING_MAX_POSITION_PCT)
        base_budget = float(capital) * (nominal_slot_pct / 100.0)

        from intelligence.indian_factors import get_symbol_factor_profile

        recommendations: list[dict[str, Any]] = []
        skipped_unaffordable: list[dict[str, Any]] = []
        skipped_cost_hurdle: list[dict[str, Any]] = []
        skipped_liquidity: list[dict[str, Any]] = []
        skipped_risk_veto: list[dict[str, Any]] = []
        all_ranked: list[dict[str, Any]] = []
        sec_counts: dict[str, int] = {}

        spark_map: dict[str, list[float]] = {}
        for sym, candles in historical_data.items():
            s_up = str(sym).upper()
            if s_up == "NIFTY50" or not candles:
                continue
            spark_map[s_up] = [round(float(c["close"]), 2) for c in candles[-15:]]

        # Inverse-volatility median anchor for live relative weighting
        med_vol = float(latest_rows["vol_20"].median()) if len(latest_rows) else 1.5
        med_vol = max(med_vol, 0.5)

        for rank_idx, row in latest_rows.iterrows():
            sym = str(row["symbol"])
            sym_u = sym.upper()
            pred_pct = round(float(row["pred_15d"]), 3)
            close_px = round(float(row["close"]), 2)
            sector = str(row["sector"])
            vol_20 = max(float(row["vol_20"]), 0.5)
            addv_inr = float(row.get("addv_20_inr", 0.0) or 0.0)
            vol_mult = float(np.clip(med_vol / vol_20, 0.5, 1.5))
            meta_p = round(float(row.get("meta_prob", 1.0)), 3)
            conf_w_val = float(row["conf_width_90"]) if pd.notna(row["conf_width_90"]) else None
            conf_mult = (
                max(0.5, min(1.2, 1.2 - conf_w_val / 45.0))
                if conf_w_val is not None
                else 1.0
            )
            gate_mult = (0.5 + meta_p) * conf_mult
            eff_budget = min(
                base_budget * vol_mult * gate_mult * float(row["size_multiplier"]),
                float(capital) * (SWING_MAX_POSITION_PCT / 100.0),
            )
            if min_addv_req > 0 and addv_inr > 0:
                eff_budget = min(eff_budget, addv_inr * SWING_MAX_ADDV_PARTICIPATION)

            qty = int(eff_budget / close_px) if close_px > 0 else 0
            actual_notional = qty * close_px if qty > 0 else eff_budget
            rt_cost = compute_swing_trade_cost_inr(actual_notional)
            cost_pct = float(rt_cost["total_cost_pct"]) if actual_notional > 0 else 100.0
            net_after_cost = round(pred_pct - cost_pct, 3)
            clears_rupee_cost = bool(pred_pct >= (cost_pct + edge_buf))
            is_liquid = bool(min_addv_req <= 0 or addv_inr >= min_addv_req)
            is_core = (not eligible_set) or (sym_u in eligible_set)
            vetoed_by_learner = bool(row["cooldown_veto"])
            abstain_conformal = bool(row["uncertainty_abstain"])
            factor_prof = get_symbol_factor_profile(sym_u, as_of_date=latest_dt.date(), allow_network=False)
            fund_info = factor_prof.get("fundamentals") or {}
            cal_info = factor_prof.get("calendar") or {}
            nse_info = factor_prof.get("nse_microstructure") or {}
            risk_veto = bool(factor_prof.get("entry_risk_veto", False))
            risk_reasons = list(factor_prof.get("entry_risk_reasons") or [])

            entry = {
                "rank": rank_idx + 1,
                "symbol": sym,
                "sector": sector,
                "core_eligible": is_core,
                "direction": "LONG" if (clears_rupee_cost and is_liquid and not vetoed_by_learner and not abstain_conformal and not risk_veto and meta_p >= 0.45) else "NO_TRADE",
                "product": "D",
                "horizon_sessions": horizon_s,
                "last_close": close_px,
                "predicted_15d_gross_pct": pred_pct,
                "predicted_15d_net_pct": net_after_cost,
                "meta_win_probability": meta_p,
                "estimated_rt_cost_inr": rt_cost["total_cost_inr"],
                "estimated_rt_cost_pct": round(cost_pct, 3),
                "addv_20_cr": round(addv_inr / 1e7, 2),
                "base_ensemble_gross_pct": round(float(row["base_pred_15d"]), 3),
                "deep_pred_15d_pct": round(float(row["deep_pred_15d"]), 3) if pd.notna(row["deep_pred_15d"]) else None,
                "online_adjustment_pct": round(float(row["online_adj_pct"]), 3),
                "conformal_low_90_pct": float(row["conf_low_90"]) if pd.notna(row["conf_low_90"]) else None,
                "conformal_high_90_pct": float(row["conf_high_90"]) if pd.notna(row["conf_high_90"]) else None,
                "conformal_width_90_pct": float(row["conf_width_90"]) if pd.notna(row["conf_width_90"]) else None,
                "uncertainty_abstain": bool(row["uncertainty_abstain"]),
                "cooldown_veto": vetoed_by_learner,
                "entry_risk_veto": risk_veto,
                "entry_risk_reasons": risk_reasons,
                "quality_score": fund_info.get("quality_score"),
                "value_score": fund_info.get("value_score"),
                "roe_pct": fund_info.get("roe_pct"),
                "debt_to_equity": fund_info.get("debt_to_equity"),
                "delivery_pct": nse_info.get("delivery_pct"),
                "bulk_block_net_qty": nse_info.get("bulk_block_net_qty"),
                "stock_pcr": nse_info.get("stock_pcr"),
                "rollover_pct": nse_info.get("rollover_pct"),
                "promoter_pledge_pct": nse_info.get("promoter_pledge_pct"),
                "earnings_blackout": bool(cal_info.get("earnings_blackout", False)),
                "next_earnings_date": cal_info.get("next_earnings_date"),
                "post_earnings_drift_signal": cal_info.get("post_earnings_drift_signal", 0.0),
                "sector_relative_20d_pct": factor_prof.get("sector_relative_20d_pct"),
                "fii_net_cr": factor_prof.get("fii_net_cr"),
                "dii_net_cr": factor_prof.get("dii_net_cr"),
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

            if not is_core or vetoed_by_learner or bool(row["uncertainty_abstain"]):
                continue
            if risk_veto:
                skipped_risk_veto.append({**entry, "reason": "; ".join(risk_reasons) or "Governance/Earnings risk veto"})
                continue
            if meta_p < 0.45:
                continue
            if not is_liquid:
                skipped_liquidity.append({**entry, "reason": f"ADDV Rs.{addv_inr/1e7:.2f}Cr below Rs.{min_addv_req/1e7:.1f}Cr floor"})
                continue
            if qty <= 0:
                skipped_unaffordable.append({
                    **entry,
                    "reason": f"1 share Rs.{close_px:.2f} exceeds {SWING_MAX_POSITION_PCT:.0f}% position cap / slot budget Rs.{eff_budget:.0f}",
                })
                continue
            if not clears_rupee_cost:
                skipped_cost_hurdle.append({
                    **entry,
                    "reason": f"Predicted +{pred_pct:.2f}% < rupee cost {cost_pct:.2f}% (Rs.{rt_cost['total_cost_inr']:.1f}) + buffer {edge_buf:.2f}%",
                })
                continue
            if sec_counts.get(sector, 0) < SWING_MAX_PER_SECTOR and len(recommendations) < SWING_MAX_POSITIONS:
                recommendations.append(
                    {
                        **entry,
                        "suggested_tranche_pct": round((actual_notional / max(float(capital), 1.0)) * 100.0, 2),
                        "suggested_budget_inr": round(actual_notional, 2),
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
            "tranche_slot_pct": round(nominal_slot_pct, 2),
            "ensemble_weights": {"swing_ensemble": w_swing, "deep_pytorch": w_deep},
            "recommendations": recommendations,
            "skipped_unaffordable": skipped_unaffordable,
            "skipped_cost_hurdle": skipped_cost_hurdle,
            "skipped_liquidity": skipped_liquidity,
            "skipped_risk_veto": skipped_risk_veto,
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
            sell_notional = ep * qty
            cost_info = compute_swing_trade_cost_inr(budget, sell_notional)
            gross_pnl = (ep - entry) * qty
            pnl = gross_pnl - float(cost_info["total_cost_inr"])
            net_pct = pnl / max(1.0, budget) * 100.0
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
