"""Long-only NSE delivery swing research and paper-candidate engine with fail-closed validation gates."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import uuid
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

from core.experiment_config import SwingExperimentConfig, swing_batch_limits

DEFAULT_SWING_CFG = SwingExperimentConfig()

SWING_SCHEMA_VERSION = DEFAULT_SWING_CFG.schema_version
SWING_HORIZON_SESSIONS = DEFAULT_SWING_CFG.horizon_sessions
SWING_HORIZON_CANDIDATES: tuple[int, ...] = (5, 10, 15, 20)
SWING_REBALANCE_STEP = DEFAULT_SWING_CFG.rebalance_step  # Weekly staggered tranches
SWING_MAX_POSITIONS = DEFAULT_SWING_CFG.max_positions  # De-concentrated slot count per tranche
SWING_MAX_PER_SECTOR = DEFAULT_SWING_CFG.max_per_sector
SWING_TOTAL_ALLOCATION_PCT = DEFAULT_SWING_CFG.total_allocation_pct
SWING_PRODUCTION_ALLOCATION_PCT = DEFAULT_SWING_CFG.production_allocation_pct
SWING_DELIVERY_RT_COST_PCT = 0.32  # Baseline statutory variable delivery charges + slippage prior
SWING_MIN_EDGE_BUFFER_PCT = DEFAULT_SWING_CFG.entry_edge_buffer_pct   # Structural edge buffer above actual per-trade rupee CNC + DP costs
SWING_CONVICTION_ENTRY_PCT = SWING_MIN_EDGE_BUFFER_PCT
SWING_MAX_ENTRY_RSI = 75.0         # Optional caller ceiling; None by default in honest CV
SWING_MAX_SMA20_DIST_PCT = 10.0    # Optional caller ceiling; None by default in honest CV
SWING_RIDGE_ALPHA = DEFAULT_SWING_CFG.ridge_alpha_default          # Unbiased prior when auto_tune=False; nested inner CV picks alpha
SWING_RIDGE_ALPHA_GRID: tuple[float, ...] = (1800.0, 2000.0)
SWING_ENTRY_BUFFER_GRID: tuple[float, ...] = (0.25,)
SWING_TARGET_CLIP_PCT = 25.0
SWING_PURGE_SESSIONS = DEFAULT_SWING_CFG.horizon_sessions + 2  # Strictly >= H + 2 so zero target overlap across train/OOS
SWING_HOLDOUT_SESSIONS = 250
SWING_IMMUTABLE_HOLDOUT_START = DEFAULT_SWING_CFG.holdout_start_date or "2026-01-01"
SWING_TARGET_ANN_VOL_PCT = DEFAULT_SWING_CFG.target_ann_vol_pct
SWING_HIGH_VOL_THRESHOLD_PCT = 20.0
SWING_EXTREME_VOL_THRESHOLD_PCT = 30.0
SWING_MAX_POSITION_PCT = DEFAULT_SWING_CFG.max_position_pct
SWING_HARD_STOP_PCT = DEFAULT_SWING_CFG.hard_stop_pct
SWING_TRAILING_ARM_PCT = DEFAULT_SWING_CFG.trail_arm_pct
SWING_TRAILING_LOCK_PCT = DEFAULT_SWING_CFG.trail_lock_pct
SWING_ENTRY_MIN_GAP_PCT = DEFAULT_SWING_CFG.entry_min_gap_pct
SWING_ENTRY_MAX_GAP_PCT = DEFAULT_SWING_CFG.entry_max_gap_pct
SWING_TURNOVER_HYSTERESIS_PCT = DEFAULT_SWING_CFG.turnover_hysteresis_pct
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


class _StockFeatureMask(BaseEstimator, TransformerMixin):
    """Zero selected columns (e.g. mkt_*) inside a pipeline without altering shape."""

    def __init__(self, mask_indices: tuple[int, ...] = ()) -> None:
        self.mask_indices = mask_indices

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        arr = np.array(X, dtype=float, copy=True)
        if self.mask_indices and arr.ndim == 2:
            cols = [i for i in self.mask_indices if 0 <= i < arr.shape[1]]
            if cols:
                arr[:, cols] = 0.0
        return arr


class _StockOnlyMLRegressor(RegressorMixin, BaseEstimator):
    """Pure data-driven stock-only Ridge + LGBM regressor with chronological validation weighting."""

    def __init__(
        self,
        feature_names: tuple[str, ...] | None = None,
        ridge_alpha: float = 1500.0,
        use_lgbm: bool = True,
    ) -> None:
        self.feature_names = feature_names
        self.ridge_alpha = ridge_alpha
        self.use_lgbm = use_lgbm

    def _resolved_feature_names(self) -> tuple[str, ...]:
        return tuple(SWING_FEATURE_COLUMNS if self.feature_names is None else self.feature_names)

    def _stock_col_indices(self, n_features: int) -> list[int]:
        names = self._resolved_feature_names()
        if len(names) == n_features:
            return [i for i, col in enumerate(names) if not str(col).startswith("mkt_")]
        return list(range(n_features))

    @staticmethod
    def _build_lgbm():
        if lgb is not None:
            return lgb.LGBMRegressor(
                n_estimators=120,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=7,
                min_child_samples=80,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=8.0,
                random_state=42,
                n_jobs=1,
                verbosity=-1,
            )
        return HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=3,
            learning_rate=0.03,
            min_samples_leaf=80,
            l2_regularization=8.0,
            random_state=42,
        )

    @staticmethod
    def _pearson_corr(pred: np.ndarray, target: np.ndarray) -> float:
        p = np.asarray(pred, dtype=float)
        y = np.asarray(target, dtype=float)
        p_c = p - np.mean(p)
        y_c = y - np.mean(y)
        denom = float(np.sqrt(np.sum(p_c * p_c) * np.sum(y_c * y_c)))
        return float(np.sum(p_c * y_c) / denom) if denom > 1e-12 else 0.0

    def fit(self, X, y, *, validation=None):
        arr = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        self.n_features_in_ = int(arr.shape[1])
        self.stock_indices_ = self._stock_col_indices(arr.shape[1])
        X_stock = arr[:, self.stock_indices_]

        # Learn Ridge vs LGBM ensemble weights strictly from chronological validation inside training rows
        w_r, w_g = 1.0, 0.0
        n_rows = len(X_stock)
        if self.use_lgbm and n_rows >= 300:
            split = int(n_rows * 0.65)
            X_tr_v, y_tr_v = X_stock[:split], target[:split]
            X_va_v, y_va_v = X_stock[split:], target[split:]
            if validation is not None:
                inner, y_tr_v, future, y_va_v = validation
                X_tr_v = inner[:, self.stock_indices_]
                X_va_v = future[:, self.stock_indices_]
            try:
                r_val = Ridge(alpha=float(self.ridge_alpha), random_state=42).fit(X_tr_v, y_tr_v)
                g_val = self._build_lgbm().fit(X_tr_v, y_tr_v)
                corr_r = max(0.0, self._pearson_corr(r_val.predict(X_va_v), y_va_v))
                corr_g = max(0.0, self._pearson_corr(g_val.predict(X_va_v), y_va_v))
                if (corr_r + corr_g) > 1e-8 and corr_g >= (corr_r + 0.025):
                    w_r = corr_r / (corr_r + corr_g)
                    w_g = corr_g / (corr_r + corr_g)
            except Exception:
                w_r, w_g = 1.0, 0.0

        self.w_ridge_ = float(w_r)
        self.w_lgbm_ = float(w_g)
        self.ridge_ = Ridge(alpha=float(self.ridge_alpha), random_state=42).fit(X_stock, target)
        self.lgbm_ = self._build_lgbm().fit(X_stock, target) if self.w_lgbm_ > 0.0 else None

        full_coef = np.zeros(arr.shape[1], dtype=float)
        for pos, col_i in enumerate(self.stock_indices_):
            full_coef[col_i] = float(self.ridge_.coef_[pos])
        proxy_ridge = Ridge(alpha=float(self.ridge_alpha))
        proxy_ridge.coef_ = full_coef
        proxy_ridge.intercept_ = float(self.ridge_.intercept_)
        self.named_estimators_ = {"ridge": proxy_ridge}
        self.estimators_ = [self.ridge_]
        if self.lgbm_ is not None:
            self.named_estimators_["lgbm"] = self.lgbm_
            self.estimators_.append(self.lgbm_)
        return self

    def predict(self, X):
        arr = np.asarray(X, dtype=float)
        X_stock = arr[:, self.stock_indices_]
        pred = self.ridge_.predict(X_stock)
        if self.lgbm_ is not None and self.w_lgbm_ > 0.0:
            pred = self.w_ridge_ * pred + self.w_lgbm_ * self.lgbm_.predict(X_stock)
        return pred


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
    pit_filter: bool = False,
) -> pd.DataFrame:
    """Delegate causal cross-sectional panel build to decoupled swing.features module."""
    return build_swing_feature_panel(
        historical_data,
        include_targets=include_targets,
        horizon_sessions=horizon_sessions,
        pit_filter=pit_filter,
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
    target_mode: str = "absolute_return",
) -> Pipeline:
    alpha_val = SWING_RIDGE_ALPHA if ridge_alpha is None else float(ridge_alpha)
    regressor: Any = Ridge(alpha=alpha_val)
    if model_family in {"cross_sectional_blend", "stock_only_ml", "paper_purged_ml"}:
        regressor = _StockOnlyMLRegressor(
            feature_names=tuple(SWING_FEATURE_COLUMNS),
            ridge_alpha=alpha_val,
            use_lgbm=bool(ensemble),
        )
    elif ensemble and model_family == "gpu_ensemble" and xgb is not None and lgb is not None:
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
    steps: list[tuple[str, Any]] = [
        ("winsor", _QuantileWinsorizer(0.01, 0.99)),
        ("scaler", StandardScaler()),
    ]
    if target_mode == "cross_sectional_excess":
        mkt_mask = tuple(i for i, col in enumerate(SWING_FEATURE_COLUMNS) if str(col).startswith("mkt_"))
        if mkt_mask:
            steps.append(("mask", _StockFeatureMask(mkt_mask)))
    steps.append(("regressor", regressor))
    return Pipeline(steps)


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


def _model_columns(family):
    if family == "paper_analog":
        from intelligence.swing.market_analog import INPUTS
        return INPUTS + ["dt"]
    if family == "paper_exit_distribution":
        from intelligence.swing.exit_distribution import INPUTS
        return INPUTS
    if family in {"paper_regime_net", "paper_pooled_exit", "paper_exit_distribution"}:
        from intelligence.swing.regime_experts import COLUMNS
        return COLUMNS
    if family == "paper_exit_rank":
        return ["rank_" + c for c in SWING_FEATURE_COLUMNS if not c.startswith("mkt_")]
    return SWING_FEATURE_COLUMNS


def _add_paper_features(panel, *, training=False, horizon=None):
    from intelligence.swing.paper_targets import add_ranks, exit_returns
    add_ranks(panel, [c for c in SWING_FEATURE_COLUMNS if not c.startswith("mkt_")] + ["mom_12_1"])
    if training:
        col = f"exit_{horizon}d"
        panel[col] = exit_returns(panel, horizon, hard_stop=SWING_HARD_STOP_PCT,
                                  arm=SWING_TRAILING_ARM_PCT, lock=SWING_TRAILING_LOCK_PCT,
                                  slip_bps=SWING_SLIPPAGE_BPS)
        panel[col + "_excess"] = panel[col] - panel.groupby("dt")[col].transform("mean")


def _inner_dates(frame):
    """Whole-date split. A training trade must have exited before validation."""
    dates = sorted(frame["dt"].unique())
    cutoff = dates[int(len(dates) * 0.65)]
    train = (frame["dt"] < cutoff) & (frame["label_end"] < cutoff)
    valid = frame["dt"] >= cutoff
    if not train.any() or not valid.any():
        raise ValueError("Insufficient independent dates for paper ensemble validation")
    return train, valid


def _fit_swing_model(
    frame: pd.DataFrame,
    target_column: str = "fwd_15d",
    ridge_alpha: float = SWING_RIDGE_ALPHA,
    ensemble: bool = True,
    model_family: str = "default",
    target_mode: str = "absolute_return",
) -> Pipeline:
    if model_family == "paper_analog":
        from intelligence.swing.market_analog import MarketAnalog
        return Pipeline([("regressor", MarketAnalog().fit(frame))])
    if model_family in {"paper_stock_exits", "paper_trend_exits", "paper_soft_entry", "paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}:
        model_family = "paper_purged_ml"
    if model_family in {"paper_regime_net", "paper_pooled_exit", "paper_exit_distribution"}:
        from intelligence.swing.regime_experts import RegimeExperts
        from intelligence.swing.pooled_exit import PooledExit
        from intelligence.swing.exit_distribution import ExitDistribution
        estimator = {"paper_regime_net": RegimeExperts, "paper_pooled_exit": PooledExit,
                     "paper_exit_distribution": ExitDistribution}[model_family]
        expert = estimator(ridge_alpha).fit(frame, *_inner_dates(frame))
        return Pipeline([("regressor", expert)])
    target = frame[target_column].clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT)
    if target_mode == "cross_sectional_excess" and target_column.endswith("_excess"):
        gross_col = target_column[: -len("_excess")]
        if gross_col in frame.columns:
            empirical_drift = float(
                frame[gross_col].clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT).mean()
            )
            if math.isfinite(empirical_drift):
                target = (target + empirical_drift).clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT)
    pipe = _make_swing_pipeline(
        ridge_alpha,
        ensemble,
        model_family=model_family,
        target_mode=target_mode,
    )
    X = frame[_model_columns(model_family)]
    fit_params = {}
    if model_family == "paper_purged_ml":
        from sklearn.base import clone
        train, valid = _inner_dates(frame)
        # Fit clipping and scaling only on the inner training partition.
        prep = clone(pipe[:-1])
        inner = prep.fit_transform(X.loc[train])
        future = prep.transform(X.loc[valid])
        # Use excess returns directly. Correlations need no future drift estimate.
        raw = frame[target_column].clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT)
        fit_params["regressor__validation"] = (inner, raw.loc[train].to_numpy(), future, raw.loc[valid].to_numpy())
    pipe.fit(X, target, **fit_params)
    reg = pipe.named_steps.get("regressor")
    for est in getattr(reg, "estimators_", []) or []:
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1
        _force_xgb_cpu_inference(est)
    return pipe


def _regime_allocation_pct(
    mkt_above_sma200: float,
    mkt_vol_20: float,
    *,
    max_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    target_ann_vol_pct: float = SWING_TARGET_ANN_VOL_PCT,
    max_vol_pct: float = SWING_EXTREME_VOL_THRESHOLD_PCT,
) -> float:
    """Continuous volatility-targeted exposure gated by long-term market regime."""
    if mkt_above_sma200 < 0.5 or mkt_vol_20 >= float(max_vol_pct):
        return 0.0
    vol_eff = max(float(mkt_vol_20), float(target_ann_vol_pct), 1.0)
    scale = min(1.0, max(0.25, float(target_ann_vol_pct) / vol_eff))
    return round(float(max_allocation_pct) * scale, 2)


from intelligence.swing.backtest import (
    _compute_nifty50_benchmark,
    _simulate_swing_partition_all_offsets,
    _simulate_swing_portfolio_chronological,
)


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
    target_mode: str = "absolute_return",
    rebalance_step: int = SWING_REBALANCE_STEP,
    max_positions: int = SWING_MAX_POSITIONS,
    max_per_sector: int = SWING_MAX_PER_SECTOR,
    max_position_pct: float = SWING_MAX_POSITION_PCT,
    sizing_mode: str = "equal",
    turnover_hysteresis_pct: float = SWING_TURNOVER_HYSTERESIS_PCT,
    target_ann_vol_pct: float = SWING_TARGET_ANN_VOL_PCT,
    drawdown_half_pct: float = 8.0,
    drawdown_halt_pct: float = 12.0,
    extreme_vol_pct: float = SWING_EXTREME_VOL_THRESHOLD_PCT,
    hard_stop_pct: float = SWING_HARD_STOP_PCT,
    trail_arm_pct: float = SWING_TRAILING_ARM_PCT,
    trail_lock_pct: float = SWING_TRAILING_LOCK_PCT,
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
    tune_family = model_family if model_family in {"cross_sectional_blend", "stock_only_ml"} else "default"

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
            tr = tr[tr["label_end"] < oos_s]
            val = clean_dev[(clean_dev["dt"] >= oos_s) & (clean_dev["dt"] <= oos_e)].copy()
            if len(tr) < 100 or val.empty:
                continue
            mdl = _fit_swing_model(
                tr, target_column, float(alpha), ensemble=False, model_family=tune_family, target_mode=target_mode
            )
            val["pred_15d"] = mdl.predict(val[SWING_FEATURE_COLUMNS])
            fold_preds.append(val)
            ic_vals = val.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[target_column].rank()), include_groups=False)
            if len(ic_vals):
                fold_ics.append(float(ic_vals.dropna().mean()))
        if not fold_preds:
            continue
        val_cat = pd.concat(fold_preds, ignore_index=True)
        offsets = (0, int(rebalance_step) // 2) if int(rebalance_step) >= 10 else (0,)
        for buf in SWING_ENTRY_BUFFER_GRID:
            n_trials += 1
            off_srs: list[float] = []
            off_rets: list[float] = []
            for off in offsets:
                sim = _simulate_swing_portfolio_chronological(
                    val_cat,
                    initial_capital=initial_capital,
                    target_column=target_column,
                    entry_buffer_pct=float(buf),
                    horizon_sessions=horizon_sessions,
                    rebalance_step=int(rebalance_step),
                    max_positions=int(max_positions),
                    max_per_sector=int(max_per_sector),
                    max_position_pct=float(max_position_pct),
                    regime_throttling=regime_throttling,
                    inverse_volatility=inverse_volatility,
                    sizing_mode=sizing_mode,
                    turnover_hysteresis_pct=float(turnover_hysteresis_pct),
                    target_ann_vol_pct=float(target_ann_vol_pct),
                    drawdown_half_pct=float(drawdown_half_pct),
                    drawdown_halt_pct=float(drawdown_halt_pct),
                    extreme_vol_pct=float(extreme_vol_pct),
                    hard_stop_pct=float(hard_stop_pct),
                    trail_arm_pct=float(trail_arm_pct),
                    trail_lock_pct=float(trail_lock_pct),
                    total_allocation_pct=total_allocation_pct,
                    rebalance_offset=off,
                )
                n_trades = int(sim.get("trades") or sim.get("total_trades") or 0)
                sr_o = float(sim.get("sharpe_ratio") or 0.0)
                if n_trades >= 5 and math.isfinite(sr_o):
                    off_srs.append(float(np.clip(sr_o, -3.0, 5.0)))
                off_rets.append(float(sim.get("return_pct") or 0.0))
            sr = float(np.mean(off_srs)) if off_srs else 0.0
            ret_m = float(np.mean(off_rets)) if off_rets else 0.0
            if off_srs:
                trial_sharpes.append(sr)
            mean_ic = float(np.mean(fold_ics)) if fold_ics else 0.0
            score = sr + 8.0 * mean_ic + 0.05 * ret_m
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
    sizing_mode: str = "equal",
    turnover_hysteresis_pct: float = SWING_TURNOVER_HYSTERESIS_PCT,
    fallback_mode: str = "cash",
    run_cpcv: bool = True,
    run_model_comparison: bool = True,
    rebalance_step: int = SWING_REBALANCE_STEP,
    max_positions: int = SWING_MAX_POSITIONS,
    max_per_sector: int = SWING_MAX_PER_SECTOR,
    max_position_pct: float = SWING_MAX_POSITION_PCT,
    config_profile: str = "default",
    max_vol_pct: float | None = None,
    target_ann_vol_pct: float | None = None,
    drawdown_half_pct: float | None = None,
    drawdown_halt_pct: float | None = None,
    hard_stop_pct: float | None = None,
    trail_arm_pct: float | None = None,
    trail_lock_pct: float | None = None,
) -> dict[str, Any]:
    """Evaluate a PIT CNC swing strategy with quality audit, Triple-Barrier Meta-Label, LambdaRank, Baseline, CPCV, HRP, DSR & immutable 2026 holdout."""
    from backtesting.historical_constituents import (
        NIFTY50_CONSTITUENT_WINDOWS,
        fetch_missing_pit_constituents,
        is_pit_constituent,
    )
    from backtesting.metrics import deflated_sharpe_ratio
    from core.config import get_settings
    from core.experiment_config import SwingExperimentConfig, get_swing_experiment_config, log_experiment_run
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
    effective_sizing_mode = (
        "equal"
        if not inverse_volatility
        else sizing_mode
        if sizing_mode in {"hrp", "inverse_vol"}
        else "inverse_vol"
    )
    purge_sessions = max(SWING_PURGE_SESSIONS, horizon + 2)
    effective_rebalance_step = max(1, int(rebalance_step))
    effective_max_positions = max(1, int(max_positions))
    effective_max_per_sector = max(1, int(max_per_sector))
    effective_max_position_pct = float(max_position_pct)
    profile_cfg = get_swing_experiment_config(config_profile)
    effective_max_vol_pct = float(
        max_vol_pct if max_vol_pct is not None else profile_cfg.extreme_vol_threshold_pct
    )
    effective_target_ann_vol_pct = float(
        target_ann_vol_pct if target_ann_vol_pct is not None else profile_cfg.target_ann_vol_pct
    )
    effective_dd_half_pct = float(
        drawdown_half_pct if drawdown_half_pct is not None else profile_cfg.drawdown_half_pct
    )
    effective_dd_halt_pct = float(
        drawdown_halt_pct if drawdown_halt_pct is not None else profile_cfg.drawdown_halt_pct
    )
    effective_hard_stop_pct = float(
        hard_stop_pct if hard_stop_pct is not None else profile_cfg.hard_stop_pct
    )
    effective_trail_arm_pct = float(
        trail_arm_pct if trail_arm_pct is not None else profile_cfg.trail_arm_pct
    )
    effective_trail_lock_pct = float(
        trail_lock_pct if trail_lock_pct is not None else profile_cfg.trail_lock_pct
    )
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

    panel = build_swing_panel(combined_data, include_targets=True, horizon_sessions=horizon, pit_filter=apply_pit)
    feature_cols = _model_columns(model_family)
    trend_filter = model_family in {"paper_trend_exits", "paper_shrunk_trend", "paper_breadth"}
    weak_stock_discount = SWING_MIN_EDGE_BUFFER_PCT if model_family == "paper_soft_entry" else None
    adjust_exits = model_family in {"paper_stock_exits", "paper_trend_exits", "paper_soft_entry", "paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}
    if adjust_exits:
        from intelligence.swing.paper_targets import ExitAdjustment, ShrunkExitAdjustment
        adjustment_cls = ShrunkExitAdjustment if model_family in {"paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"} else ExitAdjustment
        if model_family == "paper_breadth":
            from intelligence.swing.paper_targets import BreadthExitAdjustment
            adjustment_cls = BreadthExitAdjustment
        if (apply_pit or auto_tune or run_cpcv or evaluate_horizons or run_model_comparison
                or turnover_hysteresis_pct != 0 or target_mode != "cross_sectional_excess"):
            raise ValueError("Stock exit calibration requires the fixed maturity paper configuration")
        _add_paper_features(panel, training=True, horizon=horizon)
        if model_family in {"paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}:
            from intelligence.swing.regime_experts import prepare
            reference_budget = initial_capital * min(effective_max_position_pct, total_allocation_pct / effective_max_positions) / 100
            prepare(panel, reference_budget, compute_swing_trade_cost_inr, SWING_SLIPPAGE_BPS, panel[f"exit_{horizon}d"])
    if model_family == "paper_exit_rank":
        if apply_pit or auto_tune or run_cpcv or evaluate_horizons or run_model_comparison:
            raise ValueError("Use the fixed paper research configuration for exit-aware ranks")
        _add_paper_features(panel, training=True, horizon=horizon)
        target_column = f"exit_{horizon}d" + ("_excess" if target_mode == "cross_sectional_excess" else "")
    if model_family in {"paper_regime_net", "paper_pooled_exit", "paper_exit_distribution", "paper_analog"}:
        from intelligence.swing.regime_experts import prepare
        if auto_tune or run_cpcv or evaluate_horizons or run_model_comparison or target_mode != "absolute_return":
            raise ValueError("Use fixed net-return paper configuration")
        _add_paper_features(panel, training=True, horizon=horizon)
        reference_budget = initial_capital * min(effective_max_position_pct, total_allocation_pct / effective_max_positions) / 100
        prepare(panel, reference_budget, compute_swing_trade_cost_inr, SWING_SLIPPAGE_BPS, panel[f"exit_{horizon}d"])
        target_column = "exit_net"
    required_columns = [*feature_cols, fwd_col, target_column]
    if model_family in {"paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}:
        required_columns.append("exit_net")
    clean_all = panel.dropna(subset=required_columns).copy()

    pit_meta["filtered_non_constituent_rows"] = int(panel.attrs.get("pit_removed", 0))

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
    post_lock = []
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
        elif holdout_start_date == SWING_IMMUTABLE_HOLDOUT_START:
            # Do not consume a partially accumulated holdout as fallback research.
            clean_all = clean_all[clean_all["label_end"] < lock_ts]
            clean = clean[clean["label_end"] < lock_ts]
            if extra_clean is not None:
                extra_clean = extra_clean[extra_clean["label_end"] < lock_ts]
            all_dates = sorted(clean["dt"].unique())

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

    n_trials = 0
    trial_sharpes: list[float] = []

    def _training_window(cutoff, test_start):
        # A missing session can extend the actual label horizon beyond a row-count purge.
        nonlocal n_trials
        base = clean[(clean["dt"] <= cutoff) & (clean["label_end"] < test_start)]
        extra = None
        if extra_clean is not None:
            extra = extra_clean[(extra_clean["dt"] <= cutoff) & (extra_clean["label_end"] < test_start)]
        if ridge_alpha is None and auto_tune:
            alpha, buffer, trials, sharpes = _tune_hyperparameters_inner_cv(
                base, sorted(base["dt"].unique()), target_column=target_column, ensemble=ensemble,
                model_family=model_family, initial_capital=initial_capital,
                regime_throttling=regime_throttling, inverse_volatility=inverse_volatility,
                total_allocation_pct=total_allocation_pct, horizon_sessions=horizon,
                purge_sessions=purge_sessions, extra_clean=extra,
                target_mode=target_mode,
                rebalance_step=effective_rebalance_step,
                max_positions=effective_max_positions,
                max_per_sector=effective_max_per_sector,
                max_position_pct=effective_max_position_pct,
                sizing_mode=effective_sizing_mode,
                turnover_hysteresis_pct=turnover_hysteresis_pct,
                target_ann_vol_pct=effective_target_ann_vol_pct,
                drawdown_half_pct=effective_dd_half_pct,
                drawdown_halt_pct=effective_dd_halt_pct,
                extreme_vol_pct=effective_max_vol_pct,
                hard_stop_pct=effective_hard_stop_pct,
                trail_arm_pct=effective_trail_arm_pct,
                trail_lock_pct=effective_trail_lock_pct,
            )
            n_trials += trials
            trial_sharpes.extend(sharpes)
        else:
            alpha = float(SWING_RIDGE_ALPHA if ridge_alpha is None else ridge_alpha)
            buffer = SWING_MIN_EDGE_BUFFER_PCT if target_mode == "absolute_return" or model_family in {"paper_purged_ml", "paper_stock_exits", "paper_trend_exits", "paper_soft_entry", "paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"} else 0.0
            n_trials = 1
        tr = pd.concat([base, extra], ignore_index=True) if extra is not None else base
        return tr, alpha, buffer

    def paired_metrics(train, evaluation):
        results = adjustment_cls.metrics(evaluation, horizon)
        if model_family == "paper_shrunk_trend":
            from intelligence.swing.exit_distribution import ExitDistribution, INPUTS
            # Refit the prior sign model on identical dates, stocks and net labels.
            if train[INPUTS].isna().any().any() or evaluation[INPUTS].isna().any().any():
                raise ValueError("Missing input in matched accuracy comparison")
            baseline = ExitDistribution(selected_alpha).fit(train, *_inner_dates(train))
            previous = baseline.probability(evaluation)
            actual = evaluation.exit_net.to_numpy() > 0
            results["paired_baseline_accuracy_pct"] = float(((previous > .5) == actual).mean()*100)
            results["paired_baseline_brier"] = float(np.mean((previous-actual)**2))
        return results

    dev_folds: list[dict[str, Any]] = []
    oof_dev_frames: list[pd.DataFrame] = []
    oos_daily_returns: list[float] = []
    oos_periods: list[float] = []
    period_returns: list[float] = []
    def returns_from_pnl(pnls):
        balance = float(initial_capital)
        returns = []
        for pnl in pnls:
            if balance <= 0 or not np.isfinite(pnl):
                raise ValueError("Invalid chronological period balance")
            returns.append(float(pnl) / balance * 100)
            balance += float(pnl)
        return returns
    oos_excess: list[float] = []
    oos_trades: list[float] = []
    all_ics: list[float] = []

    for idx, bucket in enumerate(fold_buckets, start=1):
        oos_start, oos_end = bucket[0], bucket[-1]
        oos_idx = dev_dates.index(oos_start)
        tr_cutoff = dev_dates[max(0, oos_idx - purge_sessions)]
        tr, selected_alpha, selected_buffer = _training_window(tr_cutoff, oos_start)
        oos = clean[(clean["dt"] >= oos_start) & (clean["dt"] <= oos_end)].copy()
        model = _fit_swing_model(tr, target_column, selected_alpha, ensemble, model_family=model_family, target_mode=target_mode)
        oos["pred_15d"] = model.predict(oos[feature_cols])
        if adjust_exits:
            adjustment_cls(trend_filter=trend_filter, weak_stock_discount=weak_stock_discount).fit(tr, horizon).apply(oos)
        oof_dev_frames.append(oos)

        fold_res = _simulate_swing_partition_all_offsets(
            oos,
            initial_capital=initial_capital,
            target_column=target_column,
            entry_threshold=selected_buffer,
            regime_throttling=regime_throttling,
            inverse_volatility=inverse_volatility,
            sizing_mode=effective_sizing_mode,
            turnover_hysteresis_pct=turnover_hysteresis_pct,
            fallback_mode=fallback_mode,
            nifty_closes_by_dt=nifty_closes_by_dt,
            total_allocation_pct=total_allocation_pct,
            horizon_sessions=horizon,
            rebalance_step=effective_rebalance_step,
            max_positions=effective_max_positions,
            max_per_sector=effective_max_per_sector,
            max_position_pct=effective_max_position_pct,
            target_ann_vol_pct=effective_target_ann_vol_pct,
            drawdown_half_pct=effective_dd_half_pct,
            drawdown_halt_pct=effective_dd_halt_pct,
            extreme_vol_pct=effective_max_vol_pct,
            stcg_tax_rate_pct=stcg_rate_pct,
            hard_stop_pct=effective_hard_stop_pct,
            trail_arm_pct=effective_trail_arm_pct,
            trail_lock_pct=effective_trail_lock_pct,
        )
        bench_ew = _simulate_swing_portfolio_chronological(
            oos,
            initial_capital=initial_capital,
            equal_weight_benchmark=True,
            target_column=target_column,
            total_allocation_pct=total_allocation_pct,
            horizon_sessions=horizon,
            rebalance_step=effective_rebalance_step,
            stcg_tax_rate_pct=stcg_rate_pct,
            rebalance_offset=0,
        )
        bench_nifty = _compute_nifty50_benchmark(
            combined_data, oos_start, oos_end, initial_capital=initial_capital, stcg_tax_rate_pct=stcg_rate_pct,
        )
        oos_daily_returns.extend(fold_res.pop("_daily_returns"))
        fold_res.pop("_excess_alpha")
        # Compare net, executable offset-zero equity paths, including rejected orders.
        fold_excess = np.subtract(returns_from_pnl(fold_res["_period_pnls"]),
                                  returns_from_pnl(bench_ew["period_pnls"])).tolist()
        oos_excess.extend(fold_excess)
        fold_res["signal_alpha_ci_pct"] = fold_res["excess_alpha_95pct_ci_pct"]
        fold_res["mean_excess_alpha_pct"] = float(np.mean(fold_excess)) if fold_excess else 0.0
        fold_res["excess_alpha_95pct_ci_pct"] = block_bootstrap_mean_ci(
            fold_excess, block_size=max(1, horizon // effective_rebalance_step), decimals=3)
        period_returns.extend(returns_from_pnl(fold_res["_period_pnls"]))
        oos_periods.extend(fold_res.pop("_period_pnls"))
        oos_trades.extend(fold_res.pop("_trade_pnls"))
        all_ics.append(fold_res["mean_daily_spearman_ic"])
        if adjust_exits:
            fold_res["exit_prediction"] = paired_metrics(tr, oos)
        if model_family in {"paper_pooled_exit", "paper_exit_distribution", "paper_analog"}:
            fold_res["net_accuracy"] = model.named_steps["regressor"].diagnostics(oos, selected_buffer)
        fold_res["fold"] = f"dev_fold_{idx}"
        fold_res["training_label_end"] = tr["label_end"].max().isoformat()
        fold_res["first_test_date"] = pd.Timestamp(oos_start).isoformat()
        fold_res["ridge_alpha"] = selected_alpha
        fold_res["entry_buffer_pct"] = selected_buffer
        fold_res["benchmark_equal_weight_profit"] = bench_ew["net_profit"]
        fold_res["benchmark_equal_weight_return_pct"] = bench_ew["return_pct"]
        fold_res["benchmark_nifty50_buy_hold_profit"] = bench_nifty["net_profit"]
        fold_res["benchmark_nifty50_buy_hold_return_pct"] = bench_nifty["return_pct"]
        dev_folds.append(fold_res)

    # Strict zero-leakage immutable final holdout evaluation
    ho_train, selected_alpha, selected_buffer = _training_window(holdout_train_cutoff, holdout_start)
    ho_test = clean[clean["dt"] >= holdout_start].copy()
    ho_end_dt = ho_test["dt"].max()
    ho_model = _fit_swing_model(ho_train, target_column, selected_alpha, ensemble, model_family=model_family, target_mode=target_mode)
    ho_test["pred_15d"] = ho_model.predict(ho_test[feature_cols])

    if adjust_exits:
        adjustment_cls(trend_filter=trend_filter, weak_stock_discount=weak_stock_discount).fit(ho_train, horizon).apply(ho_test)
    holdout_res = _simulate_swing_partition_all_offsets(
        ho_test,
        initial_capital=initial_capital,
        target_column=target_column,
        entry_threshold=selected_buffer,
        regime_throttling=regime_throttling,
        inverse_volatility=inverse_volatility,
        sizing_mode=effective_sizing_mode,
        turnover_hysteresis_pct=turnover_hysteresis_pct,
        fallback_mode=fallback_mode,
        nifty_closes_by_dt=nifty_closes_by_dt,
        total_allocation_pct=total_allocation_pct,
        horizon_sessions=horizon,
        rebalance_step=effective_rebalance_step,
        max_positions=effective_max_positions,
        max_per_sector=effective_max_per_sector,
        max_position_pct=effective_max_position_pct,
        target_ann_vol_pct=effective_target_ann_vol_pct,
        drawdown_half_pct=effective_dd_half_pct,
        drawdown_halt_pct=effective_dd_halt_pct,
        extreme_vol_pct=effective_max_vol_pct,
        stcg_tax_rate_pct=stcg_rate_pct,
        hard_stop_pct=effective_hard_stop_pct,
        trail_arm_pct=effective_trail_arm_pct,
        trail_lock_pct=effective_trail_lock_pct,
    )
    holdout_ew = _simulate_swing_portfolio_chronological(
        ho_test,
        initial_capital=initial_capital,
        equal_weight_benchmark=True,
        target_column=target_column,
        total_allocation_pct=total_allocation_pct,
        horizon_sessions=horizon,
        rebalance_step=effective_rebalance_step,
        stcg_tax_rate_pct=stcg_rate_pct,
        rebalance_offset=0,
    )
    holdout_nifty = _compute_nifty50_benchmark(
        combined_data, holdout_start, ho_end_dt, initial_capital=initial_capital, stcg_tax_rate_pct=stcg_rate_pct,
    )

    oos_daily_returns.extend(holdout_res.pop("_daily_returns"))
    holdout_res.pop("_excess_alpha")
    ho_excess = np.subtract(returns_from_pnl(holdout_res["_period_pnls"]),
                            returns_from_pnl(holdout_ew["period_pnls"])).tolist()
    oos_excess.extend(ho_excess)
    holdout_res["signal_alpha_ci_pct"] = holdout_res["excess_alpha_95pct_ci_pct"]
    holdout_res["mean_excess_alpha_pct"] = float(np.mean(ho_excess)) if ho_excess else 0.0
    holdout_res["excess_alpha_95pct_ci_pct"] = block_bootstrap_mean_ci(
        ho_excess, block_size=max(1, horizon // effective_rebalance_step), decimals=3)
    holdout_returns = returns_from_pnl(holdout_res["_period_pnls"])
    period_returns.extend(holdout_returns)
    oos_periods.extend(holdout_res.pop("_period_pnls"))
    oos_trades.extend(holdout_res.pop("_trade_pnls"))
    if adjust_exits:
        holdout_res["exit_prediction"] = paired_metrics(ho_train, ho_test)
        holdout_res["training_label_end"] = ho_train["label_end"].max().isoformat()
    if model_family in {"paper_pooled_exit", "paper_exit_distribution", "paper_analog"}:
        holdout_res["net_accuracy"] = ho_model.named_steps["regressor"].diagnostics(ho_test, selected_buffer)
        holdout_res["training_label_end"] = ho_train["label_end"].max().isoformat()
    holdout_res["benchmark_equal_weight_profit"] = holdout_ew["net_profit"]
    holdout_res["benchmark_equal_weight_return_pct"] = holdout_ew["return_pct"]
    holdout_res["benchmark_nifty50_buy_hold_profit"] = holdout_nifty["net_profit"]
    holdout_res["benchmark_nifty50_buy_hold_return_pct"] = holdout_nifty["return_pct"]
    holdout_res["benchmark_nifty50_max_drawdown_pct"] = holdout_nifty["max_drawdown_pct"]

    # Head-to-head model & rule comparison on immutable blind holdout (net of rupee fees & 20% STCG)
    model_comparison: dict[str, Any] = {}
    if run_model_comparison and not ho_test.empty:
        def _eval_ho(df_sc: pd.DataFrame, *, fback: str = "cash", smode: str = sizing_mode if inverse_volatility else "equal") -> dict[str, Any]:
            s = _simulate_swing_portfolio_chronological(
                df_sc,
                initial_capital=initial_capital,
                target_column=target_column,
                entry_buffer_pct=selected_buffer,
                horizon_sessions=horizon,
                rebalance_step=effective_rebalance_step,
                max_positions=effective_max_positions,
                max_per_sector=effective_max_per_sector,
                max_position_pct=effective_max_position_pct,
                regime_throttling=regime_throttling,
                inverse_volatility=inverse_volatility,
                sizing_mode=smode,
                turnover_hysteresis_pct=turnover_hysteresis_pct,
                target_ann_vol_pct=effective_target_ann_vol_pct,
                drawdown_half_pct=effective_dd_half_pct,
                drawdown_halt_pct=effective_dd_halt_pct,
                fallback_mode=fback,
                nifty_closes_by_dt=nifty_closes_by_dt,
                total_allocation_pct=total_allocation_pct,
                rebalance_offset=0,
                stcg_tax_rate_pct=stcg_rate_pct,
                hard_stop_pct=effective_hard_stop_pct,
                trail_arm_pct=effective_trail_arm_pct,
                trail_lock_pct=effective_trail_lock_pct,
            )
            ic_s = df_sc.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[target_column].rank()), include_groups=False)
            return {
                "net_profit_inr": float(s["net_profit"]),
                "return_pct": float(s["return_pct"]),
                "profit_factor": s["profit_factor"],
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
                tb_oof = tb_oof.dropna(subset=[tb_col])
                if len(tb_oof) >= 40:
                    meta_mdl = MetaLabelGateModel(threshold=0.50).fit(
                        tb_oof, tb_oof["pred_15d"].to_numpy(float), tb_oof[tb_col].to_numpy(int)
                    )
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

        # 4. Pure Per-Date Cross-Sectional Z-Score Ridge (no raw collinear duplicates)
        cs_z_cols = [c for c in ho_train.columns if c.endswith("_cs_z")]
        cs_z_res: dict[str, Any] = {}
        if len(cs_z_cols) >= 5:
            try:
                mkt_cols = [c for c in ("mkt_above_sma50", "mkt_above_sma200", "mkt_vol_20") if c in ho_train.columns]
                z_feats = cs_z_cols + mkt_cols
                z_pipe = Pipeline([
                    ("winsor", _QuantileWinsorizer()),
                    ("scaler", StandardScaler()),
                    ("regressor", Ridge(alpha=selected_alpha)),
                ]).fit(
                    ho_train[z_feats],
                    ho_train[target_column].clip(-SWING_TARGET_CLIP_PCT, SWING_TARGET_CLIP_PCT),
                )
                ho_csz = ho_test.copy()
                ho_csz["pred_15d"] = z_pipe.predict(ho_csz[z_feats])
                cs_z_res = _eval_ho(ho_csz, fback="cash")
            except Exception as exc:
                logger.debug("Pure CS-Z model shootout skipped: %s", exc)

        # 5. Nifty 50 ETF Fallback comparison on idle cash
        etf_fb_res = {"status": "disabled", "reason": "ETF execution timing not validated"}

        model_comparison = {
            "primary_strategy": {
                "net_profit_inr": holdout_res["mean_net_profit"],
                "return_pct": holdout_res["return_pct"],
                "profit_factor": holdout_res["mean_profit_factor"],
                "sharpe_ratio": holdout_res["sharpe_ratio"],
                "max_drawdown_pct": holdout_res["daily_mtm_max_drawdown_pct"],
                "mean_daily_ic": holdout_res["mean_daily_spearman_ic"],
                "sizing_mode": effective_sizing_mode,
            },
            "simple_baseline_12_1_quality": base_res,
            "pure_cs_z_ridge": cs_z_res,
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
            "pure_cs_z_beats_primary": bool(
                cs_z_res and float(cs_z_res.get("mean_daily_ic") or 0.0) > float(holdout_res["mean_daily_spearman_ic"])
            ),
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
                fit_fn=lambda tr_df: _fit_swing_model(
                    tr_df,
                    target_column,
                    selected_alpha,
                    ensemble=False,
                    model_family=(
                        model_family
                        if model_family in {"cross_sectional_blend", "stock_only_ml", "paper_purged_ml"}
                        else "default"
                    ),
                    target_mode=target_mode,
                ),
                sim_fn=lambda te_df: _simulate_swing_portfolio_chronological(
                    te_df,
                    initial_capital=initial_capital,
                    target_column=target_column,
                    entry_buffer_pct=selected_buffer,
                    horizon_sessions=horizon,
                    rebalance_step=effective_rebalance_step,
                    max_positions=effective_max_positions,
                    max_per_sector=effective_max_per_sector,
                    max_position_pct=effective_max_position_pct,
                    regime_throttling=regime_throttling,
                    inverse_volatility=inverse_volatility,
                    sizing_mode=effective_sizing_mode,
                    turnover_hysteresis_pct=turnover_hysteresis_pct,
                    target_ann_vol_pct=effective_target_ann_vol_pct,
                    drawdown_half_pct=effective_dd_half_pct,
                    drawdown_halt_pct=effective_dd_halt_pct,
                    total_allocation_pct=total_allocation_pct,
                    rebalance_offset=0,
                    stcg_tax_rate_pct=stcg_rate_pct,
                    hard_stop_pct=effective_hard_stop_pct,
                    trail_arm_pct=effective_trail_arm_pct,
                    trail_lock_pct=effective_trail_lock_pct,
                ),
                n_blocks=6,
                n_test_blocks=2,
                purge_sessions=purge_sessions,
            )
        except Exception as exc:
            logger.debug("CPCV validation skipped: %s", exc)

    # PSI feature distribution shift audit (dev train vs blind holdout)
    psi_feature_drift = (
        evaluate_feature_drift(ho_train, ho_test, [c for c in feature_cols if c != "dt"])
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
                rebalance_step=effective_rebalance_step,
                max_positions=effective_max_positions,
                max_per_sector=effective_max_per_sector,
                max_position_pct=effective_max_position_pct,
                regime_throttling=regime_throttling,
                inverse_volatility=inverse_volatility,
                sizing_mode=effective_sizing_mode,
                turnover_hysteresis_pct=turnover_hysteresis_pct,
                target_ann_vol_pct=effective_target_ann_vol_pct,
                drawdown_half_pct=effective_dd_half_pct,
                drawdown_halt_pct=effective_dd_halt_pct,
                total_allocation_pct=total_allocation_pct,
                rebalance_offset=0,
                stcg_tax_rate_pct=stcg_rate_pct,
                hard_stop_pct=effective_hard_stop_pct,
                trail_arm_pct=effective_trail_arm_pct,
                trail_lock_pct=effective_trail_lock_pct,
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
                "profit_factor": c_sim["profit_factor"],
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
                p_h = build_swing_panel(combined_data, include_targets=True, horizon_sessions=int(h_days), pit_filter=apply_pit)
                fwd_h = f"fwd_{h_days}d"
                tgt_h = fwd_h if target_mode == "absolute_return" else f"fwd_{h_days}d_excess"
                c_h = p_h.dropna(subset=[*SWING_FEATURE_COLUMNS, fwd_h, tgt_h]).copy()
                if apply_pit:
                    c_h = c_h.loc[[is_pit_constituent(s, d, strict=True) for s, d in zip(c_h["symbol"], c_h["dt"])]].copy()
                c_h = c_h[c_h["symbol"].isin(evaluation_symbols)]
                p_cut = dev_dates[-min(len(dev_dates), int(h_days) + 2)]
                tr_h = c_h[(c_h["dt"] <= p_cut) & (c_h["label_end"] < holdout_start)]
                te_h = c_h[c_h["dt"] >= holdout_start].copy()
                if len(tr_h) >= 200 and not te_h.empty:
                    m_h = _fit_swing_model(
                        tr_h,
                        tgt_h,
                        selected_alpha,
                        ensemble=False,
                        model_family=(
                            model_family
                            if model_family in {"cross_sectional_blend", "stock_only_ml", "paper_purged_ml"}
                            else "default"
                        ),
                        target_mode=target_mode,
                    )
                    te_h["pred_15d"] = m_h.predict(te_h[SWING_FEATURE_COLUMNS])
                    ic_h = te_h.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[tgt_h].rank()), include_groups=False)
                    sim_h = _simulate_swing_portfolio_chronological(
                        te_h,
                        initial_capital=initial_capital,
                        target_column=tgt_h,
                        entry_buffer_pct=selected_buffer,
                        horizon_sessions=int(h_days),
                        rebalance_step=effective_rebalance_step,
                        max_positions=effective_max_positions,
                        max_per_sector=effective_max_per_sector,
                        max_position_pct=effective_max_position_pct,
                        regime_throttling=regime_throttling,
                        inverse_volatility=inverse_volatility,
                        sizing_mode=effective_sizing_mode,
                        turnover_hysteresis_pct=turnover_hysteresis_pct,
                        target_ann_vol_pct=effective_target_ann_vol_pct,
                        drawdown_half_pct=effective_dd_half_pct,
                        drawdown_halt_pct=effective_dd_halt_pct,
                        total_allocation_pct=total_allocation_pct,
                        rebalance_offset=0,
                        stcg_tax_rate_pct=stcg_rate_pct,
                        hard_stop_pct=effective_hard_stop_pct,
                        trail_arm_pct=effective_trail_arm_pct,
                        trail_lock_pct=effective_trail_lock_pct,
                    )
                    horizon_sensitivity[f"{h_days}d"] = {
                        "horizon_sessions": int(h_days),
                        "mean_daily_ic": round(float(ic_h.dropna().mean()), 4) if len(ic_h.dropna()) else 0.0,
                        "net_profit_inr": float(sim_h["net_profit"]),
                        "return_pct": float(sim_h["return_pct"]),
                        "profit_factor": sim_h["profit_factor"],
                        "max_drawdown_pct": float(sim_h["max_drawdown_pct"]),
                        "sharpe_ratio": float(sim_h["sharpe_ratio"]),
                    }
            except Exception as exc:
                logger.debug("Horizon sensitivity skipped for %sd: %s", h_days, exc)

    # Fit production artifact on full labeled dataset
    full_train = pd.concat([clean, extra_clean], ignore_index=True) if extra_clean is not None else clean
    final_model = _fit_swing_model(
        full_train, target_column, selected_alpha, ensemble, model_family=model_family, target_mode=target_mode
    )
    final_regressor = final_model.named_steps["regressor"]
    ridge_model = (
        final_regressor.named_estimators_["ridge"]
        if hasattr(final_regressor, "named_estimators_") and "ridge" in final_regressor.named_estimators_
        else final_regressor
    )
    coefs = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(feature_cols, getattr(ridge_model, "coef_", ())),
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
    combined_pf = round(gw / gl, 2) if gl > 0 else None
    block_sz = max(1, horizon // effective_rebalance_step)
    excess_ci = block_bootstrap_mean_ci(oos_excess, block_size=block_sz, decimals=3)
    period_ci = block_bootstrap_mean_ci(oos_periods, block_size=block_sz, decimals=2)

    combined_trials = max(1, n_trials + len(model_comparison) + int(cpcv_summary.get("paths") or 0))
    if adjust_exits:
        # Four forecasts at two slot counts, three stop adjustments and two sign filters.
        combined_trials = max(combined_trials, 4 * 2 + 3 + 2)
        if trend_filter:
            # Include three entry policies and two additional probability diagnostics.
            combined_trials += 5
        if weak_stock_discount is not None:
            # Earlier trend experiments, six revised entry rules, two sign models.
            combined_trials += 5 + 6 + 2
    if model_family in {"paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}:
        combined_trials = max(combined_trials, 35 if trend_filter else 34)
        if model_family == "paper_breadth":
            combined_trials = max(combined_trials, 37)
    if model_family == "paper_exit_distribution":
        # Include earlier paper research trials when assessing the new candidate.
        combined_trials = max(combined_trials, 33)
    if model_family == "paper_analog":
        combined_trials = max(combined_trials, 38)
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
        "locked_holdout_available": use_calendar_lock and holdout_start_date == SWING_IMMUTABLE_HOLDOUT_START,
        "data_quality_passed": data_quality_audit.get("passed") is True,
        "point_in_time_membership": apply_pit,
        "combined_oos_net_profit_positive": bool(combined_net > 0),
        "combined_oos_profit_factor_ge_1_25": bool(gl > 0 and gw / gl >= 1.25),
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
        rebalance_step=effective_rebalance_step,
        max_positions=effective_max_positions,
        max_per_sector=effective_max_per_sector,
        max_position_pct=effective_max_position_pct,
        total_allocation_pct=float(total_allocation_pct),
        production_allocation_pct=float(total_allocation_pct),
        ridge_alpha_default=float(selected_alpha),
        entry_edge_buffer_pct=float(selected_buffer),
        turnover_hysteresis_pct=float(turnover_hysteresis_pct),
        target_ann_vol_pct=effective_target_ann_vol_pct,
        extreme_vol_threshold_pct=effective_max_vol_pct,
        drawdown_half_pct=effective_dd_half_pct,
        drawdown_halt_pct=effective_dd_halt_pct,
        hard_stop_pct=effective_hard_stop_pct,
        trail_arm_pct=effective_trail_arm_pct,
        trail_lock_pct=effective_trail_lock_pct,
        regime_throttling=bool(regime_throttling),
        sizing_mode=effective_sizing_mode,
        fallback_mode=fallback_mode if fallback_mode in ("nifty_etf", "cash") else "cash",
        holdout_start_date=holdout_start_date,
        stcg_tax_rate_pct=stcg_rate_pct,
    )
    report = {
        "schema_version": SWING_SCHEMA_VERSION,
            "architecture": f"{model_family}_{horizon}d" if adjust_exits or model_family in {"paper_regime_net", "paper_pooled_exit", "paper_exit_distribution", "paper_analog"} else (
                f"long_only_{horizon}d_cnc_stock_only_ml_staggered_{effective_rebalance_step}d"
                if model_family in {"cross_sectional_blend", "stock_only_ml", "paper_purged_ml"}
                else (
                f"long_only_{horizon}d_cnc_ridge_hgb_xgb_lgbm_ensemble_staggered_{effective_rebalance_step}d"
                if (ensemble and model_family == "gpu_ensemble")
                else (
                    f"long_only_{horizon}d_cnc_ridge_hgb_ensemble_staggered_{effective_rebalance_step}d"
                    if ensemble
                    else f"long_only_{horizon}d_cnc_ridge_staggered_{effective_rebalance_step}d"
                )
            )
        ),
        "experiment_config": exp_cfg.to_dict(),
        "holdout_policy": holdout_policy,
        "holdout_progress": {"start_date": holdout_start_date, "labeled_sessions": len(post_lock),
                             "minimum_sessions": 40, "calendar_locked": use_calendar_lock},
        "data_quality_audit": data_quality_audit,
        "pit_constituency_audit": pit_meta,
        "model_configuration": {
            "target_mode": target_mode,
            "target_column": target_column,
            "horizon_sessions": horizon,
            "ridge_alpha": selected_alpha,
            "entry_edge_buffer_pct": selected_buffer,
            "inner_cv_trials": combined_trials,
            "feature_count": len(feature_cols),
            "config_profile": str(config_profile),
            "ensemble": ensemble,
            "model_family": model_family,
            "regime_throttling": regime_throttling,
            "inverse_volatility": inverse_volatility,
            "sizing_mode": effective_sizing_mode,
            "turnover_hysteresis_pct": float(turnover_hysteresis_pct),
            "fallback_mode": fallback_mode,
            "rebalance_step": effective_rebalance_step,
            "max_positions": effective_max_positions,
            "max_per_sector": effective_max_per_sector,
            "max_position_pct": effective_max_position_pct,
            "target_ann_vol_pct": effective_target_ann_vol_pct,
            "drawdown_half_pct": effective_dd_half_pct,
            "drawdown_halt_pct": effective_dd_halt_pct,
            "hard_stop_pct": effective_hard_stop_pct,
            "trail_arm_pct": effective_trail_arm_pct,
            "trail_lock_pct": effective_trail_lock_pct,
            "max_vol_pct": effective_max_vol_pct,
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
            "rebalance_step_sessions": effective_rebalance_step,
            "max_positions_concurrent": effective_max_positions,
            "max_positions_per_tranche": effective_max_positions,
            "max_per_sector": effective_max_per_sector,
            "max_position_pct": effective_max_position_pct,
            "total_deployed_pct": float(total_allocation_pct),
            "hard_stop_pct": effective_hard_stop_pct,
            "trailing_arm_pct": effective_trail_arm_pct,
            "trailing_lock_pct": effective_trail_lock_pct,
            "entry_min_gap_pct": SWING_ENTRY_MIN_GAP_PCT,
            "entry_max_gap_pct": SWING_ENTRY_MAX_GAP_PCT,
            "execution_fill": "next_session_open_plus_5bps",
            "cost_model": "rupee_cnc_delivery_brokerage_dp_23_60_statutory_and_20pct_stcg",
            "delivery_round_trip_cost_pct": SWING_DELIVERY_RT_COST_PCT,
            "regime_throttling": regime_throttling,
            "inverse_volatility_sizing": inverse_volatility,
            "sizing_mode": effective_sizing_mode,
            "product": "D",
        },
        "run_id": uuid.uuid4().hex,
        "stress_inputs": {"full": period_returns, "holdout": holdout_returns},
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
            "cpcv_nonpositive_sharpe_fraction": cpcv_summary.get("nonpositive_sharpe_fraction"),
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

    if model_family in {"paper_regime_net", "paper_pooled_exit", "paper_exit_distribution", "paper_analog"}:
        report["expert_validation"] = final_regressor.audit
        report["model_configuration"]["reference_budget"] = reference_budget
    log_experiment_run("swing_alpha_eval", exp_cfg, report["summary"], tags={"holdout_policy": holdout_policy})

    if save_artifacts:
        SWING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_model = SWING_MODEL_PATH.with_suffix(".joblib.tmp")
        tmp_report = SWING_REPORT_PATH.with_suffix(".json.tmp")
        joblib.dump(
            {
                "model": final_model,
                "exit_adjustment": adjustment_cls(trend_filter=trend_filter, weak_stock_discount=weak_stock_discount).fit(full_train, horizon) if adjust_exits else None,
                "prediction_policy": "validated_base_only",
                "run_id": report["run_id"],
                "pit_filter": apply_pit,
                "schema_version": SWING_SCHEMA_VERSION,
                "feature_cols": feature_cols,
                "model_configuration": report["model_configuration"],
                "eligible_symbols": sorted(clean["symbol"].unique().tolist()),
                "generated_at": report["generated_at"],
                "data_through": report["data_through"],
            },
            tmp_model,
        )
        report["model_sha256"] = hashlib.sha256(tmp_model.read_bytes()).hexdigest()
        tmp_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp_model.replace(SWING_MODEL_PATH)
        tmp_report.replace(SWING_REPORT_PATH)

    return report


def swing_artifacts(paper_scan: bool = False) -> tuple[Path, Path]:
    """Resolve one immutable paper revision for both reads. Live never uses this pointer."""
    root = DATA_DIR / "paper_swing"
    if paper_scan and (root / "active").is_file():
        revision = (root / "active").read_text(encoding="ascii").strip()
        if len(revision) != 32 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Invalid paper model revision")
        return root / revision / "candidate.joblib", root / revision / "report.json"
    return SWING_MODEL_PATH, SWING_REPORT_PATH


def get_swing_status(*, paper_scan: bool = False) -> dict[str, Any]:
    """Return persisted 15-day swing model OOS readiness summary."""
    model_path, report_path = swing_artifacts(paper_scan)
    if not model_path.is_file() or not report_path.is_file():
        return {"state": "not_trained", "swing_oos_ready": False}
    try:
        from core.experiment_config import get_swing_experiment_config

        report = json.loads(report_path.read_text(encoding="utf-8"))
        model_cfg = report.get("model_configuration") or {}
        profile = str(model_cfg.get("config_profile") or "default")
        current_cfg = get_swing_experiment_config(profile)
        if paper_scan and model_path != SWING_MODEL_PATH:
            # The paper broker always closes at maturity, even for top-ranked names.
            from dataclasses import replace
            current_cfg = replace(current_cfg, turnover_hysteresis_pct=0.0)
        report_cfg = report.get("experiment_config") or {}
        execution_fields = (
            "horizon_sessions",
            "rebalance_step",
            "max_positions",
            "max_per_sector",
            "max_position_pct",
            "total_allocation_pct",
            "hard_stop_pct",
            "trail_arm_pct",
            "trail_lock_pct",
            "entry_min_gap_pct",
            "entry_max_gap_pct",
            "sizing_mode",
            "regime_throttling",
            "fallback_mode",
            "turnover_hysteresis_pct",
            "target_ann_vol_pct",
            "drawdown_half_pct",
            "drawdown_halt_pct",
            "holdout_start_date",
            "stcg_tax_rate_pct",
        )
        config_matches_runtime = all(
            report_cfg.get(field) == getattr(current_cfg, field)
            for field in execution_fields
        )
        schema_matches_runtime = (
            report.get("schema_version") == SWING_SCHEMA_VERSION
            and report_cfg.get("schema_version") == current_cfg.schema_version
        )
        linked_model = bool(report.get("run_id") and report.get("model_sha256")
                            and hashlib.sha256(model_path.read_bytes()).hexdigest() == report["model_sha256"])
        validation_current = schema_matches_runtime and config_matches_runtime and linked_model
        gates = report.get("gates") or {}
        required_gates = {
            "locked_holdout_available", "data_quality_passed", "point_in_time_membership",
            "combined_oos_net_profit_positive",
            "combined_oos_profit_factor_ge_1_25",
            "combined_excess_alpha_95pct_ci_positive",
            "combined_period_pnl_95pct_ci_positive",
            "blind_holdout_net_profit_positive",
            "blind_holdout_all_offsets_profitable",
            "blind_holdout_excess_alpha_ci_positive",
            "blind_holdout_max_dd_within_10pct",
            "beats_nifty50_after_tax",
            "beats_equal_weight_after_tax",
            "deflated_sharpe_positive",
        }
        validated_ready = (report.get("swing_oos_ready") is True and validation_current
                           and required_gates.issubset(gates)
                           and all(value is True for value in gates.values()))
        return {
            "state": (
                "validated_oos"
                if validated_ready
                else "research_only"
                if validation_current
                else "stale_validation"
            ),
            "swing_oos_ready": validated_ready,
            "validation_current": validation_current,
            "run_id": report.get("run_id"),
            "model_sha256": report.get("model_sha256"),
            "generated_at": report.get("generated_at"),
            "validation_stale_reason": None if validation_current else "schema_or_strategy_config_changed",
            "schema_version": report.get("schema_version"),
            "architecture": report.get("architecture"),
            "holdout_policy": report.get("holdout_policy"),
            "holdout_progress": report.get("holdout_progress"),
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


_LATEST_PANEL_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_LATEST_SWING_CACHE: dict[str, Any] = {}
_LATEST_SWING_LOCK = threading.Lock()


def score_latest_swing_universe(
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    capital: float = 50_000.0,
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    held_symbols: set[str] | None = None,
    paper_scan: bool = False,
) -> dict[str, Any]:
    """Score the NIFTY-50 universe for today's CNC swing rebalance tranche with rupee cost checks."""
    model_path, report_path = swing_artifacts(paper_scan)
    if not model_path.is_file() or not report_path.is_file():
        return {"status": "not_trained", "recommendations": [], "all_ranked": []}

    # Auxiliary models remain separate research outputs. They did not drive
    # the walk-forward portfolio, so they cannot change its forecast or size.
    use_cache = historical_data is None and "PYTEST_CURRENT_TEST" not in os.environ
    cache_key: tuple[Any, ...] | None = None
    base_key: tuple[Any, ...] | None = None
    if use_cache:
        if not DAILY_CACHE_PATH.is_file():
            return {"status": "no_daily_cache", "recommendations": [], "all_ranked": []}
        model_mtime_ns = model_path.stat().st_mtime_ns
        report_mtime_ns = report_path.stat().st_mtime_ns if report_path.is_file() else 0
        daily_mtime_ns = DAILY_CACHE_PATH.stat().st_mtime_ns
        base_key = (
            str(model_path),
            model_mtime_ns,
            report_mtime_ns,
            str(DAILY_CACHE_PATH),
            daily_mtime_ns,
            paper_scan,
        )
        cache_key = (
            *base_key,
            round(float(capital), 2),
            round(float(total_allocation_pct), 2),
            frozenset(str(s).upper() for s in (held_symbols or ())),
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

        base_hit = _LATEST_PANEL_CACHE.get(base_key) if (use_cache and base_key is not None) else None
        if base_hit is not None:
            data_source = str(base_hit["data_source"])
            run_id = base_hit["run_id"]
            model_cfg = dict(base_hit["model_cfg"])
            horizon_s = int(base_hit["horizon_s"])
            edge_buf = float(base_hit["edge_buf"])
            eligible_set = set(base_hit["eligible_set"])
            latest_rows = base_hit["latest_rows"].copy()
            latest_dt = base_hit["latest_dt"]
            spark_map = base_hit["spark_map"]
            strategy_sizing_mode = str(base_hit["strategy_sizing_mode"])
            med_vol = float(base_hit["med_vol"])
            mkt_up_live = bool(base_hit["mkt_up_live"])
            mkt_vol_live = float(base_hit["mkt_vol_live"])
            hrp_weights_map = dict(base_hit["hrp_weights_map"])
        else:
            data_source = "provided"
            if historical_data is None:
                from services.parquet_store import load_validated_daily_universe

                historical_data, load_meta = load_validated_daily_universe(
                    json_fallback_path=DAILY_CACHE_PATH,
                    interval="daily",
                )
                if not historical_data:
                    return {"status": "no_daily_cache", "recommendations": [], "all_ranked": []}
                data_source = str(load_meta.get("source") or "cached_upstox_daily")

            import io
            payload = model_path.read_bytes()
            manifest = json.loads(report_path.read_text(encoding="utf-8"))
            if (manifest.get("schema_version") != SWING_SCHEMA_VERSION
                    or hashlib.sha256(payload).hexdigest() != manifest.get("model_sha256")):
                return {"status": "stale_or_mismatched_artifact", "recommendations": [], "all_ranked": []}
            bundle = joblib.load(io.BytesIO(payload))
            # Only linked model/report runs can authorize new signals.
            if not bundle.get("run_id") or bundle["run_id"] != manifest.get("run_id"):
                return {"status": "run_mismatch", "recommendations": [], "all_ranked": []}
            run_id = bundle["run_id"]
            model = bundle["model"]
            feat_cols = bundle["feature_cols"]
            model_cfg = bundle.get("model_configuration") or {}
            eff_max_pos_for_hrp = int(model_cfg.get("max_positions") or SWING_MAX_POSITIONS)
            horizon_s = int(model_cfg.get("horizon_sessions") or SWING_HORIZON_SESSIONS)
            edge_buf = float(model_cfg.get("entry_edge_buffer_pct", SWING_MIN_EDGE_BUFFER_PCT))
            eligible_set = {str(s).upper() for s in (bundle.get("eligible_symbols") or [])}
            pit = bundle.get("pit_filter") is True
            if paper_scan and model_path != SWING_MODEL_PATH:
                if (run_id != model_path.parent.name or pit or not eligible_set
                        or manifest.get("training_symbols_count") != len(eligible_set)):
                    return {"status": "paper_model_mismatch", "recommendations": [], "all_ranked": []}
                # Use the same cross-section used in fitting, excluding unrelated feed listings.
                historical_data = {s: bars for s, bars in historical_data.items()
                                   if s.upper() in eligible_set or s.upper() == "NIFTY50"}
            panel = build_swing_panel(historical_data, include_targets=False, horizon_sessions=horizon_s, pit_filter=pit)
            if model_cfg.get("model_family") in {"paper_exit_rank", "paper_stock_exits", "paper_trend_exits", "paper_soft_entry", "paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}:
                _add_paper_features(panel)
            if model_cfg.get("model_family") in {"paper_regime_net", "paper_pooled_exit", "paper_exit_distribution", "paper_analog"}:
                from intelligence.swing.regime_experts import prepare
                _add_paper_features(panel)
                prepare(panel, model_cfg["reference_budget"], compute_swing_trade_cost_inr, SWING_SLIPPAGE_BPS)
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
                return {"status": "universe_mismatch", "recommendations": [], "all_ranked": []}

            latest_rows["pred_15d"] = model.predict(latest_rows[feat_cols])
            if model_cfg.get("model_family") == "paper_analog":
                scores, _ = model.named_steps["regressor"].estimate(latest_rows)
                latest_rows["positive_exit_probability"] = scores[:, 1].clip(0, 1)
            if model_cfg.get("model_family") == "paper_exit_distribution":
                latest_rows["positive_exit_probability"] = model.named_steps["regressor"].probability(latest_rows)
            if model_cfg.get("model_family") in {"paper_stock_exits", "paper_trend_exits", "paper_soft_entry", "paper_shrunk_exits", "paper_shrunk_trend", "paper_breadth"}:
                bundle["exit_adjustment"].apply(latest_rows)
            if not np.isfinite(latest_rows["pred_15d"]).all():
                return {"status": "invalid_predictions", "recommendations": [], "all_ranked": []}
            latest_rows = latest_rows.sort_values("pred_15d", ascending=False).reset_index(drop=True)

            spark_map: dict[str, list[float]] = {}
            for sym, candles in historical_data.items():
                s_up = str(sym).upper()
                if s_up == "NIFTY50" or not candles:
                    continue
                spark_map[s_up] = [round(float(c["close"]), 2) for c in candles[-15:]]

            # Use the allocation and sizing policy named by the validated model bundle.
            strategy_sizing_mode = str(model_cfg.get("sizing_mode") or "equal").lower()
            if strategy_sizing_mode not in {"hrp", "inverse_vol", "equal"}:
                strategy_sizing_mode = "equal"

            # Inverse-volatility median anchor for live relative weighting
            med_vol = float(latest_rows["vol_20"].median()) if len(latest_rows) else 1.5
            med_vol = max(med_vol, 0.5)

            # Live HRP correlation-aware weights across eligible top-ranked names (matches backtest)
            from intelligence.swing.simulator import compute_hrp_weights

            mkt_up_live = float(latest_rows["mkt_above_sma200"].iloc[0]) >= 0.5
            mkt_vol_live = float(latest_rows["mkt_vol_20"].iloc[0])
            hrp_weights_map: dict[str, float] = {}
            try:
                eff_max_pos_for_hrp = int(model_cfg.get("max_positions") or SWING_MAX_POSITIONS)
                cand_syms = [str(s).upper() for s in latest_rows["symbol"].head(eff_max_pos_for_hrp * 2)]
                cand_vols = [max(float(v), 0.5) for v in latest_rows["vol_20"].head(eff_max_pos_for_hrp * 2)]
                if len(cand_syms) >= 3 and "ret_1" in panel.columns:
                    ret_piv = panel[panel["symbol"].str.upper().isin(cand_syms)].pivot_table(
                        index="dt", columns="symbol", values="ret_1", aggfunc="last"
                    ).tail(60)
                    ret_piv.columns = [str(c).upper() for c in ret_piv.columns]
                    w_arr = compute_hrp_weights(ret_piv, cand_syms, cand_vols)
                    hrp_weights_map = {s: float(w) * len(cand_syms) for s, w in zip(cand_syms, w_arr)}
            except Exception:
                hrp_weights_map = {}

            # Keep the trained universe, cross-sectional ranks and sizing unchanged.
            # Score other current equities separately for paper observation only.
            latest_rows["observation_only"] = False
            if paper_scan and pit:
                from core.universe import drop_superseded_aliases
                broad = build_swing_panel(drop_superseded_aliases(historical_data),
                                          include_targets=False, horizon_sessions=horizon_s, pit_filter=False)
                extra = broad.loc[(broad["dt"] == latest_dt) &
                                  ~broad["symbol"].str.upper().isin(present_syms | {"NIFTY50"})].dropna(subset=feat_cols).copy()
                if not extra.empty:
                    extra["pred_15d"] = model.predict(extra[feat_cols])
                    extra = extra.loc[np.isfinite(extra["pred_15d"])].sort_values("pred_15d", ascending=False)
                    extra["observation_only"] = True
                    latest_rows = pd.concat([latest_rows, extra], ignore_index=True)

            if use_cache and base_key is not None:
                if len(_LATEST_PANEL_CACHE) > 4:
                    _LATEST_PANEL_CACHE.clear()
                _LATEST_PANEL_CACHE[base_key] = {
                    "data_source": data_source,
                    "run_id": run_id,
                    "model_cfg": dict(model_cfg),
                    "horizon_s": horizon_s,
                    "edge_buf": edge_buf,
                    "eligible_set": set(eligible_set),
                    "latest_rows": latest_rows.copy(),
                    "latest_dt": latest_dt,
                    "spark_map": spark_map,
                    "strategy_sizing_mode": strategy_sizing_mode,
                    "med_vol": med_vol,
                    "mkt_up_live": mkt_up_live,
                    "mkt_vol_live": mkt_vol_live,
                    "hrp_weights_map": dict(hrp_weights_map),
                }

        min_addv_req = SWING_MIN_ADDV_INR
        eff_max_positions = int(model_cfg.get("max_positions") or SWING_MAX_POSITIONS)
        eff_max_per_sector = int(model_cfg.get("max_per_sector") or SWING_MAX_PER_SECTOR)
        eff_rebalance_step = int(model_cfg.get("rebalance_step") or SWING_REBALANCE_STEP)
        eff_max_pos_pct = float(model_cfg.get("max_position_pct") or SWING_MAX_POSITION_PCT)
        eff_hyst_pct = float(model_cfg.get("turnover_hysteresis_pct", SWING_TURNOVER_HYSTERESIS_PCT))
        eff_vol_gate = float(model_cfg.get("max_vol_pct") or SWING_EXTREME_VOL_THRESHOLD_PCT)
        eff_profile = str(model_cfg.get("config_profile") or "default")
        from core.experiment_config import get_swing_experiment_config
        live_profile_cfg = get_swing_experiment_config(eff_profile)
        eff_target_vol = float(model_cfg.get("target_ann_vol_pct") or live_profile_cfg.target_ann_vol_pct)
        eff_hard_stop_pct = abs(float(model_cfg.get("hard_stop_pct") or live_profile_cfg.hard_stop_pct))
        eff_trail_arm_pct = float(model_cfg.get("trail_arm_pct") or live_profile_cfg.trail_arm_pct)
        eff_trail_lock_pct = float(model_cfg.get("trail_lock_pct") or live_profile_cfg.trail_lock_pct)
        if eff_profile == "production" and abs(float(total_allocation_pct) - SWING_TOTAL_ALLOCATION_PCT) < 1e-6:
            total_allocation_pct = float(model_cfg.get("total_allocation_pct") or total_allocation_pct)

        # Target per-position rupee allocation across diversified concurrent slots
        tranches, batch_slots = swing_batch_limits(eff_max_positions, horizon_s, eff_rebalance_step)
        nominal_slot_pct = float(total_allocation_pct) / (tranches * batch_slots)
        nominal_slot_pct = min(nominal_slot_pct, eff_max_pos_pct)
        base_budget = float(capital) * (nominal_slot_pct / 100.0)

        from intelligence.indian_factors import get_symbol_factor_profile

        recommendations: list[dict[str, Any]] = []
        skipped_unaffordable: list[dict[str, Any]] = []
        skipped_cost_hurdle: list[dict[str, Any]] = []
        skipped_liquidity: list[dict[str, Any]] = []
        skipped_risk_veto: list[dict[str, Any]] = []
        all_ranked: list[dict[str, Any]] = []
        sec_counts: dict[str, int] = {}

        vol_targeted_alloc_pct = _regime_allocation_pct(
            1.0 if mkt_up_live else 0.0,
            mkt_vol_live,
            max_allocation_pct=float(total_allocation_pct),
            target_ann_vol_pct=eff_target_vol,
            max_vol_pct=eff_vol_gate,
        )
        if bool(model_cfg.get("regime_throttling", False)):
            effective_total_allocation_pct = float(vol_targeted_alloc_pct)
        elif strategy_sizing_mode in {"hrp", "inverse_vol"} and mkt_vol_live > 0:
            vol_scale = max(0.5, min(1.0, float(eff_target_vol) / max(float(mkt_vol_live), 1.0)))
            effective_total_allocation_pct = round(float(total_allocation_pct) * vol_scale, 2)
        else:
            effective_total_allocation_pct = float(total_allocation_pct)

        if bool(model_cfg.get("regime_throttling", False)) or (strategy_sizing_mode in {"hrp", "inverse_vol"} and mkt_vol_live > 0):
            nominal_slot_pct = min(
                float(effective_total_allocation_pct) / (tranches * batch_slots),
                eff_max_pos_pct,
            )
            base_budget = float(capital) * (nominal_slot_pct / 100.0)

        held_upper = {str(s).upper() for s in (held_symbols or set())}
        top_score_live = float(latest_rows["pred_15d"].iloc[0]) if len(latest_rows) else 0.0

        for rank_idx, row in latest_rows.iterrows():
            sym = str(row["symbol"])
            sym_u = sym.upper()
            pred_pct = round(float(row["pred_15d"]), 3)
            close_px = round(float(row["close"]), 2)
            sector = str(row["sector"])
            vol_20 = max(float(row["vol_20"]), 0.5)
            addv_inr = float(row.get("addv_20_inr", 0.0) or 0.0)
            if strategy_sizing_mode == "hrp":
                vol_mult = hrp_weights_map.get(sym_u, 1.0)
            elif strategy_sizing_mode == "inverse_vol":
                vol_mult = float(np.clip(med_vol / vol_20, 0.5, 1.5))
            else:
                vol_mult = 1.0
            vol_mult = float(np.clip(vol_mult, 0.5, 1.5))
            eff_budget = min(
                base_budget * vol_mult,
                float(capital) * (eff_max_pos_pct / 100.0),
            )
            if min_addv_req > 0 and addv_inr > 0:
                eff_budget = min(eff_budget, addv_inr * SWING_MAX_ADDV_PARTICIPATION)
            is_incumbent_hold = bool(
                sym_u in held_upper and pred_pct >= (top_score_live - eff_hyst_pct)
            )

            qty = int(eff_budget // (close_px * (1 + SWING_SLIPPAGE_BPS / 10000))) if close_px > 0 else 0
            actual_notional = qty * close_px if qty > 0 else eff_budget
            rt_cost = compute_swing_trade_cost_inr(actual_notional)
            cost_pct = float(rt_cost["total_cost_pct"]) if actual_notional > 0 else 100.0
            net_after_cost = round(pred_pct - cost_pct, 3)
            clears_rupee_cost = bool(pred_pct > (cost_pct + edge_buf))
            is_liquid = bool(min_addv_req <= 0 or addv_inr >= min_addv_req)
            is_core = sym_u in eligible_set and not row["observation_only"]
            factor_prof = get_symbol_factor_profile(sym_u, as_of_date=latest_dt.date(), allow_network=False)
            fund_info = factor_prof.get("fundamentals") or {}
            cal_info = factor_prof.get("calendar") or {}
            nse_info = factor_prof.get("nse_microstructure") or {}
            risk_veto = bool(factor_prof.get("entry_risk_veto", False))
            risk_reasons = list(factor_prof.get("entry_risk_reasons") or [])

            if not row.get("trend_entry_allowed", True):
                risk_veto = True
                risk_reasons.append("Entry requires a positive 20-session Nifty return and valid stock history"
                                    if "weak_stock_discount_pct" in row else
                                    "Entry requires positive 20-session Nifty and 60-session stock returns")
            actionable = is_core and qty > 0 and clears_rupee_cost and is_liquid and not risk_veto and sym_u not in held_upper
            entry = {
                "rank": rank_idx + 1,
                "entry_buffer_pct": edge_buf,
                "suggested_budget_inr": round(eff_budget, 2),
                "suggested_qty": qty if actionable else 0,
                "symbol": sym,
                "sector": sector,
                "core_eligible": is_core,
                "observation_only": bool(row["observation_only"]),
                "direction": "LONG" if actionable else "NO_TRADE",
                "entry_blocks": [reason for blocked, reason in (
                    (not is_core, "Outside eligible universe"),
                    (qty <= 0, "Budget below one share"),
                    (not clears_rupee_cost, "Forecast below cost plus entry buffer"),
                    (not is_liquid, "Liquidity below minimum"),
                    (risk_veto, "; ".join(risk_reasons) or "Entry risk veto"),
                    (sym_u in held_upper, "Already held"),
                ) if blocked],
                "product": "D",
                "horizon_sessions": horizon_s,
                "last_close": close_px,
                "stop_loss_inr": round(close_px * (1.0 - eff_hard_stop_pct / 100.0), 2) if close_px > 0 else 0.0,
                "target_price_inr": round(close_px * (1.0 + max(0.0, pred_pct) / 100.0), 2) if close_px > 0 else 0.0,
                "hard_stop_pct": eff_hard_stop_pct,
                "trail_arm_pct": eff_trail_arm_pct,
                "trail_lock_pct": eff_trail_lock_pct,
                "predicted_15d_gross_pct": pred_pct,
                "trend_entry_allowed": bool(row.get("trend_entry_allowed", True)),
                "weak_stock_discount_pct": row.get("weak_stock_discount_pct"),
                "exit_effect_pct": row.get("exit_effect_pct"),
                "positive_exit_probability": row.get("positive_exit_probability"),
                "predicted_15d_net_pct": net_after_cost,
                "meta_win_probability": None,
                "estimated_rt_cost_inr": rt_cost["total_cost_inr"],
                "estimated_rt_cost_pct": round(cost_pct, 3),
                "addv_20_cr": round(addv_inr / 1e7, 2),
                "base_ensemble_gross_pct": pred_pct,
                "deep_pred_15d_pct": None,
                "online_adjustment_pct": 0.0,
                "conformal_low_90_pct": None,
                "conformal_high_90_pct": None,
                "conformal_width_90_pct": None,
                "uncertainty_abstain": False,
                "cooldown_veto": False,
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
                "india_vix": factor_prof.get("india_vix"),
                "india_vix_regime": factor_prof.get("india_vix_regime", "UNKNOWN"),
                "turnover_action": "HOLD" if is_incumbent_hold else ("BUY" if actionable else "NO_TRADE"),
                "sizing_method": strategy_sizing_mode,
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

            if not is_core or sym_u in held_upper:
                continue
            if risk_veto:
                skipped_risk_veto.append({**entry, "reason": "; ".join(risk_reasons) or "Governance/Earnings risk veto"})
                continue
            if not is_liquid:
                skipped_liquidity.append({**entry, "reason": f"ADDV Rs.{addv_inr/1e7:.2f}Cr below Rs.{min_addv_req/1e7:.1f}Cr floor"})
                continue
            if qty <= 0:
                skipped_unaffordable.append({
                    **entry,
                    "reason": f"1 share Rs.{close_px:.2f} exceeds {eff_max_pos_pct:.0f}% position cap / slot budget Rs.{eff_budget:.0f}",
                })
                continue
            if not clears_rupee_cost:
                skipped_cost_hurdle.append({
                    **entry,
                    "reason": f"Predicted +{pred_pct:.2f}% < rupee cost {cost_pct:.2f}% (Rs.{rt_cost['total_cost_inr']:.1f}) + buffer {edge_buf:.2f}%",
                })
                continue
            if sec_counts.get(sector, 0) < eff_max_per_sector and len(recommendations) < batch_slots:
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
            "run_id": run_id,
            "paper_research_only": True,
            "paper_model": paper_scan and model_path != SWING_MODEL_PATH,
            "config_profile": eff_profile,
            "strategy_rules": {
                "hard_stop_pct": eff_hard_stop_pct,
                "trailing_arm_pct": eff_trail_arm_pct,
                "trailing_lock_pct": eff_trail_lock_pct,
            },
            "entry_buffer_pct": edge_buf,
            "nifty_above_sma200": bool(float(latest_rows["mkt_above_sma200"].iloc[0]) >= 0.5),
            "nifty_above_sma50": bool(float(latest_rows["mkt_above_sma50"].iloc[0]) >= 0.5),
            "capital": float(capital),
            "tranche_slot_pct": round(nominal_slot_pct, 2),
            "effective_total_allocation_pct": round(effective_total_allocation_pct, 2),
            "effective_max_positions": eff_max_positions,
            "effective_max_per_sector": eff_max_per_sector,
            "effective_rebalance_step": eff_rebalance_step,
            "effective_max_position_pct": eff_max_pos_pct,
            "turnover_hysteresis_pct": eff_hyst_pct,
            "vol_targeted_allocation_pct": vol_targeted_alloc_pct,
            "sizing_mode": strategy_sizing_mode,
            "fallback_instrument": "CASH",
            "ensemble_weights": {"swing_ensemble": 1.0, "deep_pytorch": 0.0},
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
    from intelligence.swing.ledger import load_ledger
    return load_ledger(SWING_PAPER_LEDGER_PATH)


def _save_ledger(ledger: dict) -> None:
    from intelligence.swing.ledger import save_ledger
    save_ledger(SWING_PAPER_LEDGER_PATH, ledger)


def record_swing_paper_tranche(
    recommendations: list[dict],
    as_of: str,
    capital: float,
) -> dict:
    from intelligence.swing.ledger import record_swing_paper_tranche_to
    return record_swing_paper_tranche_to(
        SWING_PAPER_LEDGER_PATH,
        recommendations,
        as_of,
        capital,
        max_positions=SWING_MAX_POSITIONS,
    )


def resolve_swing_paper_tranche(
    tranche_id: str,
    exit_prices: dict[str, float],
    realized_pnls: dict[str, float] | None = None,
    exit_quantities: dict[str, int] | None = None,
) -> dict:
    from intelligence.swing.ledger import resolve_swing_paper_tranche_in
    return resolve_swing_paper_tranche_in(
        SWING_PAPER_LEDGER_PATH,
        tranche_id,
        exit_prices,
        cost_fn=compute_swing_trade_cost_inr,
        realized_pnls=realized_pnls,
        exit_quantities=exit_quantities,
    )


def get_swing_paper_ledger_stats() -> dict:
    from intelligence.swing.ledger import get_swing_paper_ledger_stats_from
    return get_swing_paper_ledger_stats_from(SWING_PAPER_LEDGER_PATH)


def _has_corporate_action_seam(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    threshold_ratio: float = 0.15,
) -> bool:
    from intelligence.swing.data_cache import has_corporate_action_seam
    return has_corporate_action_seam(existing, incoming, threshold_ratio=threshold_ratio)


def _has_recent_split_jump(candles: list[dict[str, Any]], lookback: int = 90) -> bool:
    from intelligence.swing.data_cache import has_recent_split_jump
    return has_recent_split_jump(candles, lookback=lookback)


def _merge_candle_series(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from intelligence.swing.data_cache import merge_candle_series
    return merge_candle_series(existing, incoming)


async def refresh_daily_cache_from_upstox(days_back: int = 60, full_refresh: bool = False) -> dict[str, Any]:
    from intelligence.swing.data_cache import refresh_daily_cache_from_upstox_to
    return await refresh_daily_cache_from_upstox_to(
        DAILY_CACHE_PATH,
        days_back=days_back,
        full_refresh=full_refresh,
    )
