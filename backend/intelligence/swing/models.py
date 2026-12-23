"""Swing Models: Simple Momentum+Quality Baseline, LightGBM LambdaRank, Monotonic GBDT & Meta-Labeler."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

from intelligence.swing.features import SWING_FEATURE_COLUMNS


class SimpleMomentumQualityBaseline:
    """Zero-ML transparent baseline: 12-1m cross-sectional momentum + low-vol quality."""

    def __init__(self, expected_scale_pct: float = 2.0) -> None:
        self.expected_scale_pct = float(expected_scale_pct)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SimpleMomentumQualityBaseline":
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if "mom_12_1" in df.columns and "vol_60" in df.columns:
            mom = df["mom_12_1_cs_z"].to_numpy(float) if "mom_12_1_cs_z" in df.columns else (
                df.groupby("dt")["mom_12_1"].rank(pct=True).fillna(0.5).to_numpy(float) * 2.0 - 1.0
            )
            qual = df["low_vol_quality_cs_z"].to_numpy(float) if "low_vol_quality_cs_z" in df.columns else (
                df.groupby("dt")["vol_60"].rank(pct=True, ascending=False).fillna(0.5).to_numpy(float) * 2.0 - 1.0
            )
            raw = 0.60 * mom + 0.40 * qual
        else:
            raw = df["ret_60"].to_numpy(float) / np.maximum(df["vol_60"].to_numpy(float), 0.5)
            raw = np.clip(raw, -3.0, 3.0)
        return np.clip(raw * self.expected_scale_pct + 0.5, -15.0, 15.0)


class LambdaRankCrossSectionalModel:
    """LightGBM LambdaRank directly optimizing daily cross-sectional stock ordering."""

    def __init__(
        self,
        *,
        feature_cols: list[str] | None = None,
        n_estimators: int = 140,
        max_depth: int = 3,
        num_leaves: int = 7,
        learning_rate: float = 0.04,
        min_child_samples: int = 40,
        reg_lambda: float = 8.0,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols or SWING_FEATURE_COLUMNS)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.ranker_: Any = None
        self.score_scale_: float = 1.5
        self.score_offset_: float = 0.75

    def fit(self, df: pd.DataFrame, target_ret_col: str = "fwd_15d") -> "LambdaRankCrossSectionalModel":
        ordered = df.sort_values(["dt", "symbol"]).reset_index(drop=True)
        X = ordered[self.feature_cols].to_numpy(dtype=np.float32)
        y_ret = ordered[target_ret_col].to_numpy(dtype=float)

        # Quintile relevance 0..4 within each trading session for listwise LambdaRank
        rel = ordered.groupby("dt")[target_ret_col].rank(pct=True).fillna(0.5)
        y_rel = np.clip(np.floor(rel.to_numpy(dtype=float) * 5.0).astype(int), 0, 4)
        groups = ordered.groupby("dt", sort=True).size().to_numpy(dtype=int)

        if lgb is not None and len(groups) >= 3 and len(ordered) >= 60:
            self.ranker_ = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                num_leaves=self.num_leaves,
                learning_rate=self.learning_rate,
                min_child_samples=min(self.min_child_samples, max(5, len(ordered) // 20)),
                reg_lambda=self.reg_lambda,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                random_state=self.random_state,
                n_jobs=1,
                verbose=-1,
            )
            self.ranker_.fit(X, y_rel, group=groups)
            raw_tr = self.ranker_.predict(X)
        else:
            ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=500.0))])
            ridge.fit(X, np.clip(y_ret, -25.0, 25.0))
            self.ranker_ = ridge
            raw_tr = ridge.predict(X)

        # Linearly map dimensionless ranking scores onto expected forward return scale cleanly
        std_r = float(np.std(raw_tr))
        std_y = float(np.std(np.clip(y_ret, -25.0, 25.0)))
        self.score_scale_ = max(0.25, min(5.0, (std_y * 0.25) / max(std_r, 1e-4))) if std_r > 1e-6 else 1.0
        self.score_offset_ = float(np.clip(np.mean(y_ret), -2.0, 3.0)) - float(np.mean(raw_tr)) * self.score_scale_
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=np.float32)
        raw = self.ranker_.predict(X)
        # Re-center daily scores + map cleanly onto forward return scale
        s = pd.Series(raw, index=df.index)
        centered = (s - s.groupby(df["dt"]).transform("mean")).to_numpy()
        return np.clip(centered * self.score_scale_ + self.score_offset_, -20.0, 20.0)


class MonotonicSimpleGBDT:
    """Simple regularized GBDT + Ridge hybrid with monotonic structural domain priors."""

    def __init__(self, feature_cols: list[str] | None = None, ridge_alpha: float = 500.0) -> None:
        self.feature_cols = list(feature_cols or SWING_FEATURE_COLUMNS)
        self.ridge_alpha = ridge_alpha
        self.ridge_: Pipeline | None = None
        self.gbdt_: Any = None

    def fit(self, df: pd.DataFrame, target_col: str = "fwd_15d") -> "MonotonicSimpleGBDT":
        X = df[self.feature_cols].to_numpy(dtype=np.float32)
        y = np.clip(df[target_col].to_numpy(dtype=float), -25.0, 25.0)
        self.ridge_ = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=self.ridge_alpha))])
        self.ridge_.fit(X, y)

        if lgb is not None and len(df) >= 80:
            # Constrain prior directions: volatility negative (-1), sector relative momentum positive (+1)
            mono = []
            for c in self.feature_cols:
                if c in {"vol_20", "vol_60"}:
                    mono.append(-1)
                elif c in {"sector_rel_mom_20", "sector_rel_mom_60"}:
                    mono.append(1)
                else:
                    mono.append(0)
            self.gbdt_ = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.04,
                min_child_samples=min(40, max(5, len(df) // 25)),
                reg_lambda=8.0,
                monotone_constraints=mono,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            )
            self.gbdt_.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=np.float32)
        r_pred = self.ridge_.predict(X)
        if self.gbdt_ is None:
            return r_pred
        g_pred = self.gbdt_.predict(X)
        return 0.6 * r_pred + 0.4 * g_pred


class MetaLabelGateModel:
    """Secondary calibrated meta-classifier deciding whether to TAKE (size) or SKIP primary signals."""

    META_COLS = [
        "primary_pred",
        "pred_rank_pct",
        "vol_20",
        "rsi14",
        "mkt_vol_20",
        "mkt_above_sma200",
        "turnover_rank",
        "conformal_width",
    ]

    def __init__(self, threshold: float = 0.50) -> None:
        self.threshold = float(threshold)
        self.clf_: Any = None
        self.baseline_win_rate_: float = 0.50

    def _build_X(self, df: pd.DataFrame, primary_pred: np.ndarray, conformal_width: np.ndarray | None = None) -> np.ndarray:
        rank_pct = pd.Series(primary_pred, index=df.index).groupby(df["dt"]).rank(pct=True).fillna(0.5).to_numpy(float)
        cw = np.asarray(conformal_width, dtype=float) if conformal_width is not None else (
            df["conf_width_90"].fillna(14.0).to_numpy(float) if "conf_width_90" in df.columns else np.full(len(df), 14.0)
        )
        mat = np.column_stack([
            np.asarray(primary_pred, dtype=float),
            rank_pct,
            df["vol_20"].fillna(1.5).to_numpy(float),
            df["rsi14"].fillna(50.0).to_numpy(float),
            df["mkt_vol_20"].fillna(15.0).to_numpy(float),
            df["mkt_above_sma200"].fillna(1.0).to_numpy(float),
            df["turnover_rank"].fillna(0.5).to_numpy(float) if "turnover_rank" in df.columns else np.full(len(df), 0.5),
            cw,
        ])
        return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(
        self,
        df_oof: pd.DataFrame,
        primary_pred_oof: np.ndarray,
        y_binary_profitable: np.ndarray,
        conformal_width: np.ndarray | None = None,
    ) -> "MetaLabelGateModel":
        X = self._build_X(df_oof, primary_pred_oof, conformal_width)
        y = np.asarray(y_binary_profitable, dtype=int)
        self.baseline_win_rate_ = float(np.mean(y)) if len(y) else 0.5
        if len(np.unique(y)) < 2 or len(y) < 30:
            self.clf_ = None
            return self

        base_lr = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=300, random_state=42))])
        # Calibration must hold out entire dates and exclude overlapping labels.
        folds = []
        dates = np.sort(df_oof["dt"].unique())
        if len(y) >= 180 and len(dates) >= 80 and "label_end" in df_oof:
            for test_dates in np.array_split(dates[len(dates) // 2:], 3):
                train = np.flatnonzero((df_oof["dt"] < test_dates[0]) & (df_oof["label_end"] < test_dates[0]))
                test = np.flatnonzero(df_oof["dt"].isin(test_dates))
                if len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2:
                    folds.append((train, test))
        if folds:
            cal = CalibratedClassifierCV(base_lr, cv=folds, method="sigmoid", ensemble=True)
            cal.fit(X, y)
            self.clf_ = cal
        else:
            base_lr.fit(X, y)
            self.clf_ = base_lr
        return self

    def predict_proba(
        self,
        df: pd.DataFrame,
        primary_pred: np.ndarray,
        conformal_width: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.clf_ is None or df.empty:
            return np.full(len(df), self.baseline_win_rate_, dtype=float)
        X = self._build_X(df, primary_pred, conformal_width)
        return np.clip(self.clf_.predict_proba(X)[:, 1], 0.01, 0.99)
