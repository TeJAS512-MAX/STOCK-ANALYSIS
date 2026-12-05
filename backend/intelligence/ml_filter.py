import json
import os
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover - optional fallback when xgboost is absent
    xgb = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - optional fallback when lightgbm is absent
    lgb = None

SCALE_INVARIANT_FEATURE_COLS = [
    'rsi', 'rsi_delta', 'ema9_dist_pct', 'ema21_dist_pct', 'vwap_dist_pct',
    'vol_ratio', 'momentum', 'volatility', 'trend_strength',
    'range_pct', 'return_5', 'return_20', 'frac_diff_pct',
    'cusum_event', 'body_pct', 'return_1', 'hour_ist', 'direction',
    'macd', 'macd_signal', 'macd_hist', 'bb_pct_b', 'bb_width',
]


def force_xgb_cpu_inference(estimator: Any) -> Any:
    """Rebind a GPU-trained XGBoost estimator to a pure CPU Booster so async/thread inference never touches CUDA."""
    import tempfile

    inner = getattr(estimator, "model_", estimator)
    if xgb is None or not isinstance(inner, xgb.XGBModel):
        return estimator
    try:
        booster = inner.get_booster()
        cfg = json.loads(booster.save_config())
        generic = cfg.setdefault("learner", {}).setdefault("generic_param", {})
        if (
            generic.get("gpu_id") == "-1"
            and generic.get("nthread") == "1"
            and cfg.get("learner", {}).get("gradient_booster", {}).get("gbtree_train_param", {}).get("predictor") == "cpu_predictor"
        ):
            return estimator
        generic.update({"gpu_id": "-1", "n_jobs": "1", "nthread": "1"})
        gb = cfg.get("learner", {}).get("gradient_booster", {})
        if "gbtree_train_param" in gb:
            gb["gbtree_train_param"].update({"predictor": "cpu_predictor", "tree_method": "hist"})
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
                tmp = fh.name
            booster.save_model(tmp)
            clean_booster = xgb.Booster({"nthread": 1, "predictor": "cpu_predictor", "tree_method": "hist"})
            clean_booster.load_model(tmp)
            clean_booster.load_config(json.dumps(cfg))
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)
        inner._Booster = clean_booster
        inner.n_jobs = 1
        inner.predictor = "cpu_predictor"
        inner.tree_method = "hist"
        inner.gpu_id = -1
    except Exception:
        pass
    return estimator


def _derive_feature_value(col: str, features: dict) -> float:
    """Resolve a numeric feature value, deriving scale-invariant ratios if raw keys are supplied."""
    if col == "direction":
        value = features.get("direction", features.get("candidate_direction", 0.0))
        if isinstance(value, str):
            value = {"LONG": 1.0, "SHORT": -1.0}.get(value.upper(), 0.0)
        return float(value) if value is not None else 0.0

    if col in ("macd", "macd_signal", "macd_hist"):
        raw_val = features.get(col)
        if col == "macd_hist" and raw_val is None and "macd" in features and "macd_signal" in features:
            raw_val = float(features["macd"]) - float(features["macd_signal"])
        if raw_val is not None:
            close_p = float(features.get("close", features.get("ltp", features.get("ema9", 0.0))) or 0.0)
            # Express MACD in % of price when price context is provided so signals are scale-invariant across stocks.
            return (float(raw_val) / close_p * 100.0) if close_p > 0 else float(raw_val)
        return 0.0

    if col in features and features[col] is not None:
        return float(features[col])

    if col == "bb_pct_b":
        close = float(features.get("close", features.get("ltp", 0.0)) or 0.0)
        bb_up = features.get("bb_upper")
        bb_lo = features.get("bb_lower")
        if bb_up is not None and bb_lo is not None and float(bb_up) > float(bb_lo) and close > 0:
            return (close - float(bb_lo)) / (float(bb_up) - float(bb_lo))
        return 0.5
    if col == "bb_width":
        bb_up = features.get("bb_upper")
        bb_lo = features.get("bb_lower")
        sma20 = features.get("sma20")
        if bb_up is not None and bb_lo is not None and sma20 is not None and float(sma20) > 0:
            return (float(bb_up) - float(bb_lo)) / float(sma20) * 100.0
        return 0.0

    close = float(features.get("close", features.get("ltp", 0.0)) or 0.0)
    if col == "rsi_delta":
        rsi = float(features.get("rsi", 50.0) or 50.0)
        prev_rsi = float(features.get("prev_rsi", rsi) or rsi)
        return rsi - prev_rsi
    if col == "ema9_dist_pct" and close > 0 and "ema9" in features:
        return (close - float(features["ema9"])) / close * 100.0
    if col == "ema21_dist_pct" and close > 0 and "ema21" in features:
        return (close - float(features["ema21"])) / close * 100.0
    if col == "vwap_dist_pct":
        vwap = float(features.get("vwap", 0.0) or 0.0)
        return ((close - vwap) / vwap * 100.0) if vwap > 0 and close > 0 else 0.0
    if col == "frac_diff_pct" and close > 0 and "frac_diff" in features:
        return float(features["frac_diff"]) / close * 100.0
    if col == "body_pct":
        high = float(features.get("high", close) or close)
        low = float(features.get("low", close) or close)
        open_p = float(features.get("open", features.get("candle_open", close)) or close)
        span = high - low
        return (close - open_p) / span if span > 0 else 0.0
    if col == "hour_ist" and "timestamp" in features:
        dt = pd.to_datetime(features["timestamp"], utc=True, errors="coerce")
        if pd.notna(dt):
            dt_ist = dt.tz_convert("Asia/Kolkata")
            return float(dt_ist.hour + dt_ist.minute / 60.0)
        return 12.0
    return 0.0


class MLQualityFilter:
    """
    Phase 2A: Machine Learning Quality Filter with Ensemble Modeling (The Tribunal).
    """
    def __init__(self, model_prefix="ml_model_ensemble_upstox"):
        self.model_dir = Path(__file__).parent.parent / "data"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = model_prefix
        
        self.models = {}
        self.model_weights: dict[str, float] = {}
        self.scaler = StandardScaler()
        self.approval_threshold = 0.56
        self.training_mode = "standard"
        
        self.feature_cols = list(SCALE_INVARIANT_FEATURE_COLS)
        
        self.is_loaded = False
        self._load_if_exists()
        
    def _load_if_exists(self):
        try:
            scaler_path = self.model_dir / f"{self.prefix}_scaler.joblib"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
                
                for name in ["hgb", "rf", "et", "dnn", "xgb", "lgbm", "pytorch_resnet"]:
                    mp = self.model_dir / f"{self.prefix}_{name}.joblib"
                    if mp.exists():
                        loaded = joblib.load(mp)
                        if hasattr(loaded, "n_jobs"):
                            loaded.n_jobs = 1
                        if name == "xgb":
                            force_xgb_cpu_inference(loaded)
                        self.models[name] = loaded
                
                meta_path = self.model_dir / f"{self.prefix}_meta.json"
                if meta_path.exists():
                    metadata = json.loads(meta_path.read_text())
                    self.approval_threshold = float(metadata.get("approval_threshold", 0.56))
                    self.training_mode = str(metadata.get("training_mode", "standard")).lower()
                    raw_weights = metadata.get("model_weights")
                    if isinstance(raw_weights, dict):
                        self.model_weights = {
                            str(k): float(v) for k, v in raw_weights.items() if k in self.models and float(v) > 0
                        }
                    if isinstance(metadata.get("feature_cols"), list) and metadata["feature_cols"]:
                        self.feature_cols = list(metadata["feature_cols"])
                    
                if len(self.models) >= 4:
                    self.is_loaded = True
                    print(f"[ML] ML Ensemble Tribunal ({len(self.models)} models) loaded successfully.")
        except Exception as e:
            print(f"[WARN] Failed to load ML models: {e}")
            self.is_loaded = False

    def predict(self, features: dict) -> float:
        """
        Return ensemble probability if it meets self.approval_threshold, else 0.0 (veto).
        """
        if not self.is_loaded or len(self.models) < 4:
            return 0.0
            
        try:
            values = []
            for col in self.feature_cols:
                try:
                    numeric_value = float(_derive_feature_value(col, features))
                except (TypeError, ValueError):
                    numeric_value = 0.0
                if not np.isfinite(numeric_value):
                    numeric_value = 0.0
                values.append(numeric_value)

            x = pd.DataFrame([values], columns=self.feature_cols)
            x_scaled = self.scaler.transform(x)

            probs_by_name = {
                name: float(model.predict_proba(x_scaled)[0][1])
                for name, model in self.models.items()
            }
            mean_prob = self._weighted_mean_scalar(probs_by_name)
            if mean_prob < self.approval_threshold:
                return 0.0

            return mean_prob
        except Exception as e:
            print(f"ML predict error: {e}")
            return 0.0

    def _normalized_weights(self, names: list[str]) -> np.ndarray:
        weights_map = getattr(self, "model_weights", {}) or {}
        raw = np.asarray(
            [max(0.05, float(weights_map.get(n, 1.0))) for n in names],
            dtype=float,
        )
        total = float(raw.sum())
        return (raw / total) if total > 0 else np.full(len(names), 1.0 / max(1, len(names)))

    def _weighted_mean_scalar(self, probs_by_name: dict[str, float]) -> float:
        names = list(probs_by_name.keys())
        weights = self._normalized_weights(names)
        vals = np.asarray([probs_by_name[n] for n in names], dtype=float)
        return float(np.dot(vals, weights))

    def _scale_invariant_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        price_col = "close" if "close" in working.columns else ("ltp" if "ltp" in working.columns else ("ema9" if "ema9" in working.columns else None))
        if price_col is not None:
            px = pd.to_numeric(working[price_col], errors="coerce")
            valid_px = px.notna() & (px > 0)
            for col in ("macd", "macd_signal", "macd_hist"):
                if col in working.columns:
                    num = pd.to_numeric(working[col], errors="coerce")
                    working[col] = np.where(valid_px, (num / px) * 100.0, num)
        working = working.reindex(columns=self.feature_cols, fill_value=0.0).copy()
        return working.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def predict_batch(self, frame: pd.DataFrame) -> np.ndarray:
        """Vectorized skill-weighted ensemble probability estimation over a batch of feature rows."""
        if not self.is_loaded or len(self.models) < 4 or frame.empty:
            return np.zeros(len(frame), dtype=float)
        working = self._scale_invariant_frame(frame)
        x_scaled = self.scaler.transform(working)
        names = list(self.models.keys())
        weights = self._normalized_weights(names)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
            mat = np.stack([self.models[n].predict_proba(x_scaled)[:, 1] for n in names], axis=0)
        probs = np.tensordot(weights, mat, axes=(0, 0))
        return np.asarray(probs, dtype=float)

    def train_on_backtest_data(
        self,
        backtest_df: pd.DataFrame,
        mode: str = "standard",
        validation_fraction: float = 0.2,
    ):
        mode = mode.lower().strip()
        if mode not in {"standard", "aggressive"}:
            raise ValueError("mode must be 'standard' or 'aggressive'")
        if not 0 < validation_fraction < 0.5:
            raise ValueError("validation_fraction must be between 0 and 0.5")

        print(f"[ML] Training ML Ensemble Tribunal ({mode} mode)...")

        df = backtest_df.copy()
        if all(col in df.columns for col in SCALE_INVARIANT_FEATURE_COLS):
            self.feature_cols = list(SCALE_INVARIANT_FEATURE_COLS)
        price_col = "close" if "close" in df.columns else ("ltp" if "ltp" in df.columns else ("ema9" if "ema9" in df.columns else None))
        if price_col is not None:
            px = pd.to_numeric(df[price_col], errors="coerce")
            valid_px = px.notna() & (px > 0)
            for col in ("macd", "macd_signal", "macd_hist"):
                if col in df.columns:
                    num = pd.to_numeric(df[col], errors="coerce")
                    df[col] = np.where(valid_px, (num / px) * 100.0, num)
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0.0
        required_cols = self.feature_cols + ['target']
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required_cols)
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp').reset_index(drop=True)

        # Keep chronological recency focus on huge multi-month intraday corpora
        # while retaining broad multi-regime sample diversity on 30m Upstox history.
        max_rows = 240_000
        if len(df) > max_rows:
            df = df.tail(max_rows).reset_index(drop=True)

        if len(df) < 40:
            return False

        if df["target"].nunique() < 2:
            print("[WARN] Training requires both target classes.")
            return False

        # Keep validation chronological so future labels never influence training or calibration.
        split_index = max(1, int(len(df) * (1.0 - validation_fraction)))
        train_df = df.iloc[:split_index]
        validation_df = df.iloc[split_index:]

        X = df[self.feature_cols]
        y = df['target']
        X_train = train_df[self.feature_cols]
        y_train = train_df["target"]
        self.scaler.fit(X_train)
        X_train_scaled = np.asarray(self.scaler.transform(X_train), dtype=np.float32)
        X_validation_scaled = np.asarray(self.scaler.transform(validation_df[self.feature_cols]), dtype=np.float32)

        n_tr = len(X_train_scaled)
        leaf_lg = max(4, min(45, n_tr // 40))
        leaf_rf = max(2, min(25, n_tr // 50))
        # Keep true posterior P(win|x) consistent across tree GBDTs, MLP, and PyTorch ResNet
        # rather than mixing class_weight="balanced" (~0.50) with unweighted DNN (~0.29).
        pos_weight = 1.0
        class_weight = None
        cpu_threads = os.cpu_count() or 4

        def _build_models(n_samples: int) -> tuple[dict[str, Any], bool]:
            l_lg = max(4, min(45, n_samples // 40))
            l_rf = max(2, min(25, n_samples // 50))
            tree_jobs = max(2, min(8, cpu_threads))
            n_forest = 120 if n_samples >= 40_000 else 220
            forest_max_samples = 0.65 if n_samples >= 40_000 else None
            models: dict[str, Any] = {
                "hgb": HistGradientBoostingClassifier(
                    class_weight=class_weight, max_iter=240, max_depth=5,
                    learning_rate=0.04, max_leaf_nodes=23,
                    min_samples_leaf=l_lg, l2_regularization=4.0, random_state=42,
                ),
                "rf": RandomForestClassifier(
                    class_weight=class_weight, n_estimators=n_forest, max_depth=9,
                    min_samples_leaf=l_rf, max_samples=forest_max_samples, random_state=42, n_jobs=tree_jobs,
                ),
                "et": ExtraTreesClassifier(
                    class_weight=class_weight, n_estimators=n_forest, max_depth=9,
                    min_samples_leaf=l_rf, bootstrap=forest_max_samples is not None, max_samples=forest_max_samples,
                    random_state=42, n_jobs=tree_jobs,
                ),
                "dnn": MLPClassifier(
                    hidden_layer_sizes=(96, 48) if n_samples >= 5000 else (64, 32),
                    max_iter=45 if n_samples >= 20_000 else 120,
                    n_iter_no_change=5,
                    tol=1e-3,
                    batch_size=max(16, min(1024, n_samples // 8)),
                    early_stopping=n_samples >= 50,
                    alpha=0.02,
                    random_state=42,
                ),
            }
            gpu_enabled = False
            if xgb is not None and n_samples >= 60:
                try:
                    probe = xgb.XGBClassifier(
                        n_estimators=2, max_depth=2, tree_method="gpu_hist",
                        predictor="gpu_predictor", gpu_id=0, eval_metric="logloss",
                    )
                    probe.fit(X_train_scaled[:min(64, n_tr)], y_train.iloc[:min(64, n_tr)])
                    models["xgb"] = xgb.XGBClassifier(
                        n_estimators=320, max_depth=4, learning_rate=0.035,
                        subsample=0.85, colsample_bytree=0.80, reg_lambda=5.0,
                        min_child_weight=max(1, min(25, n_samples // 100)),
                        scale_pos_weight=pos_weight, tree_method="gpu_hist",
                        predictor="gpu_predictor", gpu_id=0, random_state=42, eval_metric="logloss",
                    )
                    gpu_enabled = True
                except Exception:
                    models["xgb"] = xgb.XGBClassifier(
                        n_estimators=240, max_depth=4, learning_rate=0.04,
                        subsample=0.85, colsample_bytree=0.80, reg_lambda=5.0,
                        min_child_weight=max(1, min(25, n_samples // 100)),
                        scale_pos_weight=pos_weight, tree_method="hist",
                        n_jobs=tree_jobs, random_state=42, eval_metric="logloss",
                    )
            if lgb is not None and n_samples >= 60:
                models["lgbm"] = lgb.LGBMClassifier(
                    n_estimators=260, max_depth=4, num_leaves=15, learning_rate=0.04,
                    subsample=0.85, subsample_freq=1, colsample_bytree=0.80,
                    reg_lambda=5.0, min_child_samples=l_lg, class_weight=class_weight,
                    n_jobs=tree_jobs, random_state=42, verbose=-1,
                )
            if n_samples >= 500:
                try:
                    from intelligence.deep_quant_net import SklearnDeepIntradayClassifier

                    models["pytorch_resnet"] = SklearnDeepIntradayClassifier(
                        epochs=6 if n_samples >= 20_000 else 10,
                        batch_size=2048 if n_samples >= 10_000 else 1024,
                        lr=3e-3,
                        hidden=128,
                        pos_weight=1.0,
                        seed=42,
                    )
                except Exception:
                    pass
            return models, gpu_enabled

        self.models, gpu_used = _build_models(n_tr)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
            with joblib.parallel_backend("threading"):
                for name, model in self.models.items():
                    model.fit(X_train_scaled, y_train)

            validation_target = validation_df["target"].to_numpy()
            val_probs_by_model: dict[str, np.ndarray] = {
                name: np.clip(model.predict_proba(X_validation_scaled)[:, 1], 1e-5, 1.0 - 1e-5)
                for name, model in self.models.items()
            }
        # Weight ensemble members by chronological validation log-loss sharpness
        # so stronger architectures gain authority over weaker ones automatically.
        val_losses: dict[str, float] = {}
        for name, vp in val_probs_by_model.items():
            ll = float(-np.mean(validation_target * np.log(vp) + (1.0 - validation_target) * np.log(1.0 - vp)))
            val_losses[name] = ll
        min_ll = min(val_losses.values()) if val_losses else 0.5
        raw_weights = {
            name: float(np.clip(np.exp(-6.0 * (ll - min_ll)), 0.35, 3.0))
            for name, ll in val_losses.items()
        }
        w_sum = sum(raw_weights.values()) or 1.0
        self.model_weights = {name: round(w / w_sum, 4) for name, w in raw_weights.items()}

        names_order = list(val_probs_by_model.keys())
        w_vec = self._normalized_weights(names_order)
        validation_probabilities = np.tensordot(
            w_vec,
            np.stack([val_probs_by_model[n] for n in names_order], axis=0),
            axes=(0, 0),
        )

        # Calibrate approval threshold strictly on chronological validation set.
        # For 2.5 ATR TP / 1.5 ATR SL after ~0.25R slippage+fees, break-even win rate is ~43.8%.
        # Prefer precision-edge thresholds (>= 47% WR) so choppy regimes don't overwhelm EV.
        candidate_thresholds = (
            (0.47, 0.49, 0.51, 0.53, 0.55, 0.58, 0.60, 0.62)
            if mode == "standard"
            else (
                (0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56)
                if len(validation_df) >= 200
                else (0.37, 0.39, 0.41, 0.45, 0.48)
            )
        )
        min_signals = max(15, int(len(validation_df) * 0.0015)) if len(validation_df) >= 2000 else 5
        best_threshold = 0.52 if mode == "standard" else 0.46
        best_score = float("-inf")
        best_fallback_er = float("-inf")
        best_fallback_th = best_threshold
        for th in candidate_thresholds:
            selected = validation_probabilities >= th
            count = int(selected.sum())
            if count < min_signals:
                continue
            win_rate_sel = float(validation_target[selected].mean())
            expected_r = win_rate_sel * 2.5 - (1.0 - win_rate_sel) * 1.5 - 0.25
            min_wr_gate = 0.47 if len(validation_df) >= 200 else 0.0
            total_utility = (expected_r ** 1.25) * np.sqrt(count) if (expected_r > 0 and win_rate_sel >= min_wr_gate) else float("-inf")
            if expected_r > best_fallback_er:
                best_fallback_er = expected_r
                best_fallback_th = float(th)
            if expected_r > 0 and win_rate_sel >= min_wr_gate and total_utility > best_score:
                best_score = total_utility
                best_threshold = float(th)

        if best_score == float("-inf"):
            best_threshold = best_fallback_th

        threshold = best_threshold
        validation_predictions = validation_probabilities >= threshold
        validation_accuracy = float(np.mean(validation_predictions == validation_target))

        # Refit the persisted ensemble on all available history after the
        # chronological check, preserving the validation result in metadata.
        self.scaler.fit(X)
        X_scaled = np.asarray(self.scaler.transform(X), dtype=np.float32)
        self.models, gpu_used = _build_models(len(X_scaled))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
            with joblib.parallel_backend("threading"):
                for name, model in self.models.items():
                    model.fit(X_scaled, y)
                    if hasattr(model, "n_jobs"):
                        model.n_jobs = 1
                    if name == "xgb":
                        force_xgb_cpu_inference(model)

        self.is_loaded = True
        self.approval_threshold = threshold
        self.training_mode = mode

        # Save
        joblib.dump(self.scaler, self.model_dir / f"{self.prefix}_scaler.joblib")
        for name, model in self.models.items():
            joblib.dump(model, self.model_dir / f"{self.prefix}_{name}.joblib")

        selected_val_mask = validation_probabilities >= threshold
        (self.model_dir / f"{self.prefix}_meta.json").write_text(json.dumps({
            "approval_threshold": self.approval_threshold,
            "training_mode": mode,
            "feature_cols": self.feature_cols,
            "models": list(self.models.keys()),
            "model_weights": self.model_weights,
            "validation_log_losses": {k: round(v, 4) for k, v in val_losses.items()},
            "hardware_acceleration": {
                "cpu_threads": cpu_threads,
                "gpu_cuda_used": gpu_used,
            },
            "training_rows": int(len(train_df)),
            "validation_rows": int(len(validation_df)),
            "validation_accuracy": round(validation_accuracy, 4),
            "validation_selected_signals": int(selected_val_mask.sum()),
            "validation_selected_win_rate": round(
                float(validation_target[selected_val_mask].mean()), 4
            ) if selected_val_mask.any() else 0.0,
            "class_balance": {
                "wins": int((y == 1).sum()),
                "losses": int((y == 0).sum()),
            },
        }, indent=2))

        print(f"[OK] Ensemble ({len(self.models)} models, gpu={gpu_used}, cpu={cpu_threads}) saved. Threshold={threshold:.2f}, Chronological val acc: {validation_accuracy:.1%}")
        return True

ml_filter = MLQualityFilter()
