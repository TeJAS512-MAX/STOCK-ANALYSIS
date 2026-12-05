"""
intelligence/microstructure_agent.py — Calibrated 3-Model Hybrid Microstructure Agent.

Combines tuned LightGBM (60%), XGBoost (20%), and a causal Residual PyTorch
LSTM (20%) over 29 strictly causal + cross-sectional intraday microstructure
features shared with `FeatureStore`. Uses true empirical class priors (no
probability-destroying class-weight balancing), validation early stopping,
short-horizon (2-bar / 1h) cost-clearing labels (+0.25%), and purged chronological
train / validation / blind-holdout splits.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from intelligence.feature_store import (
    SHARED_MICRO_BASE_COLS,
    compute_microstructure_indicators,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MICRO_LGBM_PATH = DATA_DIR / "microstructure_lgbm.joblib"
MICRO_LSTM_PATH = DATA_DIR / "microstructure_lstm.pt"
MICRO_REPORT_PATH = DATA_DIR / "microstructure_report.json"

MICRO_FEATURE_COLS = [
    *SHARED_MICRO_BASE_COLS,
    "mkt_ret_1",
    "mkt_ret_5",
    "rel_strength_1",
    "rel_strength_5",
]
CLASSES = (-1, 0, 1)  # index 0: DOWN (-1), 1: NEUTRAL (0), 2: UP (+1)
SEQ_LEN = 30
LGBM_WEIGHT = 0.60
XGB_WEIGHT = 0.20
LSTM_WEIGHT = 0.20
DEFAULT_HORIZON_BARS = 2
DEFAULT_BARRIER_PCT = 0.25
DEFAULT_MIN_CONFIDENCE = 0.54


class MicrostructureLSTM(nn.Module):
    """Causal PyTorch LayerNorm-LSTM + Residual classifier for 3-class probabilities."""

    def __init__(self, n_features: int = len(MICRO_FEATURE_COLS), hidden_size: int = 48, num_layers: int = 2) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.15 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_size, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = self.input_proj(x)
        out, _ = self.lstm(proj)
        return self.head(out[:, -1, :] + proj[:, -1, :])


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    if len(probs) == 0:
        return probs
    arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    sums = np.clip(arr.sum(axis=1, keepdims=True), 1e-12, None)
    return arr / sums


def build_microstructure_frame(
    candles: list[dict[str, Any]],
    *,
    horizon_bars: int = DEFAULT_HORIZON_BARS,
    barrier_pct: float = DEFAULT_BARRIER_PCT,
    include_targets: bool = True,
    market_ret_1: float = 0.0,
    market_ret_5: float = 0.0,
) -> pd.DataFrame:
    """Compute strictly causal 29-feature microstructure frame for one symbol."""
    if not candles or len(candles) < 40:
        return pd.DataFrame()

    raw = pd.DataFrame(candles).copy()
    for c in ("open", "high", "low", "close", "volume"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    if len(raw) < 40:
        return pd.DataFrame()

    df = compute_microstructure_indicators(raw, market_ret_1=market_ret_1, market_ret_5=market_ret_5)

    if include_targets:
        close = df["close"].astype(float)
        fwd_ret_pct = ((close.shift(-horizon_bars) / close) - 1.0) * 100.0
        target = np.where(fwd_ret_pct > barrier_pct, 2, np.where(fwd_ret_pct < -barrier_pct, 0, 1))
        df["target_cls"] = target
        df["fwd_ret_pct"] = fwd_ret_pct
        df = df.iloc[25:].dropna(subset=["fwd_ret_pct"]).reset_index(drop=True)

    for col in MICRO_FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


class MicrostructureAgent:
    """Calibrated LightGBM + XGBoost + Causal PyTorch LSTM microstructure estimator."""

    def __init__(self, *, min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> None:
        self.min_confidence = float(min_confidence)
        self.scaler: StandardScaler | None = None
        self.lgbm_model: lgb.LGBMClassifier | None = None
        self.xgb_model: xgb.XGBClassifier | None = None
        self.lstm_model: MicrostructureLSTM | None = None
        self.weights: tuple[float, float, float] = (LGBM_WEIGHT, XGB_WEIGHT, LSTM_WEIGHT)
        self.seq_len: int = SEQ_LEN
        self.feature_cols: list[str] = list(MICRO_FEATURE_COLS)
        self.is_loaded: bool = False
        self._lock = threading.Lock()
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not MICRO_LGBM_PATH.is_file() or not MICRO_LSTM_PATH.is_file():
            return
        try:
            bundle = joblib.load(MICRO_LGBM_PATH)
            saved_cols = list(bundle.get("feature_cols") or [])
            if saved_cols != MICRO_FEATURE_COLS:
                return
            self.scaler = bundle["scaler"]
            self.lgbm_model = bundle["lgbm_model"]
            self.xgb_model = bundle.get("xgb_model")
            if bundle.get("weights") is not None:
                self.weights = tuple(float(x) for x in bundle["weights"])
            if bundle.get("min_confidence") is not None:
                self.min_confidence = float(bundle["min_confidence"])
            ckpt = torch.load(MICRO_LSTM_PATH, map_location="cpu", weights_only=False)
            self.seq_len = int(ckpt.get("seq_len", SEQ_LEN))
            net = MicrostructureLSTM(n_features=len(MICRO_FEATURE_COLS))
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.lstm_model = net
            self.is_loaded = True
        except Exception as exc:
            logger.debug("Microstructure artifacts not loaded: %s", exc)
            self.is_loaded = False

    def train(
        self,
        historical_data: dict[str, list[dict[str, Any]]],
        *,
        horizon_bars: int = DEFAULT_HORIZON_BARS,
        barrier_pct: float = DEFAULT_BARRIER_PCT,
        lstm_epochs: int = 6,
        max_rows: int = 200_000,
        save_artifacts: bool = True,
    ) -> dict[str, Any]:
        """Train LightGBM + XGBoost + Causal PyTorch LSTM on purged chronological OHLCV panels."""
        raw_frames: list[pd.DataFrame] = []
        for sym, candles in historical_data.items():
            if not candles or sym.upper() == "NIFTY50":
                continue
            f = build_microstructure_frame(
                candles,
                horizon_bars=horizon_bars,
                barrier_pct=barrier_pct,
                include_targets=True,
            )
            if len(f) < self.seq_len + 10:
                continue
            f["symbol"] = sym.upper()
            raw_frames.append(f)

        if not raw_frames:
            return {"status": "insufficient_data", "trained": False}

        panel = pd.concat(raw_frames, ignore_index=True)
        # Compute purely causal cross-sectional universe return per bar timestamp
        panel["mkt_ret_1"] = panel.groupby("timestamp")["returns_1"].transform("mean")
        panel["mkt_ret_5"] = panel.groupby("timestamp")["returns_5"].transform("mean")
        panel["rel_strength_1"] = panel["returns_1"] - panel["mkt_ret_1"]
        panel["rel_strength_5"] = panel["returns_5"] - panel["mkt_ret_5"]

        seq_parts: list[np.ndarray] = []
        seq_targets: list[np.ndarray] = []
        seq_fwd: list[np.ndarray] = []
        seq_ts: list[np.ndarray] = []

        for _, grp in panel.groupby("symbol", sort=False):
            g = grp.sort_values("timestamp").reset_index(drop=True)
            if len(g) < self.seq_len + 5:
                continue
            arr = g[MICRO_FEATURE_COLS].to_numpy(dtype=np.float32)
            wins = sliding_window_view(arr, (self.seq_len, len(MICRO_FEATURE_COLS)))[:, 0, :, :]
            seq_parts.append(np.ascontiguousarray(wins, dtype=np.float32))
            seq_targets.append(g["target_cls"].to_numpy(dtype=np.int64)[self.seq_len - 1 :])
            seq_fwd.append(g["fwd_ret_pct"].to_numpy(dtype=np.float32)[self.seq_len - 1 :])
            seq_ts.append(g["timestamp"].to_numpy()[self.seq_len - 1 :])

        if not seq_parts:
            return {"status": "insufficient_data", "trained": False}

        X_seq_all = np.concatenate(seq_parts, axis=0)
        y_seq_all = np.concatenate(seq_targets, axis=0)
        fwd_all = np.concatenate(seq_fwd, axis=0)
        ts_seq_all = np.concatenate(seq_ts, axis=0)

        order = np.argsort(ts_seq_all)
        X_seq_all = X_seq_all[order]
        y_seq_all = y_seq_all[order]
        fwd_all = fwd_all[order]

        if len(X_seq_all) > max_rows:
            X_seq_all = X_seq_all[-max_rows:]
            y_seq_all = y_seq_all[-max_rows:]
            fwd_all = fwd_all[-max_rows:]

        n = len(X_seq_all)
        purge = min(max(30, horizon_bars * 70), n // 20)
        tr_end = int(n * 0.70)
        va_start = min(n - 4, tr_end + purge)
        va_end = int(n * 0.85)
        te_start = min(n - 2, va_end + purge)

        X_flat_tr = X_seq_all[:tr_end, -1, :]
        y_tr = y_seq_all[:tr_end]
        X_flat_va = X_seq_all[va_start:va_end, -1, :]
        y_va = y_seq_all[va_start:va_end]
        fwd_va = fwd_all[va_start:va_end]
        y_te = y_seq_all[te_start:]
        fwd_te = fwd_all[te_start:]

        scaler = StandardScaler()
        scaler.fit(X_flat_tr)

        def _scale_seq(seqs: np.ndarray) -> np.ndarray:
            s0, s1, s2 = seqs.shape
            scaled = scaler.transform(seqs.reshape(-1, s2)).reshape(s0, s1, s2)
            return np.clip(scaled, -8.0, 8.0).astype(np.float32)

        X_tr_s = _scale_seq(X_seq_all[:tr_end])
        X_va_s = _scale_seq(X_seq_all[va_start:va_end])
        X_te_s = _scale_seq(X_seq_all[te_start:])

        # 1. Early-stopped LightGBM with true empirical class priors (zero distortion)
        lgbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=500,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.03,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.80,
            reg_lambda=2.0,
            min_child_samples=max(20, min(60, len(y_tr) // 150)),
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        if len(X_va_s) >= 200:
            lgbm.fit(
                X_tr_s[:, -1, :],
                y_tr,
                eval_set=[(X_va_s[:, -1, :], y_va)],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
        else:
            lgbm.fit(X_tr_s[:, -1, :], y_tr)
        lgbm.set_params(n_jobs=1)

        # 2. Early-stopped XGBoost multi-class companion
        xgb_clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=320,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_lambda=3.0,
            tree_method="hist",
            eval_metric="mlogloss",
            n_jobs=4,
            random_state=42,
        )
        if len(X_va_s) >= 200 and len(np.unique(y_tr)) == 3 and len(np.unique(y_va)) == 3:
            xgb_clf.set_params(early_stopping_rounds=25)
            xgb_clf.fit(
                X_tr_s[:, -1, :],
                y_tr,
                eval_set=[(X_va_s[:, -1, :], y_va)],
                verbose=False,
            )
        else:
            xgb_clf.fit(X_tr_s[:, -1, :], y_tr)
        xgb_clf.set_params(n_jobs=1)

        # 3. Causal PyTorch Residual LayerNorm-LSTM with validation early stopping
        torch.manual_seed(42)
        try:
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2 or 2)))
        except Exception:
            pass

        lstm_net = MicrostructureLSTM(n_features=len(MICRO_FEATURE_COLS))
        criterion = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(lstm_net.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, lstm_epochs))

        xt = torch.from_numpy(X_tr_s)
        yt = torch.from_numpy(y_tr)
        xv = torch.from_numpy(X_va_s) if len(X_va_s) else None
        yv = torch.from_numpy(y_va) if len(X_va_s) else None
        rng = np.random.default_rng(42)
        batch_sz = 1024 if len(xt) >= 8192 else 256
        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None

        for _ in range(max(1, int(lstm_epochs))):
            lstm_net.train()
            perm = rng.permutation(len(xt))
            for i in range(0, len(xt), batch_sz):
                idx = perm[i : i + batch_sz]
                if len(idx) < 4:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = lstm_net(xt[idx])
                loss = criterion(logits, yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lstm_net.parameters(), 1.0)
                opt.step()
            sched.step()
            if xv is not None and yv is not None and len(xv) > 0:
                lstm_net.eval()
                with torch.no_grad():
                    v_loss = 0.0
                    v_n = 0
                    for j in range(0, len(xv), 2048):
                        out_v = lstm_net(xv[j : j + 2048])
                        l_v = criterion(out_v, yv[j : j + 2048]).item()
                        v_loss += l_v * len(out_v)
                        v_n += len(out_v)
                    mean_v = v_loss / max(1, v_n)
                    if mean_v < best_val_loss:
                        best_val_loss = mean_v
                        best_state = {k: v.detach().cpu().clone() for k, v in lstm_net.state_dict().items()}

        if best_state is not None:
            lstm_net.load_state_dict(best_state)
        lstm_net.eval()

        def _component_probs(seqs_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p_lgb = np.asarray(lgbm.predict_proba(seqs_scaled[:, -1, :]), dtype=np.float64)
            p_xgb = np.asarray(xgb_clf.predict_proba(seqs_scaled[:, -1, :]), dtype=np.float64)
            outs = []
            with torch.no_grad():
                for i in range(0, len(seqs_scaled), 2048):
                    logits = lstm_net(torch.from_numpy(seqs_scaled[i : i + 2048]))
                    outs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            p_lstm = np.concatenate(outs, axis=0).astype(np.float64) if outs else np.full_like(p_lgb, 1.0 / 3.0)
            return p_lgb, p_xgb, p_lstm

        va_lgb, va_xgb, va_lstm = _component_probs(X_va_s) if len(X_va_s) else (np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)))
        te_lgb, te_xgb, te_lstm = _component_probs(X_te_s) if len(X_te_s) else (np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)))

        # Select validation-optimal ensemble blend weights (guaranteeing all 3 families contribute)
        best_weights = (LGBM_WEIGHT, XGB_WEIGHT, LSTM_WEIGHT)
        if len(va_lgb) >= 200:
            best_ll = float("inf")
            for w_l in (0.60, 0.70, 0.75):
                for w_x in (0.10, 0.15, 0.20, 0.25):
                    w_s = round(1.0 - w_l - w_x, 2)
                    if w_s < 0.10 or w_s > 0.30:
                        continue
                    cand_p = _normalize_probs(w_l * va_lgb + w_x * va_xgb + w_s * va_lstm)
                    try:
                        ll_c = float(log_loss(y_va, cand_p, labels=[0, 1, 2]))
                        if ll_c < best_ll:
                            best_ll = ll_c
                            best_weights = (w_l, w_x, w_s)
                    except Exception:
                        pass

        w_l, w_x, w_s = best_weights
        va_probs = _normalize_probs(w_l * va_lgb + w_x * va_xgb + w_s * va_lstm) if len(va_lgb) else np.empty((0, 3))
        te_probs = _normalize_probs(w_l * te_lgb + w_x * te_xgb + w_s * te_lstm) if len(te_lgb) else np.empty((0, 3))

        # Precision-first directional threshold calibration strictly on validation split
        cal_conf = float(self.min_confidence)
        if len(va_probs) >= 200:
            best_utility = -1.0
            for th in (0.52, 0.54, 0.55, 0.57, 0.60):
                preds_c = np.argmax(va_probs, axis=1)
                confs = np.max(va_probs, axis=1)
                dm = (confs >= th) & (preds_c != 1)
                n_dm = int(dm.sum())
                if n_dm >= 25:
                    sign_hit = float((((preds_c[dm] == 2) & (fwd_va[dm] > 0)) | ((preds_c[dm] == 0) & (fwd_va[dm] < 0))).mean())
                    utility = (sign_hit - 0.54) * float(np.log1p(n_dm))
                    if utility > best_utility:
                        best_utility = utility
                        cal_conf = float(th)
            self.min_confidence = cal_conf

        def _eval_split(probs: np.ndarray, y_true: np.ndarray, fwd_rets: np.ndarray) -> dict[str, Any]:
            if len(probs) == 0:
                return {
                    "samples": 0, "accuracy": 0.0, "macro_f1": 0.0, "log_loss": None,
                    "roc_auc_ovr": None, "confident_signals": 0,
                    "confident_exact_win_rate_pct": 0.0, "confident_dir_win_rate_pct": 0.0,
                }
            probs_clean = _normalize_probs(probs)
            preds_c = np.argmax(probs_clean, axis=1)
            confs = np.max(probs_clean, axis=1)
            dir_mask = (confs >= self.min_confidence) & (preds_c != 1)
            n_dir = int(dir_mask.sum())
            exact_wins = int(np.sum(preds_c[dir_mask] == y_true[dir_mask])) if n_dir > 0 else 0
            sign_wins = int(
                np.sum(((preds_c[dir_mask] == 2) & (fwd_rets[dir_mask] > 0)) | ((preds_c[dir_mask] == 0) & (fwd_rets[dir_mask] < 0)))
            ) if n_dir > 0 else 0
            try:
                ll = round(float(log_loss(y_true, probs_clean, labels=[0, 1, 2])), 4)
            except Exception:
                ll = None
            try:
                auc_val = round(float(roc_auc_score(y_true, probs_clean, multi_class="ovr", labels=[0, 1, 2])), 4)
            except Exception:
                auc_val = None
            return {
                "samples": int(len(y_true)),
                "accuracy": round(float(accuracy_score(y_true, preds_c)), 4),
                "macro_f1": round(float(f1_score(y_true, preds_c, average="macro", zero_division=0)), 4),
                "log_loss": ll,
                "roc_auc_ovr": auc_val,
                "confident_signals": n_dir,
                "confident_exact_win_rate_pct": round(exact_wins / n_dir * 100.0, 2) if n_dir > 0 else 0.0,
                "confident_dir_win_rate_pct": round(sign_wins / n_dir * 100.0, 2) if n_dir > 0 else 0.0,
            }

        val_metrics = _eval_split(va_probs, y_va, fwd_va)
        test_metrics = _eval_split(te_probs, y_te, fwd_te)

        with self._lock:
            self.scaler = scaler
            self.lgbm_model = lgbm
            self.xgb_model = xgb_clf
            self.lstm_model = lstm_net
            self.weights = best_weights
            self.is_loaded = True

        report = {
            "status": "ok",
            "trained": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "architecture": f"{int(w_l*100)}% LightGBM + {int(w_x*100)}% XGBoost + {int(w_s*100)}% Residual PyTorch LSTM (30-bar causal window)",
            "ensemble_weights": {"lgbm": w_l, "xgb": w_x, "lstm": w_s},
            "feature_count": len(MICRO_FEATURE_COLS),
            "horizon_bars": int(horizon_bars),
            "barrier_pct": float(barrier_pct),
            "min_confidence": round(self.min_confidence, 2),
            "total_samples": int(n),
            "train_samples": int(tr_end),
            "validation_metrics": val_metrics,
            "holdout_test_metrics": test_metrics,
        }
        if save_artifacts:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "scaler": scaler,
                    "lgbm_model": lgbm,
                    "xgb_model": xgb_clf,
                    "feature_cols": MICRO_FEATURE_COLS,
                    "min_confidence": self.min_confidence,
                    "weights": best_weights,
                },
                MICRO_LGBM_PATH,
            )
            torch.save(
                {"seq_len": self.seq_len, "state_dict": lstm_net.state_dict()},
                MICRO_LSTM_PATH,
            )
            MICRO_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def predict(
        self,
        feature_dict: dict[str, Any],
        *,
        sequence_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Return calibrated {prob_up, prob_down, prob_neutral, confidence, signal, micro_score}."""
        if not self.is_loaded or self.scaler is None or self.lgbm_model is None:
            return {
                "prob_down": 0.3333,
                "prob_neutral": 0.3334,
                "prob_up": 0.3333,
                "confidence": 0.3334,
                "signal": "HOLD",
                "micro_score": 0.0,
                "model_loaded": False,
            }

        row_vec = np.asarray(
            [[float(feature_dict.get(c, 0.0) or 0.0) for c in MICRO_FEATURE_COLS]],
            dtype=np.float32,
        )
        row_scaled = np.clip(self.scaler.transform(row_vec), -8.0, 8.0).astype(np.float32)

        with self._lock:
            p_lgb = np.asarray(self.lgbm_model.predict_proba(row_scaled)[0], dtype=np.float64)
            p_xgb = (
                np.asarray(self.xgb_model.predict_proba(row_scaled)[0], dtype=np.float64)
                if self.xgb_model is not None
                else p_lgb
            )
            lstm = self.lstm_model
            w_l, w_x, w_s = self.weights

        if lstm is not None and sequence_df is not None and len(sequence_df) >= self.seq_len:
            tail = sequence_df.tail(self.seq_len).copy()
            for col in MICRO_FEATURE_COLS:
                if col not in tail.columns:
                    tail[col] = float(feature_dict.get(col, 0.0) or 0.0)
            seq_mat = np.array(tail[MICRO_FEATURE_COLS].to_numpy(dtype=np.float32), copy=True)
            seq_mat[-1] = row_vec[0]  # preserve latest live depth / market context override
            seq_scaled = np.clip(self.scaler.transform(seq_mat), -8.0, 8.0).astype(np.float32)
            with torch.no_grad():
                logits = lstm(torch.from_numpy(seq_scaled[None, :, :]))
                p_lstm = torch.softmax(logits, dim=-1).cpu().numpy()[0].astype(np.float64)
            probs = w_l * p_lgb + w_x * p_xgb + w_s * p_lstm
        else:
            probs = (w_l * p_lgb + w_x * p_xgb) / max(1e-9, w_l + w_x)

        probs = _normalize_probs(probs[None, :])[0]
        p_down, p_neutral, p_up = float(probs[0]), float(probs[1]), float(probs[2])
        conf = float(max(p_down, p_neutral, p_up))
        best_cls = int(np.argmax(probs))

        if conf < self.min_confidence or best_cls == 1:
            signal = "HOLD"
        elif best_cls == 2:
            signal = "BUY"
        else:
            signal = "SELL"

        micro_score = round(max(-1.0, min(1.0, p_up - p_down)), 4)
        return {
            "prob_down": round(p_down, 4),
            "prob_neutral": round(p_neutral, 4),
            "prob_up": round(p_up, 4),
            "confidence": round(conf, 4),
            "signal": signal,
            "micro_score": micro_score,
            "min_confidence": round(self.min_confidence, 2),
            "model_loaded": True,
        }


microstructure_agent = MicrostructureAgent()
