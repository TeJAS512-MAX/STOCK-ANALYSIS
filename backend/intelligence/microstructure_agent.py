"""
intelligence/microstructure_agent.py — Hybrid LightGBM + PyTorch LSTM Microstructure Agent.

Combines 3-class LightGBM (70%) and a causal 50-bar PyTorch LSTM (30%) over causal
FeatureStore microstructure features (`order_book_imbalance`, `volume_ratio`, `rsi`,
`macd_histogram`, `vwap_distance_pct`, `returns_1`, `returns_5`, `rolling_volatility`,
`bb_pct_b`) using cost-aware forward return targets (> 0.25% to clear NSE intraday costs)
and strict purged chronological train/val/test evaluation.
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
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

from intelligence.feature_store import (
    bollinger_bands,
    macd,
    order_book_imbalance,
    rolling_volatility,
    rsi,
    volume_ratio,
    vwap,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MICRO_LGBM_PATH = DATA_DIR / "microstructure_lgbm.joblib"
MICRO_LSTM_PATH = DATA_DIR / "microstructure_lstm.pt"
MICRO_REPORT_PATH = DATA_DIR / "microstructure_report.json"

MICRO_FEATURE_COLS = [
    "order_book_imbalance",
    "volume_ratio",
    "rsi",
    "macd_histogram",
    "vwap_distance_pct",
    "returns_1",
    "returns_5",
    "rolling_volatility",
    "bb_pct_b",
]
CLASSES = (-1, 0, 1)  # index 0: DOWN (-1), 1: NEUTRAL (0), 2: UP (+1)
SEQ_LEN = 30
LGBM_WEIGHT = 0.70
LSTM_WEIGHT = 0.30
DEFAULT_MIN_CONFIDENCE = 0.60


class MicrostructureLSTM(nn.Module):
    """Causal PyTorch sequence LSTM classifier for 3-class [DOWN, NEUTRAL, UP] probabilities."""

    def __init__(self, n_features: int = len(MICRO_FEATURE_COLS), hidden_size: int = 48, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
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
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def build_microstructure_frame(
    candles: list[dict[str, Any]],
    *,
    horizon_bars: int = 10,
    barrier_pct: float = 0.30,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Compute strictly causal microstructure features (and optional cost-aware labels) for one symbol."""
    if not candles or len(candles) < 40:
        return pd.DataFrame()

    df = pd.DataFrame(candles).copy()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 40:
        return pd.DataFrame()

    close = df["close"].astype(float)
    df["rsi"] = rsi(df, period=14)
    _, _, m_hist = macd(df)
    df["macd_histogram"] = ((m_hist / close.replace(0.0, np.nan)) * 100.0).fillna(0.0)
    _, _, _, bb_pb = bollinger_bands(df)
    df["bb_pct_b"] = bb_pb
    vw = vwap(df)
    df["vwap_distance_pct"] = (((close - vw) / vw.replace(0.0, np.nan)) * 100.0).fillna(0.0)
    df["volume_ratio"] = volume_ratio(df, period=20)
    df["rolling_volatility"] = rolling_volatility(df, period=20)
    df["returns_1"] = (close.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0)
    df["returns_5"] = (close.pct_change(5).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0)

    if "order_book_imbalance" in df.columns:
        df["order_book_imbalance"] = pd.to_numeric(df["order_book_imbalance"], errors="coerce").fillna(0.0).clip(-1.0, 1.0)
    elif "bid_qty" in df.columns and "ask_qty" in df.columns:
        df["order_book_imbalance"] = [
            order_book_imbalance(b, a) for b, a in zip(df["bid_qty"], df["ask_qty"])
        ]
    else:
        # Causal candle close-pressure proxy when L2 depth is absent in historical OHLCV bars
        hl_span = (df["high"] - df["low"]).replace(0.0, np.nan)
        candle_pressure = ((2.0 * close - df["high"] - df["low"]) / hl_span).fillna(0.0)
        df["order_book_imbalance"] = (candle_pressure.rolling(3, min_periods=1).mean()).clip(-1.0, 1.0)

    if include_targets:
        fwd_ret_pct = ((close.shift(-horizon_bars) / close) - 1.0) * 100.0
        target = np.where(fwd_ret_pct > barrier_pct, 2, np.where(fwd_ret_pct < -barrier_pct, 0, 1))
        df["target_cls"] = target
        df["valid_target"] = fwd_ret_pct.notna()
        df = df[df["valid_target"]].drop(columns=["valid_target"]).reset_index(drop=True)

    for col in MICRO_FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


class MicrostructureAgent:
    """70% LightGBM + 30% PyTorch LSTM 3-class intraday microstructure probability estimator."""

    def __init__(self, *, min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> None:
        self.min_confidence = float(min_confidence)
        self.scaler: StandardScaler | None = None
        self.lgbm_model: lgb.LGBMClassifier | None = None
        self.lstm_model: MicrostructureLSTM | None = None
        self.seq_len: int = SEQ_LEN
        self.is_loaded: bool = False
        self._lock = threading.Lock()
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not MICRO_LGBM_PATH.is_file() or not MICRO_LSTM_PATH.is_file():
            return
        try:
            bundle = joblib.load(MICRO_LGBM_PATH)
            self.scaler = bundle["scaler"]
            self.lgbm_model = bundle["lgbm_model"]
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
        horizon_bars: int = 10,
        barrier_pct: float = 0.30,
        lstm_epochs: int = 8,
        max_rows: int = 180_000,
        save_artifacts: bool = True,
    ) -> dict[str, Any]:
        """Train 70% LightGBM + 30% PyTorch LSTM on purged chronological OHLCV microstructure panels."""
        parts: list[pd.DataFrame] = []
        seq_parts: list[np.ndarray] = []
        seq_targets: list[np.ndarray] = []
        seq_ts: list[np.ndarray] = []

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
            parts.append(f)

            arr = f[MICRO_FEATURE_COLS].to_numpy(dtype=np.float32)
            wins = sliding_window_view(arr, (self.seq_len, len(MICRO_FEATURE_COLS)))[:, 0, :, :]
            seq_parts.append(np.ascontiguousarray(wins, dtype=np.float32))
            seq_targets.append(f["target_cls"].to_numpy(dtype=np.int64)[self.seq_len - 1 :])
            seq_ts.append(f["timestamp"].to_numpy()[self.seq_len - 1 :])

        if not parts or not seq_parts:
            return {"status": "insufficient_data", "trained": False}

        panel = pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        X_seq_all = np.concatenate(seq_parts, axis=0)
        y_seq_all = np.concatenate(seq_targets, axis=0)
        ts_seq_all = np.concatenate(seq_ts, axis=0)

        order = np.argsort(ts_seq_all)
        X_seq_all = X_seq_all[order]
        y_seq_all = y_seq_all[order]

        if len(X_seq_all) > max_rows:
            X_seq_all = X_seq_all[-max_rows:]
            y_seq_all = y_seq_all[-max_rows:]
            panel = panel.tail(max_rows).reset_index(drop=True)

        # Chronological 70% Train / 15% Val / 15% Holdout Test with gap purge >= horizon_bars * symbols
        n = len(X_seq_all)
        purge = min(max(20, horizon_bars * 40), n // 20)
        tr_end = int(n * 0.70)
        va_start = min(n - 4, tr_end + purge)
        va_end = int(n * 0.85)
        te_start = min(n - 2, va_end + purge)

        X_flat_tr = X_seq_all[:tr_end, -1, :]
        y_tr = y_seq_all[:tr_end]
        X_flat_va = X_seq_all[va_start:va_end, -1, :]
        y_va = y_seq_all[va_start:va_end]
        X_flat_te = X_seq_all[te_start:, -1, :]
        y_te = y_seq_all[te_start:]

        scaler = StandardScaler()
        scaler.fit(X_flat_tr)

        def _scale_seq(seqs: np.ndarray) -> np.ndarray:
            s0, s1, s2 = seqs.shape
            scaled = scaler.transform(seqs.reshape(-1, s2)).reshape(s0, s1, s2)
            return np.clip(scaled, -8.0, 8.0).astype(np.float32)

        X_tr_s = _scale_seq(X_seq_all[:tr_end])
        X_va_s = _scale_seq(X_seq_all[va_start:va_end])
        X_te_s = _scale_seq(X_seq_all[te_start:])

        # 1. LightGBM 3-class classifier
        lgbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=220,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.04,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            min_child_samples=max(20, min(80, len(y_tr) // 100)),
            class_weight="balanced",
            n_jobs=1,
            random_state=42,
            verbose=-1,
        )
        lgbm.fit(X_tr_s[:, -1, :], y_tr)

        # 2. PyTorch Causal LSTM 3-class classifier
        torch.manual_seed(42)
        try:
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2 or 2)))
        except Exception:
            pass

        counts = np.bincount(y_tr, minlength=3).astype(float)
        counts = np.maximum(counts, 1.0)
        cls_weights = (counts.sum() / (3.0 * counts)).astype(np.float32)

        lstm_net = MicrostructureLSTM(n_features=len(MICRO_FEATURE_COLS))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(cls_weights))
        opt = torch.optim.AdamW(lstm_net.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, lstm_epochs))

        xt = torch.from_numpy(X_tr_s)
        yt = torch.from_numpy(y_tr)
        rng = np.random.default_rng(42)
        batch_sz = 1024 if len(xt) >= 8192 else 256
        lstm_net.train()
        for _ in range(max(1, int(lstm_epochs))):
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
        lstm_net.eval()

        def _predict_probs(seqs_scaled: np.ndarray) -> np.ndarray:
            p_lgb = lgbm.predict_proba(seqs_scaled[:, -1, :])
            outs = []
            with torch.no_grad():
                for i in range(0, len(seqs_scaled), 2048):
                    logits = lstm_net(torch.from_numpy(seqs_scaled[i : i + 2048]))
                    outs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            p_lstm = np.concatenate(outs, axis=0) if outs else np.full_like(p_lgb, 1.0 / 3.0)
            return LGBM_WEIGHT * p_lgb + LSTM_WEIGHT * p_lstm

        va_probs = _predict_probs(X_va_s) if len(X_va_s) else np.empty((0, 3))
        te_probs = _predict_probs(X_te_s) if len(X_te_s) else np.empty((0, 3))

        va_pred = np.argmax(va_probs, axis=1) if len(va_probs) else np.empty((0,))
        te_pred = np.argmax(te_probs, axis=1) if len(te_probs) else np.empty((0,))

        # Directional selectivity at confidence >= min_confidence
        def _dir_metrics(probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
            if len(probs) == 0:
                return {"samples": 0, "accuracy": 0.0, "macro_f1": 0.0, "confident_signals": 0, "confident_dir_win_rate_pct": 0.0}
            preds_c = np.argmax(probs, axis=1)
            confs = np.max(probs, axis=1)
            dir_mask = (confs >= self.min_confidence) & (preds_c != 1)
            n_dir = int(dir_mask.sum())
            dir_wins = int(np.sum(preds_c[dir_mask] == y_true[dir_mask])) if n_dir > 0 else 0
            try:
                ll = round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 4)
            except Exception:
                ll = None
            return {
                "samples": int(len(y_true)),
                "accuracy": round(float(accuracy_score(y_true, preds_c)), 4),
                "macro_f1": round(float(f1_score(y_true, preds_c, average="macro", zero_division=0)), 4),
                "log_loss": ll,
                "confident_signals": n_dir,
                "confident_dir_win_rate_pct": round(dir_wins / n_dir * 100.0, 2) if n_dir > 0 else 0.0,
            }

        val_metrics = _dir_metrics(va_probs, y_va)
        test_metrics = _dir_metrics(te_probs, y_te)

        with self._lock:
            self.scaler = scaler
            self.lgbm_model = lgbm
            self.lstm_model = lstm_net
            self.is_loaded = True

        report = {
            "status": "ok",
            "trained": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "architecture": "70% LightGBM (3-class) + 30% PyTorch LSTM (30-bar causal window)",
            "horizon_bars": int(horizon_bars),
            "barrier_pct": float(barrier_pct),
            "min_confidence": self.min_confidence,
            "total_samples": int(n),
            "train_samples": int(tr_end),
            "validation_metrics": val_metrics,
            "holdout_test_metrics": test_metrics,
        }

        if save_artifacts:
            MICRO_LGBM_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp_lgb = MICRO_LGBM_PATH.with_suffix(".joblib.tmp")
            joblib.dump({"scaler": scaler, "lgbm_model": lgbm, "feature_cols": MICRO_FEATURE_COLS}, tmp_lgb)
            tmp_lgb.replace(MICRO_LGBM_PATH)

            tmp_pt = MICRO_LSTM_PATH.with_suffix(".pt.tmp")
            torch.save({"state_dict": lstm_net.state_dict(), "seq_len": self.seq_len, "feature_cols": MICRO_FEATURE_COLS}, tmp_pt)
            tmp_pt.replace(MICRO_LSTM_PATH)

            tmp_rep = MICRO_REPORT_PATH.with_suffix(".json.tmp")
            tmp_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
            tmp_rep.replace(MICRO_REPORT_PATH)

        return report

    def predict(
        self,
        feature_dict: dict[str, Any],
        *,
        sequence_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Predict {prob_up, prob_down, prob_neutral, confidence, signal, micro_score} cleanly."""
        if not self.is_loaded or self.scaler is None or self.lgbm_model is None or self.lstm_model is None:
            return {
                "prob_up": 0.3333,
                "prob_down": 0.3333,
                "prob_neutral": 0.3334,
                "confidence": 0.3334,
                "signal": "HOLD",
                "micro_score": 0.0,
                "model_loaded": False,
            }

        row_vals = np.array([[float(feature_dict.get(col, 0.0) or 0.0) for col in MICRO_FEATURE_COLS]], dtype=np.float32)
        row_scaled = np.clip(self.scaler.transform(row_vals), -8.0, 8.0).astype(np.float32)
        p_lgb = self.lgbm_model.predict_proba(row_scaled)[0]

        if sequence_df is not None and not sequence_df.empty:
            seq_raw = (
                sequence_df.reindex(columns=MICRO_FEATURE_COLS, fill_value=0.0)
                .tail(self.seq_len)
                .to_numpy(dtype=np.float32)
            )
            if len(seq_raw) < self.seq_len:
                pad = np.repeat(seq_raw[:1], self.seq_len - len(seq_raw), axis=0)
                seq_raw = np.concatenate([pad, seq_raw], axis=0)
            seq_scaled = np.clip(self.scaler.transform(seq_raw), -8.0, 8.0).astype(np.float32)[None, :, :]
        else:
            seq_scaled = np.repeat(row_scaled[:, None, :], self.seq_len, axis=1)

        with torch.no_grad():
            logits = self.lstm_model(torch.from_numpy(seq_scaled))
            p_lstm = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        probs = LGBM_WEIGHT * p_lgb + LSTM_WEIGHT * p_lstm
        p_down, p_neu, p_up = float(probs[0]), float(probs[1]), float(probs[2])
        conf = max(p_down, p_neu, p_up)

        if conf < self.min_confidence:
            signal = "HOLD"
        elif p_up > p_down and p_up >= p_neu:
            signal = "BUY"
        elif p_down > p_up and p_down >= p_neu:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "prob_down": round(p_down, 4),
            "prob_neutral": round(p_neu, 4),
            "prob_up": round(p_up, 4),
            "confidence": round(conf, 4),
            "signal": signal,
            "micro_score": round(max(-1.0, min(1.0, p_up - p_down)), 4),
            "model_loaded": True,
        }


microstructure_agent = MicrostructureAgent()
