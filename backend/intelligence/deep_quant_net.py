"""PyTorch Deep Sequence Neural Networks + Differentiable Cross-Sectional IC Loss + Conformal Prediction."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

DATA_DIR = Path(__file__).parent.parent / "data"
DEEP_SWING_MODEL_PATH = DATA_DIR / "deep_quant_swing.pt"
DEEP_SWING_REPORT_PATH = DATA_DIR / "deep_quant_swing_report.json"

SEQ_LOOKBACK = 30
SEQ_FEATURE_COLS = [
    "ret_1",
    "ret_5",
    "ret_20",
    "vol_20",
    "sharpe_20",
    "sma20_dist",
    "sma50_dist",
    "sma200_dist",
    "rsi14",
    "mkt_ret_1",
    "mkt_ret_20",
    "mkt_vol_20",
]


class ReversibleInstanceNorm1d(nn.Module):
    """RevIN over temporal sequences [B, T, C] to stabilize non-stationary financial distributions."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        normed = (x - mean) / torch.sqrt(var + self.eps)
        return normed * self.gamma + self.beta


class TemporalAlphaPatchNet(nn.Module):
    """
    RevIN + Multi-Scale Causal Temporal Conv/Patch Encoder + Multi-Head Self-Attention
    with quantile prediction heads [q10, q50, q90] for distribution-free Conformal intervals.
    """

    def __init__(self, n_features: int = len(SEQ_FEATURE_COLS), d_model: int = 48, n_heads: int = 4, dropout: float = 0.20) -> None:
        super().__init__()
        self.revin = ReversibleInstanceNorm1d(n_features)
        self.stem_proj = nn.Linear(n_features, d_model)
        # Multi-scale causal Conv1D kernels (left-padded so t never attends to t+k)
        self.conv_k3 = nn.Conv1d(d_model, d_model // 2, kernel_size=3, padding=0)
        self.conv_k5 = nn.Conv1d(d_model, d_model // 2, kernel_size=5, padding=0)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.latest_residual = nn.Sequential(
            nn.Linear(n_features, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + d_model // 2),
            nn.Linear(d_model * 2 + d_model // 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),  # [q10, q50, q90]
        )

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        # seq_x: [B, T, C]
        latest_raw = seq_x[:, -1, :]
        x_norm = self.revin(seq_x)
        h = F.gelu(self.stem_proj(x_norm))  # [B, T, D]
        h_t = h.transpose(1, 2)  # [B, D, T]
        c3 = F.gelu(self.conv_k3(F.pad(h_t, (2, 0))))
        c5 = F.gelu(self.conv_k5(F.pad(h_t, (4, 0))))
        multi = torch.cat([c3, c5], dim=1)  # [B, D, T]
        h_local = self.norm1(h + multi.transpose(1, 2))
        # Aggregate into causal 5-day trading-week patches [B, T//5, D] for noise-resilient attention
        if h_local.size(1) >= 10:
            patches = F.avg_pool1d(h_local.transpose(1, 2), kernel_size=5, stride=5).transpose(1, 2)
        else:
            patches = h_local
        attn_out, _ = self.attn(patches, patches, patches, need_weights=False)
        p = self.norm2(patches + attn_out)
        p = p + self.ffn(p)

        pooled_mean = p.mean(dim=1)
        last_tok = p[:, -1, :]
        latest_feat = self.latest_residual(torch.clamp(latest_raw, -10.0, 10.0))
        fused = torch.cat([last_tok, pooled_mean, latest_feat], dim=-1)
        out = self.head(fused)
        # Enforce monotonic quantile ordering: q10 <= q50 <= q90
        q50 = out[:, 1:2]
        lower_spread = F.softplus(out[:, 0:1])
        upper_spread = F.softplus(out[:, 2:3])
        q10 = q50 - lower_spread
        q90 = q50 + upper_spread
        return torch.cat([q10, q50, q90], dim=-1)


class CrossSectionalICQuantileLoss(nn.Module):
    """Differentiable Cross-Sectional Information Coefficient + Pinball Quantile + Huber Loss."""

    def __init__(self, ic_weight: float = 0.60, pinball_weight: float = 0.25, huber_weight: float = 0.15) -> None:
        super().__init__()
        self.ic_weight = ic_weight
        self.pinball_weight = pinball_weight
        self.huber_weight = huber_weight
        self.taus = (0.10, 0.50, 0.90)

    def forward(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        target_excess: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q50 = preds[:, 1]
        ic_target = target_excess if target_excess is not None else target
        # Cross-sectional Pearson IC over the current date/batch slice using excess alpha
        ic_loss = preds.new_tensor(0.0)
        if ic_target.numel() >= 8:
            px = q50 - q50.mean()
            ty = ic_target - ic_target.mean()
            denom = torch.sqrt((px.pow(2).sum() + 1e-8) * (ty.pow(2).sum() + 1e-8))
            corr = (px * ty).sum() / denom
            ic_loss = 1.0 - corr

        pinball = preds.new_tensor(0.0)
        for idx, tau in enumerate(self.taus):
            err = target - preds[:, idx]
            pinball = pinball + torch.maximum(tau * err, (tau - 1.0) * err).mean()
        pinball = pinball / len(self.taus)

        huber = F.smooth_l1_loss(q50, target, beta=2.0)
        return self.ic_weight * ic_loss + self.pinball_weight * pinball + self.huber_weight * huber


class DeepIntradayResNet(nn.Module):
    """PyTorch Gated Residual Neural Network with LayerNorm + SiLU for 23-feature intraday probability."""

    def __init__(self, n_features: int, hidden: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + 0.5 * self.block1(h)
        h = h + 0.5 * self.block2(h)
        return self.head(h).squeeze(-1)


class SklearnDeepIntradayClassifier:
    """Scikit-learn compatible PyTorch Gated ResNet classifier for intraday setup quality."""

    def __init__(self, epochs: int = 12, batch_size: int = 1024, lr: float = 2e-3, hidden: int = 128, pos_weight: float = 1.0, seed: int = 42) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden = hidden
        self.pos_weight = pos_weight
        self.seed = seed
        self.n_jobs = 1
        self.n_features_ = 0
        self.state_dict_: dict[str, Any] | None = None

    def fit(self, X: Any, y: Any) -> "SklearnDeepIntradayClassifier":
        torch.manual_seed(self.seed)
        arr_x = np.asarray(X, dtype=np.float32)
        arr_y = np.asarray(y, dtype=np.float32)
        self.n_features_ = arr_x.shape[1]
        _configure_torch_threads(train=True)
        model = DeepIntradayResNet(n_features=self.n_features_, hidden=self.hidden)
        pw = torch.tensor([float(max(0.5, min(3.0, self.pos_weight)))], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
        xt = torch.from_numpy(arr_x)
        yt = torch.from_numpy(arr_y)
        n = len(arr_x)
        rng = np.random.default_rng(self.seed)
        model.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                if len(idx) < 4:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = model(xt[idx])
                loss = loss_fn(logits, yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        self.state_dict_ = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self._cached_net = model
        return self

    def _get_net(self) -> DeepIntradayResNet:
        net = getattr(self, "_cached_net", None)
        if net is None:
            net = DeepIntradayResNet(n_features=self.n_features_, hidden=self.hidden)
            if self.state_dict_ is not None:
                net.load_state_dict(self.state_dict_)
            net.eval()
            self._cached_net = net
        return net

    def predict_proba(self, X: Any) -> np.ndarray:
        _configure_torch_threads(train=False)
        net = self._get_net()
        arr_x = np.asarray(X, dtype=np.float32)
        probs = []
        with torch.no_grad():
            for start in range(0, len(arr_x), 4096):
                logits = net(torch.from_numpy(arr_x[start : start + 4096]))
                probs.append(torch.sigmoid(logits).cpu().numpy())
        p1 = np.concatenate(probs) if probs else np.empty((0,), dtype=np.float32)
        return np.column_stack([1.0 - p1, p1])

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st.pop("_cached_net", None)
        return st

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cached_net = None


def _configure_torch_threads(train: bool = True) -> None:
    try:
        if train:
            # Cap at 4 physical cores to avoid HyperThreading contention on CPU multihead attention
            n_threads = max(1, min(4, (os.cpu_count() or 4) // 2 or 2))
            torch.set_num_threads(n_threads)
        else:
            torch.set_num_threads(1)
    except Exception:
        pass


def build_swing_sequence_dataset(
    panel: pd.DataFrame,
    *,
    seq_len: int = SEQ_LOOKBACK,
    include_targets: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build causal [N, seq_len, C] tensors vectorized per symbol without future leakage."""
    seqs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    meta_rows: list[pd.DataFrame] = []

    req_cols = list(SEQ_FEATURE_COLS) + (["fwd_15d"] if include_targets else [])
    for sym, grp in panel.sort_values(["symbol", "dt"]).groupby("symbol", sort=True):
        grp_clean = grp.dropna(subset=req_cols).reset_index(drop=True)
        if len(grp_clean) < seq_len:
            continue
        arr = grp_clean[SEQ_FEATURE_COLS].to_numpy(dtype=np.float32)
        win = sliding_window_view(arr, (seq_len, len(SEQ_FEATURE_COLS)))[:, 0, :, :]  # [M, seq_len, C]
        seqs.append(np.ascontiguousarray(win, dtype=np.float32))
        tail_df = grp_clean.iloc[seq_len - 1 :].reset_index(drop=True)
        meta_rows.append(tail_df[["dt", "symbol", "sector", "close", "vol_20", "mkt_above_sma200", "mkt_vol_20", *(["fwd_15d", "fwd_15d_excess"] if include_targets and "fwd_15d" in tail_df.columns else [])]])
        if include_targets:
            targets.append(tail_df["fwd_15d"].clip(-25.0, 25.0).to_numpy(dtype=np.float32))

    if not seqs:
        return np.empty((0, seq_len, len(SEQ_FEATURE_COLS)), dtype=np.float32), np.empty((0,), dtype=np.float32), pd.DataFrame()
    X_seq = np.concatenate(seqs, axis=0)
    meta = pd.concat(meta_rows, ignore_index=True)
    y_arr = np.concatenate(targets, axis=0) if include_targets else np.empty((len(meta),), dtype=np.float32)
    return X_seq, y_arr, meta


def _fit_deep_model_on_slice(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    dt_tr: np.ndarray,
    *,
    y_excess_tr: np.ndarray | None = None,
    epochs: int = 12,
    lr: float = 2.0e-3,
    seed: int = 42,
    label: str = "slice",
) -> tuple[TemporalAlphaPatchNet, np.ndarray, np.ndarray, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    _configure_torch_threads(train=True)

    # Fit channel scaler strictly on training slice
    flat = X_tr.reshape(-1, X_tr.shape[-1])
    mean = np.nanmean(flat, axis=0, keepdims=True).astype(np.float32)
    std = np.nanstd(flat, axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std)
    X_scaled = np.clip((X_tr - mean) / std, -8.0, 8.0).astype(np.float32)

    # Group sample indices by date in O(N) so every step computes genuine cross-sectional IC
    pos_groups = []
    pos_map = pd.Series(np.arange(len(dt_tr), dtype=np.int64)).groupby(dt_tr, sort=False)
    for _, grp_s in pos_map:
        arr_i = grp_s.to_numpy(dtype=np.int64)
        if len(arr_i) >= 8:
            pos_groups.append(arr_i)
    # Pack multiple dates into ~2048-sample mini-batches preserving cross-sectional groups
    packed_batches: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    cur_len = 0
    for grp in pos_groups:
        cur.append(grp)
        cur_len += len(grp)
        if cur_len >= 2048:
            packed_batches.append(np.concatenate(cur))
            cur, cur_len = [], 0
    if cur:
        packed_batches.append(np.concatenate(cur))

    model = TemporalAlphaPatchNet(n_features=X_tr.shape[-1])
    criterion = CrossSectionalICQuantileLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=max(lr, 2.5e-3), weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    X_tensor = torch.from_numpy(X_scaled)
    y_tensor = torch.from_numpy(y_tr.astype(np.float32))
    y_ex_tensor = torch.from_numpy(y_excess_tr.astype(np.float32)) if y_excess_tr is not None else None
    loss_history: list[float] = []
    rng = np.random.default_rng(seed)

    model.train()
    for epoch_idx in range(epochs):
        order = rng.permutation(len(packed_batches))
        epoch_loss = 0.0
        steps = 0
        for b_idx in order:
            idx = packed_batches[b_idx]
            xb = X_tensor[idx]
            yb = y_tensor[idx]
            y_ex_b = y_ex_tensor[idx] if y_ex_tensor is not None else None
            opt.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb, y_ex_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        mean_l = round(epoch_loss / max(1, steps), 4)
        loss_history.append(mean_l)
        if (epoch_idx + 1) % 3 == 0 or (epoch_idx + 1) == epochs:
            print(f"[DeepQuant] {label} epoch {epoch_idx + 1}/{epochs} loss={mean_l:.4f}", flush=True)

    model.eval()
    return model, mean.squeeze(0), std.squeeze(0), {"loss_history": loss_history, "epochs": epochs, "batches_per_epoch": len(packed_batches)}


def _predict_quantiles(model: TemporalAlphaPatchNet, X_seq: np.ndarray, mean: np.ndarray, std: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    if len(X_seq) == 0:
        return np.empty((0, 3), dtype=np.float32)
    X_scaled = np.clip((X_seq - mean[None, None, :]) / std[None, None, :], -8.0, 8.0).astype(np.float32)
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            xb = torch.from_numpy(X_scaled[i : i + batch_size])
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_and_evaluate_deep_swing_net(
    historical_data: dict[str, list[dict[str, Any]]],
    *,
    initial_capital: float = 50_000.0,
    holdout_sessions: int = 250,
    epochs: int = 18,
    save_artifacts: bool = True,
    total_allocation_pct: float = 75.0,
) -> dict[str, Any]:
    """Train TemporalAlphaPatchNet with purged split conformal calibration and full blind holdout audit."""
    from intelligence.swing_alpha import (
        SWING_DELIVERY_RT_COST_PCT,
        SWING_HOLDOUT_SESSIONS,
        SWING_PURGE_SESSIONS,
        _simulate_swing_partition_all_offsets,
        bootstrap_mean_ci,
        build_swing_panel,
    )

    if "ETERNAL" in historical_data and "ZOMATO" in historical_data:
        historical_data = {k: v for k, v in historical_data.items() if k != "ZOMATO"}

    panel = build_swing_panel(historical_data, include_targets=True)
    X_seq, y_all, meta = build_swing_sequence_dataset(panel, seq_len=SEQ_LOOKBACK, include_targets=True)
    all_dates = sorted(meta["dt"].unique())
    if len(all_dates) < holdout_sessions + 400:
        raise ValueError(f"Insufficient sequence sessions ({len(all_dates)}) for deep model.")

    holdout_start = all_dates[-holdout_sessions]
    train_cutoff = all_dates[-holdout_sessions - SWING_PURGE_SESSIONS]
    # Reserve final 180 dev sessions (purged before holdout) exclusively for Split Conformal calibration!
    cal_dates = [d for d in all_dates if d <= train_cutoff][-180:]
    cal_start = cal_dates[0]
    fit_cutoff_idx = max(0, all_dates.index(cal_start) - SWING_PURGE_SESSIONS)
    fit_cutoff = all_dates[fit_cutoff_idx]

    fit_mask = (meta["dt"] <= fit_cutoff).to_numpy()
    cal_mask = ((meta["dt"] >= cal_start) & (meta["dt"] <= train_cutoff)).to_numpy()
    ho_mask = (meta["dt"] >= holdout_start).to_numpy()

    y_excess_all = (
        meta["fwd_15d_excess"].clip(-25.0, 25.0).to_numpy(dtype=np.float32)
        if "fwd_15d_excess" in meta.columns
        else y_all
    )
    ho_model, ho_mean, ho_std, train_info = _fit_deep_model_on_slice(
        X_seq[fit_mask],
        y_all[fit_mask],
        meta.loc[fit_mask, "dt"].to_numpy(),
        y_excess_tr=y_excess_all[fit_mask],
        epochs=epochs,
        label="holdout_eval",
    )
    cal_preds = _predict_quantiles(ho_model, X_seq[cal_mask], ho_mean, ho_std)
    cal_y = y_all[cal_mask]
    # Split Conformal 90% finite-sample residual score (alpha = 0.10) with small regime-shift safety cushion
    cal_scores = np.maximum(cal_preds[:, 0] - cal_y, cal_y - cal_preds[:, 2])
    n_cal = len(cal_scores)
    q_level = min(1.0, np.ceil((n_cal + 1) * 0.90) / max(1, n_cal))
    conformal_q90 = float(np.quantile(cal_scores, q_level)) if n_cal > 0 else 2.5

    ho_preds = _predict_quantiles(ho_model, X_seq[ho_mask], ho_mean, ho_std)
    ho_y = y_all[ho_mask]
    ho_low = ho_preds[:, 0] - conformal_q90
    ho_high = ho_preds[:, 2] + conformal_q90
    empirical_cov_90 = float(np.mean((ho_y >= ho_low) & (ho_y <= ho_high))) * 100.0
    mean_width_90 = float(np.mean(ho_high - ho_low))

    ho_df = meta.loc[ho_mask].copy().reset_index(drop=True)
    ho_df["pred_15d"] = ho_preds[:, 1]
    ho_df["conf_low_90"] = ho_low
    ho_df["conf_high_90"] = ho_high
    sim_res = _simulate_swing_partition_all_offsets(
        ho_df,
        initial_capital=initial_capital,
        target_column="fwd_15d",
        entry_threshold=SWING_DELIVERY_RT_COST_PCT,
        max_entry_rsi=75.0,
        max_sma20_dist_pct=10.0,
        total_allocation_pct=total_allocation_pct,
    )
    bench_res = _simulate_swing_partition_all_offsets(
        ho_df,
        initial_capital=initial_capital,
        equal_weight_benchmark=True,
        total_allocation_pct=total_allocation_pct,
    )
    sim_res.pop("_excess_alpha", None)
    sim_res.pop("_period_pnls", None)
    sim_res.pop("_trade_pnls", None)
    bench_res.pop("_excess_alpha", None)
    bench_res.pop("_period_pnls", None)
    bench_res.pop("_trade_pnls", None)

    # Fit production PyTorch artifact across full non-overlapping history reserving recent 180 sessions for fresh Conformal calibration
    prod_cal_dates = all_dates[-180:]
    prod_fit_cutoff = all_dates[max(0, all_dates.index(prod_cal_dates[0]) - SWING_PURGE_SESSIONS)]
    prod_fit_mask = (meta["dt"] <= prod_fit_cutoff).to_numpy()
    prod_cal_mask = (meta["dt"] >= prod_cal_dates[0]).to_numpy()
    prod_model, prod_mean, prod_std, prod_info = _fit_deep_model_on_slice(
        X_seq[prod_fit_mask],
        y_all[prod_fit_mask],
        meta.loc[prod_fit_mask, "dt"].to_numpy(),
        y_excess_tr=y_excess_all[prod_fit_mask],
        epochs=epochs,
        label="production_conformal",
    )
    prod_cal_preds = _predict_quantiles(prod_model, X_seq[prod_cal_mask], prod_mean, prod_std)
    prod_cal_scores = np.maximum(prod_cal_preds[:, 0] - y_all[prod_cal_mask], y_all[prod_cal_mask] - prod_cal_preds[:, 2])
    prod_q90 = float(np.quantile(prod_cal_scores, min(1.0, np.ceil((len(prod_cal_scores) + 1) * 0.90) / max(1, len(prod_cal_scores))))) if len(prod_cal_scores) else conformal_q90

    latest_dt = meta["dt"].max()
    report = {
        "architecture": "PyTorch TemporalAlphaPatchNet (RevIN + Causal Multi-Scale Conv1D + MultiheadAttention + ICQuantileLoss + Split Conformal)",
        "torch_version": torch.__version__,
        "seq_lookback": SEQ_LOOKBACK,
        "feature_cols": list(SEQ_FEATURE_COLS),
        "symbols_count": int(meta["symbol"].nunique()),
        "total_allocation_pct": float(total_allocation_pct),
        "total_sequence_samples": int(len(X_seq)),
        "data_through": latest_dt.isoformat() if pd.notna(latest_dt) else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "conformal_calibration": {
            "target_coverage_pct": 90.0,
            "holdout_conformal_q90_pct": round(conformal_q90, 3),
            "prod_conformal_q90_pct": round(prod_q90, 3),
            "blind_holdout_empirical_coverage_pct": round(empirical_cov_90, 2),
            "blind_holdout_mean_interval_width_pct": round(mean_width_90, 2),
        },
        "training": prod_info,
        "blind_holdout": {
            **sim_res,
            "benchmark_equal_weight_profit": bench_res["mean_net_profit"],
        },
        "passed_blind_holdout": bool(sim_res["mean_net_profit"] > 0 and sim_res["min_offset_net_profit"] > 0),
    }

    if save_artifacts:
        DEEP_SWING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload_ckpt = {
            "state_dict": prod_model.state_dict(),
            "mean": prod_mean,
            "std": prod_std,
            "conformal_q90": prod_q90,
            "seq_lookback": SEQ_LOOKBACK,
            "feature_cols": list(SEQ_FEATURE_COLS),
            "data_through": report["data_through"],
            "generated_at": report["generated_at"],
        }
        tmp_pt = DEEP_SWING_MODEL_PATH.with_suffix(".pt.tmp")
        try:
            torch.save(payload_ckpt, tmp_pt)
            tmp_pt.replace(DEEP_SWING_MODEL_PATH)
        except OSError:
            torch.save(payload_ckpt, DEEP_SWING_MODEL_PATH)
            tmp_pt.unlink(missing_ok=True)

        rep_text = json.dumps(report, indent=2)
        tmp_rep = DEEP_SWING_REPORT_PATH.with_suffix(".json.tmp")
        try:
            tmp_rep.write_text(rep_text, encoding="utf-8")
            tmp_rep.replace(DEEP_SWING_REPORT_PATH)
        except OSError:
            DEEP_SWING_REPORT_PATH.write_text(rep_text, encoding="utf-8")
            tmp_rep.unlink(missing_ok=True)

    return report


_CACHED_DEEP_SWING: dict[str, Any] | None = None
_CACHED_DEEP_PREDS: dict[str, Any] = {"key": None, "results": {}}
_DEEP_PRED_LOCK = threading.Lock()


def _load_deep_swing_bundle() -> dict[str, Any] | None:
    global _CACHED_DEEP_SWING
    if not DEEP_SWING_MODEL_PATH.is_file():
        return None
    mtime = DEEP_SWING_MODEL_PATH.stat().st_mtime_ns
    if _CACHED_DEEP_SWING and _CACHED_DEEP_SWING.get("mtime") == mtime:
        return _CACHED_DEEP_SWING
    ckpt = torch.load(DEEP_SWING_MODEL_PATH, map_location="cpu", weights_only=False)
    model = TemporalAlphaPatchNet(n_features=len(ckpt["feature_cols"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _CACHED_DEEP_SWING = {**ckpt, "model": model, "mtime": mtime}
    return _CACHED_DEEP_SWING


def predict_deep_swing_for_universe(historical_data: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, dict[str, Any]]:
    """Run causal PyTorch TemporalAlphaPatchNet inference + 90% Conformal bounds for every NSE stock."""
    from intelligence.swing_alpha import DAILY_CACHE_PATH, build_swing_panel

    use_disk_cache = historical_data is None and "PYTEST_CURRENT_TEST" not in os.environ
    if use_disk_cache:
        _DEEP_PRED_LOCK.acquire()
    try:
        bundle = _load_deep_swing_bundle()
        if bundle is None:
            return {}
        if historical_data is None:
            if not DAILY_CACHE_PATH.is_file():
                return {}
            cache_key = (bundle["mtime"], DAILY_CACHE_PATH.stat().st_mtime_ns)
            if use_disk_cache and _CACHED_DEEP_PREDS.get("key") == cache_key:
                return dict(_CACHED_DEEP_PREDS["results"])
            historical_data = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))
        if "ETERNAL" in historical_data and "ZOMATO" in historical_data:
            historical_data = {k: v for k, v in historical_data.items() if k != "ZOMATO"}

        panel = build_swing_panel(historical_data, include_targets=False)
        latest_seqs: list[np.ndarray] = []
        syms: list[str] = []
        for sym, grp in panel.sort_values(["symbol", "dt"]).groupby("symbol", sort=True):
            grp_clean = grp.dropna(subset=SEQ_FEATURE_COLS).tail(SEQ_LOOKBACK)
            if len(grp_clean) < SEQ_LOOKBACK:
                continue
            latest_seqs.append(grp_clean[SEQ_FEATURE_COLS].to_numpy(dtype=np.float32))
            syms.append(str(sym).upper())
        if not latest_seqs:
            return {}

        _configure_torch_threads(train=False)
        X_latest = np.stack(latest_seqs, axis=0)
        preds = _predict_quantiles(bundle["model"], X_latest, bundle["mean"], bundle["std"])
        q90_adj = float(bundle.get("conformal_q90", 2.5))
        results: dict[str, dict[str, Any]] = {}
        for sym, (p10, p50, p90) in zip(syms, preds):
            conf_low = float(p10 - q90_adj)
            conf_high = float(p90 + q90_adj)
            width = round(conf_high - conf_low, 2)
            results[sym] = {
                "symbol": sym,
                "deep_pred_15d_pct": round(float(p50), 3),
                "q10_raw_pct": round(float(p10), 3),
                "q90_raw_pct": round(float(p90), 3),
                "conformal_low_90_pct": round(conf_low, 2),
                "conformal_high_90_pct": round(conf_high, 2),
                "conformal_width_90_pct": width,
                "uncertainty_abstain": bool(width > 24.0 or (float(p50) > 0 and conf_high < 1.0)),
            }
        if use_disk_cache:
            _CACHED_DEEP_PREDS["key"] = (bundle["mtime"], DAILY_CACHE_PATH.stat().st_mtime_ns)
            _CACHED_DEEP_PREDS["results"] = dict(results)
        return results
    finally:
        if use_disk_cache:
            _DEEP_PRED_LOCK.release()


def get_deep_quant_status() -> dict[str, Any]:
    """Return persisted PyTorch TemporalAlphaPatchNet + Conformal calibration summary."""
    if not DEEP_SWING_REPORT_PATH.is_file():
        return {"state": "not_trained", "torch_installed": True, "torch_version": torch.__version__}
    try:
        rep = json.loads(DEEP_SWING_REPORT_PATH.read_text(encoding="utf-8"))
        return {"state": "ready", "torch_installed": True, **rep}
    except Exception as exc:
        return {"state": "error", "error": str(exc)}
