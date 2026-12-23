"""Triple-Barrier Labeling & Meta-Label Target Construction (matches live stop/trail/horizon rules)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_triple_barrier_labels(
    panel: pd.DataFrame,
    *,
    horizon_sessions: int = 15,
    profit_take_pct: float = 8.0,
    stop_loss_pct: float = 7.5,
    trail_arm_pct: float = 5.5,
    trail_lock_pct: float = 2.2,
    slippage_bps: float = 5.0,
    est_cost_pct: float = 0.50,
) -> pd.DataFrame:
    """Compute realistic forward path labels under next-open entry, intraday/gap stops, trail, & PT.

    Adds columns:
      - `tb_ret_{h}d`: experienced gross return % across the barrier path
      - `tb_hit_{h}d`: +1 (profit barrier / positive exit), -1 (stop-out), 0 (horizon flat)
      - `tb_profitable_{h}d`: binary 1/0 target (`tb_ret - est_cost_pct > 0`) for Meta-Labeling
      - `relevance_{h}d`: per-date quintile rank integer `0..4` for LightGBM LambdaRank
    """
    h = max(1, int(horizon_sessions))
    slip = max(0.0, float(slippage_bps)) / 10_000.0
    out_frames: list[pd.DataFrame] = []

    for _, grp in panel.sort_values(["symbol", "dt"]).groupby("symbol", sort=False):
        g = grp.copy()
        n = len(g)
        o_arr = g["open"].to_numpy(float) if "open" in g.columns else g["close"].to_numpy(float)
        h_arr = g["high"].to_numpy(float) if "high" in g.columns else g["close"].to_numpy(float)
        l_arr = g["low"].to_numpy(float) if "low" in g.columns else g["close"].to_numpy(float)
        c_arr = g["close"].to_numpy(float)

        tb_rets = np.full(n, np.nan, dtype=float)
        tb_hits = np.full(n, 0, dtype=int)

        for i in range(n - h):
            entry_o = o_arr[i + 1] * (1.0 + slip)
            if entry_o <= 0 or not np.isfinite(entry_o):
                continue
            pt_px = entry_o * (1.0 + profit_take_pct / 100.0)
            sl_px = entry_o * (1.0 - stop_loss_pct / 100.0)
            lock_px = entry_o * (1.0 + trail_lock_pct / 100.0)
            trail_active = False
            peak_h = entry_o
            exit_px = c_arr[i + h] * (1.0 - slip)
            hit_label = 0

            for k in range(1, h + 1):
                idx = i + k
                ok, hk, lk, ck = o_arr[idx], h_arr[idx], l_arr[idx], c_arr[idx]
                if ok <= sl_px:
                    exit_px, hit_label = ok * (1.0 - slip), -1
                    break
                if trail_active and ok <= lock_px:
                    exit_px, hit_label = ok * (1.0 - slip), 1
                    break
                if ok >= pt_px:
                    exit_px, hit_label = ok * (1.0 - slip), 1
                    break
                if lk <= sl_px:
                    exit_px, hit_label = sl_px * (1.0 - slip), -1
                    break
                if hk >= pt_px:
                    exit_px, hit_label = pt_px * (1.0 - slip), 1
                    break
                if trail_active and lk <= lock_px:
                    exit_px, hit_label = lock_px * (1.0 - slip), 1
                    break
                peak_h = max(peak_h, hk)
                if (peak_h / entry_o - 1.0) * 100.0 >= trail_arm_pct:
                    trail_active = True
                    if ck <= lock_px:
                        exit_px = (o_arr[idx + 1] if k < h else ck) * (1.0 - slip)
                        hit_label = 1 if exit_px > entry_o else -1
                        break

            gross_pct = (exit_px / entry_o - 1.0) * 100.0
            tb_rets[i] = round(float(gross_pct), 4)
            if hit_label == 0:
                hit_label = 1 if gross_pct > est_cost_pct else (-1 if gross_pct < -0.5 else 0)
            tb_hits[i] = hit_label

        g[f"tb_ret_{h}d"] = tb_rets
        g[f"tb_hit_{h}d"] = tb_hits
        g[f"tb_profitable_{h}d"] = np.where(np.isfinite(tb_rets), (tb_rets > est_cost_pct).astype(float), np.nan)
        out_frames.append(g)

    labeled = pd.concat(out_frames, ignore_index=True).sort_values(["dt", "symbol"]).reset_index(drop=True)
    ret_col = f"tb_ret_{h}d"
    # Per-date integer relevance labels 0..4 (quintiles) for LightGBM LambdaRank
    ranks = labeled.groupby("dt")[ret_col].rank(pct=True)
    labeled[f"relevance_{h}d"] = np.clip(np.floor(ranks.fillna(0.5) * 5.0).astype(int), 0, 4)
    return labeled
