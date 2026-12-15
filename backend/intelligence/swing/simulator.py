"""Correlation-Aware HRP Sizing, Turnover Control, Volatility Targeting & Cash/ETF Fallback."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub_cov = cov[np.ix_(items, items)]
    diag = np.maximum(np.diag(sub_cov), 1e-8)
    ivp = (1.0 / diag)
    ivp /= ivp.sum()
    return float(ivp @ sub_cov @ ivp)


def compute_hrp_weights(
    returns_window: pd.DataFrame | None,
    symbols: list[str],
    base_vols: np.ndarray | list[float],
    *,
    max_single_weight: float = 0.35,
) -> np.ndarray:
    """Compute Lopez de Prado Hierarchical Risk Parity weights so correlated stocks share risk budgets."""
    n = len(symbols)
    if n <= 0:
        return np.empty(0, dtype=float)
    vols = np.maximum(np.asarray(base_vols, dtype=float), 0.25)
    inv_v = (1.0 / vols)
    inv_v /= inv_v.sum()

    if n < 3 or returns_window is None or returns_window.empty:
        return inv_v

    cols = [s for s in symbols if s in returns_window.columns]
    if len(cols) < 3:
        return inv_v

    sub = returns_window[cols].dropna(how="all")
    if len(sub) < 15:
        return inv_v

    sub = sub.fillna(0.0)
    cov_df = sub.cov()
    corr_df = sub.corr().fillna(0.0)
    cov = cov_df.to_numpy(dtype=float)
    corr = np.clip(corr_df.to_numpy(dtype=float), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    cov = np.nan_to_num(cov, nan=0.0)
    for i in range(len(cols)):
        if cov[i, i] <= 1e-10:
            cov[i, i] = (vols[symbols.index(cols[i])] / 100.0) ** 2

    try:
        dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)
        link = linkage(condensed, method="single")
        sort_ix = leaves_list(link).tolist()

        weights = np.ones(len(cols), dtype=float)
        clusters: list[list[int]] = [sort_ix]
        while clusters:
            next_clusters: list[list[int]] = []
            for cl in clusters:
                if len(cl) <= 1:
                    continue
                split = len(cl) // 2
                left, right = cl[:split], cl[split:]
                v_l = _cluster_variance(cov, left)
                v_r = _cluster_variance(cov, right)
                alpha = 1.0 - v_l / max(v_l + v_r, 1e-12)
                weights[left] *= alpha
                weights[right] *= (1.0 - alpha)
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)
            clusters = next_clusters

        weights = weights / max(float(weights.sum()), 1e-12)
        if max_single_weight < 1.0 and n * max_single_weight >= 1.0:
            weights = np.minimum(weights, max_single_weight)
            weights /= max(float(weights.sum()), 1e-12)

        # Align back to full requested `symbols` list
        out = np.zeros(n, dtype=float)
        w_map = {col: float(w) for col, w in zip(cols, weights)}
        for idx, sym in enumerate(symbols):
            out[idx] = w_map.get(sym, float(inv_v[idx]))
        out /= max(float(out.sum()), 1e-12)
        return out
    except Exception:
        return inv_v
