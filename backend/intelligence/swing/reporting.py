"""CPCV Multi-Path Validation, PSI Feature Drift Monitor, and Stock/Sector/Market Trade Attribution."""

from __future__ import annotations

import itertools
from typing import Any, Callable

import numpy as np
import pandas as pd

from backtesting.metrics import deflated_sharpe_ratio


def compute_psi(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    *,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between training & live distributions.

    Interpretation: PSI < 0.10 stable | 0.10..0.20 minor | 0.20..0.25 warning | >= 0.25 drift.
    """
    exp_a = np.asarray(expected, dtype=float)
    act_a = np.asarray(actual, dtype=float)
    exp_a = exp_a[np.isfinite(exp_a)]
    act_a = act_a[np.isfinite(act_a)]
    if len(exp_a) < 10 or len(act_a) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    breaks = np.unique(np.quantile(exp_a, quantiles))
    if len(breaks) < 3:
        return 0.0
    breaks[0] = -np.inf
    breaks[-1] = np.inf

    exp_counts, _ = np.histogram(exp_a, bins=breaks)
    act_counts, _ = np.histogram(act_a, bins=breaks)
    exp_pct = np.maximum(exp_counts / max(len(exp_a), 1), 1e-4)
    act_pct = np.maximum(act_counts / max(len(act_a), 1), 1e-4)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def evaluate_feature_drift(
    train_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    warn_threshold: float = 0.20,
    critical_threshold: float = 0.25,
) -> dict[str, Any]:
    """Audit PSI shift across every swing model feature + aggregate drift verdict."""
    psi_map: dict[str, float] = {}
    warned: list[str] = []
    drifted: list[str] = []
    for col in feature_cols:
        if col not in train_df.columns or col not in recent_df.columns:
            continue
        psi_val = compute_psi(train_df[col].to_numpy(float), recent_df[col].to_numpy(float))
        psi_map[col] = psi_val
        if psi_val >= critical_threshold:
            drifted.append(col)
        elif psi_val >= warn_threshold:
            warned.append(col)

    max_psi = max(psi_map.values(), default=0.0)
    mean_psi = round(float(np.mean(list(psi_map.values()))), 4) if psi_map else 0.0
    return {
        "drift_detected": len(drifted) >= 3 or max_psi >= 0.40,
        "max_psi": round(max_psi, 4),
        "mean_psi": mean_psi,
        "drifted_features": drifted,
        "warned_features": warned,
        "feature_psi": psi_map,
    }


def compute_trade_attribution(
    *,
    trade_return_pct: float,
    nifty_return_pct: float,
    sector_return_pct: float | None = None,
) -> dict[str, float]:
    """Decompose trade return into Market Beta + Sector Rotation + Stock Idiosyncratic Alpha."""
    mkt = float(nifty_return_pct)
    sec_tot = float(sector_return_pct) if sector_return_pct is not None else mkt
    sec_rel = sec_tot - mkt
    stock_alpha = float(trade_return_pct) - sec_tot
    return {
        "total_trade_return_pct": round(float(trade_return_pct), 3),
        "market_component_pct": round(mkt, 3),
        "sector_component_pct": round(sec_rel, 3),
        "stock_alpha_component_pct": round(stock_alpha, 3),
    }


def run_cpcv_validation(
    dev_panel: pd.DataFrame,
    *,
    feature_cols: list[str],
    target_column: str,
    fit_fn: Callable[[pd.DataFrame], Any],
    sim_fn: Callable[[pd.DataFrame], dict[str, Any]],
    n_blocks: int = 6,
    n_test_blocks: int = 2,
    purge_sessions: int = 17,
) -> dict[str, Any]:
    """Run Combinatorial Purged Cross-Validation (CPCV) over C(N, k) splits with purge boundaries."""
    dates = sorted(dev_panel["dt"].unique())
    if len(dates) < n_blocks * 30:
        return {"status": "skipped", "reason": "insufficient_dev_dates_for_cpcv", "paths": 0}

    blocks = [list(b) for b in np.array_split(dates, n_blocks)]
    combos = list(itertools.combinations(range(n_blocks), n_test_blocks))

    path_sharpes: list[float] = []
    path_returns_pct: list[float] = []
    path_ics: list[float] = []
    split_records: list[dict[str, Any]] = []

    for test_idx_tuple in combos:
        test_set = set()
        purge_set = set()
        for b_i in test_idx_tuple:
            b_dates = blocks[b_i]
            test_set.update(b_dates)
            s_pos = dates.index(b_dates[0])
            e_pos = dates.index(b_dates[-1])
            for p_i in range(max(0, s_pos - purge_sessions), min(len(dates), e_pos + purge_sessions + 1)):
                if dates[p_i] not in test_set:
                    purge_set.add(dates[p_i])

        train_dates = set(dates) - test_set - purge_set
        if len(train_dates) < 60:
            continue

        tr_df = dev_panel[dev_panel["dt"].isin(train_dates)]
        te_df = dev_panel[dev_panel["dt"].isin(test_set)].copy()
        model = fit_fn(tr_df)
        te_df["pred_15d"] = model.predict(te_df[feature_cols])
        sim = sim_fn(te_df)
        ic_series = te_df.groupby("dt").apply(lambda g: g["pred_15d"].rank().corr(g[target_column].rank()), include_groups=False)
        mean_ic = float(ic_series.dropna().mean()) if len(ic_series.dropna()) else 0.0

        sr = float(sim.get("sharpe_ratio") or 0.0)
        ret = float(sim.get("return_pct") or 0.0)
        path_sharpes.append(sr)
        path_returns_pct.append(ret)
        path_ics.append(mean_ic)
        split_records.append({
            "test_blocks": list(test_idx_tuple),
            "sharpe_ratio": round(sr, 3),
            "return_pct": round(ret, 2),
            "mean_ic": round(mean_ic, 4),
        })

    if not path_sharpes:
        return {"status": "empty", "paths": 0}

    pbo = round(float(np.mean(np.asarray(path_sharpes) <= 0.0)), 4)
    return {
        "status": "ok",
        "n_blocks": n_blocks,
        "n_test_blocks": n_test_blocks,
        "paths": len(split_records),
        "purge_sessions": purge_sessions,
        "median_path_sharpe": round(float(np.median(path_sharpes)), 3),
        "mean_path_sharpe": round(float(np.mean(path_sharpes)), 3),
        "p10_path_sharpe": round(float(np.percentile(path_sharpes, 10.0)), 3),
        "median_path_return_pct": round(float(np.median(path_returns_pct)), 2),
        "mean_path_ic": round(float(np.mean(path_ics)), 4),
        "probability_backtest_overfitting": pbo,
        "path_sharpes": path_sharpes,
    }
