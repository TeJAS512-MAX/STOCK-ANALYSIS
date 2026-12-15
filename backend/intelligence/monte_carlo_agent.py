"""
intelligence/monte_carlo_agent.py — Vectorized Block Monte Carlo Drawdown & Tail-Risk Stress Agent.

Evaluates strategy robustness using circular block bootstrap over empirical OOS
period returns (10,000 simulated equity paths), measuring P(MaxDD > 20%), CVaR(95%),
and rejecting strategies whose >20% drawdown failure probability exceeds 30%.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MONTE_CARLO_REPORT_PATH = DATA_DIR / "monte_carlo_stress_report.json"


def run_block_monte_carlo(
    period_returns_pct: list[float] | np.ndarray,
    *,
    n_simulations: int = 10_000,
    horizon_periods: int | None = None,
    block_size: int = 3,
    drawdown_limit_pct: float = 20.0,
    max_fail_rate_pct: float = 30.0,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Run vectorized circular block-bootstrap Monte Carlo over OOS periodic returns (%).

    Returns drawdown/tail quantiles and sets `status='REJECTED'` if P(MaxDD > 20%) > 30%.
    """
    arr = np.asarray(period_returns_pct, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return {
            "status": "REJECTED",
            "stress_gate_passed": False,
            "reason": "Insufficient return observations for Monte Carlo stress test.",
            "observations": int(len(arr)),
            "n_simulations": 0,
        }

    n_obs = len(arr)
    steps = max(10, int(horizon_periods or min(n_obs, 52)))
    blk = max(1, min(int(block_size), n_obs))
    n_sims = max(100, int(n_simulations))
    n_blocks = int(np.ceil(steps / blk))

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_obs, size=(n_sims, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n_obs
    sim_rets_pct = idx.reshape(n_sims, n_blocks * blk)[:, :steps]
    sim_rets = arr[sim_rets_pct] / 100.0

    # Compound equity trajectories starting at 1.0
    equity_paths = np.cumprod(np.clip(1.0 + sim_rets, 0.05, 10.0), axis=1)
    equity_with_init = np.concatenate([np.ones((n_sims, 1), dtype=float), equity_paths], axis=1)
    running_peaks = np.maximum.accumulate(equity_with_init, axis=1)
    drawdowns_pct = ((running_peaks - equity_with_init) / np.maximum(running_peaks, 1e-12)) * 100.0
    max_dd_per_sim = drawdowns_pct.max(axis=1)

    terminal_ret_pct = (equity_paths[:, -1] - 1.0) * 100.0
    fail_rate_pct = float(np.mean(max_dd_per_sim > float(drawdown_limit_pct)) * 100.0)
    median_ret_pct = float(np.median(terminal_ret_pct))

    var_95 = float(np.percentile(arr, 5.0))
    tail = arr[arr <= var_95]
    cvar_95 = float(np.mean(tail)) if len(tail) else var_95

    passed = bool(fail_rate_pct <= float(max_fail_rate_pct) and median_ret_pct > 0.0)
    return {
        "status": "APPROVED" if passed else "REJECTED",
        "stress_gate_passed": passed,
        "observations": int(n_obs),
        "horizon_periods": int(steps),
        "block_size": int(blk),
        "n_simulations": int(n_sims),
        "drawdown_limit_pct": float(drawdown_limit_pct),
        "max_allowed_fail_rate_pct": float(max_fail_rate_pct),
        "fail_rate_pct": round(fail_rate_pct, 2),
        "median_max_drawdown_pct": round(float(np.median(max_dd_per_sim)), 2),
        "p95_max_drawdown_pct": round(float(np.percentile(max_dd_per_sim, 95.0)), 2),
        "worst_sim_max_drawdown_pct": round(float(np.max(max_dd_per_sim)), 2),
        "median_terminal_return_pct": round(median_ret_pct, 2),
        "p05_terminal_return_pct": round(float(np.percentile(terminal_ret_pct, 5.0)), 2),
        "p95_terminal_return_pct": round(float(np.percentile(terminal_ret_pct, 95.0)), 2),
        "prob_profitable_horizon_pct": round(float(np.mean(terminal_ret_pct > 0.0) * 100.0), 2),
        "var_95_period_pct": round(var_95, 3),
        "cvar_95_period_pct": round(cvar_95, 3),
    }


def evaluate_live_swing_stress(
    *,
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    n_simulations: int = 10_000,
    initial_capital: float = 50_000.0,
    holdout_start_date: str | None = "2026-01-01",
    save_report: bool = True,
) -> dict[str, Any]:
    """Compute non-overlapping chronological Offset-0 OOS returns for Swing 15d and run 10k block Monte Carlo."""
    from backtesting.historical_constituents import (
        NIFTY50_CONSTITUENT_WINDOWS,
        fetch_missing_pit_constituents,
        is_pit_constituent,
    )
    from core.config import get_settings
    from intelligence.swing_alpha import (
        DAILY_CACHE_PATH,
        SWING_FEATURE_COLUMNS,
        SWING_HOLDOUT_SESSIONS,
        SWING_MIN_EDGE_BUFFER_PCT,
        SWING_PRODUCTION_ALLOCATION_PCT,
        SWING_PURGE_SESSIONS,
        SWING_REBALANCE_STEP,
        SWING_RIDGE_ALPHA,
        _fit_swing_model,
        _simulate_swing_portfolio_chronological,
        build_swing_panel,
    )
    import pandas as pd

    if historical_data is None:
        if not DAILY_CACHE_PATH.is_file():
            return {"status": "unavailable", "reason": f"Missing {DAILY_CACHE_PATH}"}
        historical_data = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))

    eval_syms = {s.upper() for s in historical_data if s.upper() != "NIFTY50"}
    apply_pit = len(eval_syms & set(NIFTY50_CONSTITUENT_WINDOWS)) >= 15
    if apply_pit:
        historical_data, _ = fetch_missing_pit_constituents(historical_data, allow_network=False)

    panel = build_swing_panel(historical_data, include_targets=True)
    clean = panel.dropna(subset=[*SWING_FEATURE_COLUMNS, "fwd_15d"]).copy()
    if apply_pit and not clean.empty:
        clean = clean.loc[[is_pit_constituent(s, d) for s, d in zip(clean["symbol"], clean["dt"])]].copy()

    all_dates = sorted(clean["dt"].unique())
    use_cal_lock = False
    if holdout_start_date and all_dates:
        lock_ts = pd.Timestamp(holdout_start_date)
        sample_tz = getattr(pd.Timestamp(all_dates[0]), "tzinfo", None)
        if sample_tz is not None and lock_ts.tzinfo is None:
            lock_ts = lock_ts.tz_localize(sample_tz)
        elif sample_tz is None and lock_ts.tzinfo is not None:
            lock_ts = lock_ts.tz_localize(None)
        if sum(1 for d in all_dates if d >= lock_ts) >= 40 and sum(1 for d in all_dates if d < lock_ts) >= 400:
            use_cal_lock = True

    if use_cal_lock:
        dev_dates = [d for d in all_dates if d < lock_ts]
        holdout_start = [d for d in all_dates if d >= lock_ts][0]
        holdout_cut = dev_dates[-min(len(dev_dates), SWING_PURGE_SESSIONS)]
    else:
        holdout_start = all_dates[-SWING_HOLDOUT_SESSIONS]
        holdout_cut = all_dates[-SWING_HOLDOUT_SESSIONS - SWING_PURGE_SESSIONS]
        dev_dates = all_dates[:-SWING_HOLDOUT_SESSIONS]

    usable_dev = [d for d in dev_dates if d >= dev_dates[min(500, max(0, len(dev_dates) - 200))]]
    fold_buckets = np.array_split(usable_dev, 5)
    stcg_rate = float(getattr(get_settings(), "stcg_tax_rate_pct", 20.0))

    oos_period_pcts: list[float] = []
    dev_period_pcts: list[float] = []
    holdout_period_pcts: list[float] = []

    def _collect_period_pcts(scored_df) -> list[float]:
        # Strictly single chronological Offset-0 period returns (never 5x offset pooling)
        sim = _simulate_swing_portfolio_chronological(
            scored_df,
            initial_capital=initial_capital,
            target_column="fwd_15d",
            entry_buffer_pct=SWING_MIN_EDGE_BUFFER_PCT,
            inverse_volatility=True,
            total_allocation_pct=SWING_PRODUCTION_ALLOCATION_PCT,
            rebalance_offset=0,
            stcg_tax_rate_pct=stcg_rate,
        )
        return [round(float(p) / max(float(initial_capital), 1.0) * 100.0, 4) for p in sim.get("period_pnls", [])]

    for bucket in fold_buckets:
        if len(bucket) == 0:
            continue
        oos_s, oos_e = bucket[0], bucket[-1]
        cut_idx = max(0, dev_dates.index(oos_s) - SWING_PURGE_SESSIONS)
        model = _fit_swing_model(clean[clean["dt"] <= dev_dates[cut_idx]], "fwd_15d", SWING_RIDGE_ALPHA, True, model_family="gpu_ensemble")
        oos_df = clean[(clean["dt"] >= oos_s) & (clean["dt"] <= oos_e)].copy()
        oos_df["pred_15d"] = model.predict(oos_df[SWING_FEATURE_COLUMNS])
        pcts = _collect_period_pcts(oos_df)
        dev_period_pcts.extend(pcts)
        oos_period_pcts.extend(pcts)

    ho_model = _fit_swing_model(clean[clean["dt"] <= holdout_cut], "fwd_15d", SWING_RIDGE_ALPHA, True, model_family="gpu_ensemble")
    ho_df = clean[clean["dt"] >= holdout_start].copy()
    ho_df["pred_15d"] = ho_model.predict(ho_df[SWING_FEATURE_COLUMNS])
    ho_pcts = _collect_period_pcts(ho_df)
    holdout_period_pcts.extend(ho_pcts)
    oos_period_pcts.extend(ho_pcts)

    full_stress = run_block_monte_carlo(
        oos_period_pcts,
        n_simulations=n_simulations,
        horizon_periods=50,
        block_size=3,
    )
    holdout_stress = run_block_monte_carlo(
        holdout_period_pcts,
        n_simulations=n_simulations,
        horizon_periods=50,
        block_size=3,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy": "swing_15d_cnc_delivery",
        "single_chronological_offset": True,
        "initial_capital_inr": float(initial_capital),
        "allocation_pct": SWING_PRODUCTION_ALLOCATION_PCT,
        "ridge_alpha": SWING_RIDGE_ALPHA,
        "rebalance_step_sessions": SWING_REBALANCE_STEP,
        "full_oos_1y_stress": full_stress,
        "blind_holdout_1y_stress": holdout_stress,
        "stress_gate_passed": bool(full_stress.get("stress_gate_passed") and holdout_stress.get("stress_gate_passed")),
    }
    if save_report:
        MONTE_CARLO_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MONTE_CARLO_REPORT_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(MONTE_CARLO_REPORT_PATH)
    return report


def get_cached_stress_report() -> dict[str, Any]:
    """Return latest saved Monte Carlo stress audit from disk."""
    if not MONTE_CARLO_REPORT_PATH.is_file():
        return {"status": "not_evaluated", "stress_gate_passed": False}
    try:
        return json.loads(MONTE_CARLO_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "error", "reason": str(exc), "stress_gate_passed": False}
