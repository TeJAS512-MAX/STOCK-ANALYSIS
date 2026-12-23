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
    """Resample the frozen candidate's chronological returns, never an independently refit proxy."""
    from intelligence.swing_alpha import SWING_REPORT_PATH, train_and_evaluate_swing_alpha

    if historical_data is not None:
        candidate = train_and_evaluate_swing_alpha(
            historical_data, initial_capital=initial_capital,
            holdout_start_date=holdout_start_date, save_artifacts=False,
        )
    elif SWING_REPORT_PATH.is_file():
        candidate = json.loads(SWING_REPORT_PATH.read_text(encoding="utf-8"))
    else:
        candidate = {}
    source = candidate.get("stress_inputs") or {}
    oos_period_pcts = source.get("full") or []
    holdout_period_pcts = source.get("holdout") or []
    if (not candidate.get("run_id") or not oos_period_pcts or not holdout_period_pcts
            or not np.isfinite(oos_period_pcts).all() or not np.isfinite(holdout_period_pcts).all()
            or oos_period_pcts[-len(holdout_period_pcts):] != holdout_period_pcts):
        return {"status": "unavailable", "stress_gate_passed": False, "reason": "Missing candidate returns"}
    config = candidate["model_configuration"]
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
        "run_id": candidate["run_id"],
        "model_sha256": candidate.get("model_sha256"),
        "data_through": candidate.get("data_through"),
        "initial_capital_inr": config["initial_capital_inr"],
        "allocation_pct": config["total_allocation_pct"],
        "ridge_alpha": config["ridge_alpha"],
        "rebalance_step_sessions": candidate["strategy_rules"]["rebalance_step_sessions"],
        "full_oos_1y_stress": full_stress,
        "blind_holdout_1y_stress": holdout_stress,
        "stress_gate_passed": bool(full_stress.get("stress_gate_passed") and holdout_stress.get("stress_gate_passed")),
    }
    if save_report and candidate.get("model_sha256"):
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
