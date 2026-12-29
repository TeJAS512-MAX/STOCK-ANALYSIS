"""Versioned Swing Alpha Experiment Configuration & Run Logger (MLflow + local JSONL)."""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXPERIMENT_LOG_PATH = DATA_DIR / "experiments_log.jsonl"


@dataclass(frozen=True)
class SwingExperimentConfig:
    """Single versioned config controlling research training, labels, risk, and execution."""

    schema_version: int = 9
    horizon_sessions: int = 15
    rebalance_step: int = 5
    max_positions: int = 10
    max_per_sector: int = 3
    max_position_pct: float = 12.0
    total_allocation_pct: float = 50.0
    production_allocation_pct: float = 50.0
    ridge_alpha_default: float = 500.0
    entry_edge_buffer_pct: float = 0.25
    turnover_hysteresis_pct: float = 0.0
    hard_stop_pct: float = 7.5
    trail_arm_pct: float = 5.5
    trail_lock_pct: float = 2.2
    entry_min_gap_pct: float = -4.0
    entry_max_gap_pct: float = 2.0
    triple_barrier_tp_pct: float = 8.0
    triple_barrier_sl_pct: float = 7.5
    target_ann_vol_pct: float = 16.0
    extreme_vol_threshold_pct: float = 30.0
    drawdown_half_pct: float = 8.0
    drawdown_halt_pct: float = 12.0
    regime_throttling: bool = False
    sizing_mode: Literal["hrp", "inverse_vol", "equal"] = "equal"
    fallback_mode: Literal["nifty_etf", "cash"] = "cash"
    conformal_abstain_width_pct: float = 22.0
    meta_label_min_prob: float = 0.50
    earnings_blackout_sessions: int = 3
    max_promoter_pledge_pct: float = 15.0
    # Earlier market data was already examined during strategy development.
    holdout_start_date: str | None = "2026-12-24"
    stcg_tax_rate_pct: float = 20.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_SWING_CFG = SwingExperimentConfig()
PRODUCTION_SWING_CFG = SwingExperimentConfig(
    rebalance_step=15,
    max_positions=5,
    max_per_sector=2,
    max_position_pct=20.0,
    total_allocation_pct=90.0,
    production_allocation_pct=90.0,
    target_ann_vol_pct=20.0,
    extreme_vol_threshold_pct=30.0,
    drawdown_half_pct=8.0,
    drawdown_halt_pct=12.0,
    hard_stop_pct=12.0,
    trail_arm_pct=6.5,
    trail_lock_pct=3.0,
    regime_throttling=False,
    sizing_mode="hrp",
    turnover_hysteresis_pct=2.5,
)


def get_swing_experiment_config(profile: str = "default") -> SwingExperimentConfig:
    """Return the versioned experiment config for 'default' or 'production'."""
    return PRODUCTION_SWING_CFG if str(profile).lower() == "production" else DEFAULT_SWING_CFG


def swing_batch_limits(max_positions: int, horizon: int, step: int) -> tuple[int, int]:
    """Return simultaneous tranches (capped at max_positions) and max new positions per tranche."""
    cap = max(1, int(max_positions))
    tranches = min(max(1, math.ceil(horizon / max(1, step))), cap)
    return tranches, max(1, math.ceil(cap / tranches))


def is_swing_entry_gap_acceptable(
    current_price: float,
    reference_close: float,
    *,
    min_gap_pct: float,
    max_gap_pct: float,
) -> bool:
    """Apply one finite, directional opening-gap rule in research and runtime."""
    try:
        current = float(current_price)
        reference = float(reference_close)
        min_gap = float(min_gap_pct)
        max_gap = float(max_gap_pct)
    except (TypeError, ValueError, OverflowError):
        return False
    if (
        not math.isfinite(current)
        or not math.isfinite(reference)
        or not math.isfinite(min_gap)
        or not math.isfinite(max_gap)
        or current <= 0.0
        or reference <= 0.0
        or min_gap > max_gap
    ):
        return False
    gap_pct = (current / reference - 1.0) * 100.0
    return (min_gap - 1e-9) <= gap_pct <= (max_gap + 1e-9)


def log_experiment_run(
    run_name: str,
    config: SwingExperimentConfig | dict[str, Any],
    metrics: dict[str, Any],
    *,
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Record every research/training run cleanly to MLflow (if active) and local JSONL."""
    cfg_dict = config.to_dict() if isinstance(config, SwingExperimentConfig) else dict(config)
    entry = {
        "run_name": str(run_name),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg_dict,
        "metrics": {
            k: v for k, v in metrics.items()
            if isinstance(v, (int, float, bool, str)) or v is None
        },
        "tags": tags or {},
    }

    if "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            import mlflow

            tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or f"file:///{(DATA_DIR / 'mlruns').as_posix()}"
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment("swing_alpha_nse_cnc")
            with mlflow.start_run(run_name=run_name):
                mlflow.log_params({k: str(v) for k, v in cfg_dict.items()})
                for k, v in entry["metrics"].items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        mlflow.log_metric(k, float(v))
                if tags:
                    mlflow.set_tags(tags)
        except Exception as exc:
            logger.debug("MLflow tracking skipped (%s); local JSONL audit persisted.", exc)

        try:
            EXPERIMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with EXPERIMENT_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except OSError:
            pass

    return entry
