"""
intelligence/meta_agent.py — Rolling Sharpe/IC Drift Monitor, Model Versioning & Nightly Scheduler.

Audits every ML/DL agent (Swing 15d, PyTorch Conformal Net, Intraday 7-Model Tribunal,
live closed-trade stream), snapshots backup model checkpoints into `data/model_versions/`
with an audit log in `data/model_version_history.csv`, and schedules a post-market
(18:00 IST) drift check & incremental refresh.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

logger = logging.getLogger(__name__)

IST_ZONE = ZoneInfo("Asia/Kolkata")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_VERSIONS_DIR = DATA_DIR / "model_versions"
MODEL_VERSION_HISTORY_PATH = DATA_DIR / "model_version_history.csv"
META_AUDIT_REPORT_PATH = DATA_DIR / "meta_agent_audit.json"

MIN_LIVE_SHARPE = 0.80
MAX_ARTIFACT_STALE_DAYS = 7


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def compute_rolling_live_sharpe(
    closed_trades: list[dict[str, Any]],
    *,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Compute realized Sharpe ratio over recent closed trades within lookback_days."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, int(lookback_days)))
    recent_rets: list[float] = []
    recent_pnls: list[float] = []

    for trade in closed_trades:
        ts_raw = str(trade.get("timestamp") or "").strip()
        try:
            ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
        except Exception:
            ts = datetime.now(timezone.utc)
        if ts >= cutoff:
            ret = float(trade.get("return_pct") or 0.0)
            pnl = float(trade.get("pnl") or 0.0)
            recent_rets.append(ret)
            recent_pnls.append(pnl)

    n = len(recent_rets)
    if n < 2:
        return {
            "trades_count": n,
            "lookback_days": int(lookback_days),
            "rolling_sharpe": None,
            "rolling_pnl_inr": round(sum(recent_pnls), 2),
        }

    arr = np.asarray(recent_rets, dtype=float)
    std = float(np.std(arr, ddof=1))
    sharpe = float((np.mean(arr) / std) * np.sqrt(n)) if std > 1e-9 else 0.0
    return {
        "trades_count": n,
        "lookback_days": int(lookback_days),
        "rolling_sharpe": round(sharpe, 3),
        "rolling_pnl_inr": round(sum(recent_pnls), 2),
    }


def snapshot_model_artifacts(
    *,
    reason: str = "scheduled_checkpoint",
    agents: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    versions_dir: Path | None = None,
    history_csv_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy current production model weights & metadata into a timestamped backup folder and log CSV."""
    src_root = data_dir or DATA_DIR
    v_root = versions_dir or MODEL_VERSIONS_DIR
    csv_path = history_csv_path or MODEL_VERSION_HISTORY_PATH

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest_dir = v_root / ts_tag
    dest_dir.mkdir(parents=True, exist_ok=True)

    candidate_files = [
        "swing_15d_candidate.joblib",
        "swing_15d_report.json",
        "deep_quant_swing.pt",
        "deep_quant_swing_report.json",
        "microstructure_lgbm.joblib",
        "microstructure_lstm.pt",
        "microstructure_report.json",
        "ml_model_ensemble_upstox_scaler.joblib",
        "ml_model_ensemble_upstox_meta.json",
    ]
    # Also snapshot intraday member estimators if present
    for pfile in src_root.glob("ml_model_ensemble_upstox_*.joblib"):
        if pfile.name not in candidate_files:
            candidate_files.append(pfile.name)

    copied: list[str] = []
    for fname in candidate_files:
        src = src_root / fname
        if src.is_file():
            shutil.copy2(src, dest_dir / fname)
            copied.append(fname)

    # Prune backups older than latest 8 checkpoints to bound disk growth
    existing_snaps = sorted([d for d in v_root.iterdir() if d.is_dir()], key=lambda d: d.name)
    for stale_dir in existing_snaps[:-8]:
        shutil.rmtree(stale_dir, ignore_errors=True)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file()
    row_agents = ",".join(agents or ["swing_15d", "pytorch_deep_quant", "microstructure_30m", "intraday_tribunal"])
    m_json = json.dumps(metrics or {}, sort_keys=True)
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["timestamp_utc", "version_tag", "agents", "reason", "files_backed_up", "metrics_json", "backup_dir"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            ts_tag,
            row_agents,
            reason,
            len(copied),
            m_json,
            str(dest_dir),
        ])

    return {
        "version_tag": ts_tag,
        "backup_dir": str(dest_dir),
        "files_backed_up": len(copied),
        "history_csv": str(csv_path),
    }


def evaluate_agent_drift(
    *,
    closed_trades: list[dict[str, Any]] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit Swing 15d, PyTorch DeepQuant, Intraday 30m Tribunal, Monte Carlo Stress & live Sharpe."""
    root = data_dir or DATA_DIR
    swing_rep = _load_json_safe(root / "swing_15d_report.json")
    deep_rep = _load_json_safe(root / "deep_quant_swing_report.json")
    micro_rep = _load_json_safe(root / "microstructure_report.json")
    intra_meta = _load_json_safe(root / "ml_model_ensemble_upstox_meta.json")
    readiness = _load_json_safe(root / "system_readiness_report.json")
    stress_rep = _load_json_safe(root / "monte_carlo_stress_report.json")

    if closed_trades is None:
        try:
            from trading.bot_engine import engine

            closed_trades = list(getattr(engine, "_closed_trades", []))
        except Exception:
            closed_trades = []

    live_7d = compute_rolling_live_sharpe(closed_trades, lookback_days=7)

    # Age checks
    now_utc = datetime.now(timezone.utc)
    swing_gen = str(swing_rep.get("generated_at") or "")
    swing_age_days: float | None = None
    if swing_gen:
        try:
            dt = datetime.fromisoformat(swing_gen.replace("Z", "+00:00"))
            swing_age_days = round((now_utc - dt).total_seconds() / 86400.0, 2)
        except Exception:
            pass

    retrain_triggers: list[str] = []
    if live_7d["trades_count"] >= 5 and live_7d["rolling_sharpe"] is not None and live_7d["rolling_sharpe"] < MIN_LIVE_SHARPE:
        retrain_triggers.append(
            f"live_7d_sharpe_below_{MIN_LIVE_SHARPE} ({live_7d['rolling_sharpe']:.2f} over {live_7d['trades_count']} trades)"
        )
    if not swing_rep.get("swing_oos_ready"):
        retrain_triggers.append("swing_oos_gates_failed")
    if swing_age_days is not None and swing_age_days > MAX_ARTIFACT_STALE_DAYS:
        retrain_triggers.append(f"swing_artifact_stale_{swing_age_days}d")
    if not deep_rep.get("passed_blind_holdout"):
        retrain_triggers.append("pytorch_deep_quant_holdout_failed")
    if not readiness.get("intraday_oos_ready"):
        retrain_triggers.append("intraday_oos_gate_blocked")
    if stress_rep and not stress_rep.get("stress_gate_passed"):
        retrain_triggers.append("monte_carlo_stress_gate_failed")

    return {
        "evaluated_at": now_utc.isoformat(),
        "needs_retrain": bool(retrain_triggers),
        "retrain_triggers": retrain_triggers,
        "live_7d_performance": live_7d,
        "agents": {
            "swing_15d_ensemble": {
                "healthy": bool(swing_rep.get("swing_oos_ready")),
                "artifact_age_days": swing_age_days,
                "combined_profit_factor": (swing_rep.get("summary") or {}).get("combined_profit_factor"),
                "mean_daily_ic": (swing_rep.get("summary") or {}).get("mean_daily_spearman_ic"),
                "blind_holdout_profit_inr": (swing_rep.get("blind_holdout") or {}).get("mean_net_profit"),
                "stress_gate_passed": stress_rep.get("stress_gate_passed"),
                "stress_fail_rate_pct": (stress_rep.get("blind_holdout_1y_stress") or {}).get("fail_rate_pct"),
            },
            "pytorch_deep_quant": {
                "healthy": bool(deep_rep.get("passed_blind_holdout")),
                "blind_holdout_profit_inr": (deep_rep.get("blind_holdout") or {}).get("mean_net_profit"),
                "conformal_q90_pct": (deep_rep.get("conformal_calibration") or {}).get("prod_conformal_q90_pct"),
                "empirical_coverage_pct": (deep_rep.get("conformal_calibration") or {}).get("blind_holdout_empirical_coverage_pct"),
            },
            "intraday_30m_tribunal": {
                "healthy": bool(readiness.get("intraday_oos_ready")),
                "models_count": len(intra_meta.get("models") or []),
                "approval_threshold": intra_meta.get("approval_threshold"),
                "validation_selected_win_rate": intra_meta.get("validation_selected_win_rate"),
                "oos_profit_factor": (readiness.get("walk_forward_oos") or {}).get("combined_profit_factor"),
            },
            "microstructure_30m_agent": {
                "healthy": bool(micro_rep.get("trained")),
                "total_samples": micro_rep.get("total_samples"),
                "holdout_accuracy": (micro_rep.get("holdout_test_metrics") or {}).get("accuracy"),
                "holdout_macro_f1": (micro_rep.get("holdout_test_metrics") or {}).get("macro_f1"),
                "holdout_confident_dir_win_rate_pct": (micro_rep.get("holdout_test_metrics") or {}).get("confident_dir_win_rate_pct"),
            },
        },
    }


def read_version_history(limit: int = 10, history_csv_path: Path | None = None) -> list[dict[str, str]]:
    """Return latest rows from model_version_history.csv."""
    path = history_csv_path or MODEL_VERSION_HISTORY_PATH
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        return rows[-max(1, limit) :][::-1]
    except Exception:
        return []


async def run_nightly_meta_check(
    *,
    trigger_retrain_if_needed: bool = False,
    days_back: int = 30,
) -> dict[str, Any]:
    """Run drift audit, snapshot backups when retraining is warranted, and persist audit report."""
    audit = evaluate_agent_drift()
    retrain_result: dict[str, Any] | None = None
    snapshot_info: dict[str, Any] | None = None

    if audit["needs_retrain"] and trigger_retrain_if_needed:
        snapshot_info = snapshot_model_artifacts(
            reason="; ".join(audit["retrain_triggers"]),
            metrics=audit["agents"],
        )
        from intelligence.training_pipeline import run_live_training_pipeline

        retrain_result = await run_live_training_pipeline(
            days_back=days_back,
            full_refresh=False,
            include_swing=True,
            include_pytorch=True,
            epochs=18,
            refresh_intraday_readiness=False,
            training_mode="standard",
        )
        audit = evaluate_agent_drift()

    out = {
        "checked_at_ist": datetime.now(IST_ZONE).isoformat(),
        "audit": audit,
        "snapshot": snapshot_info,
        "retrained": retrain_result is not None,
        "retrain_status": retrain_result.get("status") if retrain_result else None,
    }
    try:
        META_AUDIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = META_AUDIT_REPORT_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        tmp.replace(META_AUDIT_REPORT_PATH)
    except OSError:
        pass
    return out
