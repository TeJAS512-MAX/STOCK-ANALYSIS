"""Walk-forward statistical validation and live-capital readiness gate."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog
from dotenv import find_dotenv, load_dotenv

from core.config import get_settings
from intelligence.swing_alpha import get_swing_status

READINESS_REPORT_PATH = Path(__file__).parent.parent / "data" / "system_readiness_report.json"
DATA_DIR = READINESS_REPORT_PATH.parent


def get_deep_quant_status() -> dict[str, Any]:
    """An unavailable advisory network must not crash the independent swing audit."""
    try:
        from intelligence.deep_quant_net import get_deep_quant_status as status
        return status()
    except (ImportError, OSError):
        return {"state": "unavailable", "passed_blind_holdout": False}


def _jwt_expiry_status(token: str | None) -> dict[str, Any]:
    if not token or not token.strip():
        return {"present": False, "expired": True, "expires_at": None}
    parts = token.strip().split(".")
    if len(parts) != 3:
        return {"present": True, "expired": False, "expires_at": None}
    try:
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        exp = payload.get("exp")
        if exp is None:
            return {"present": True, "expired": False, "expires_at": None}
        exp_dt = datetime.fromtimestamp(float(exp), tz=timezone.utc)
        return {
            "present": True,
            "expired": datetime.now(timezone.utc) >= exp_dt,
            "expires_at": exp_dt.isoformat(),
        }
    except Exception:
        return {"present": True, "expired": False, "expires_at": None}


def matching_stress_evidence(swing: dict, stress: dict, *, now: datetime | None = None) -> bool:
    """A passing stress result applies only to the exact current research run."""
    if not isinstance(stress, dict) or stress.get("stress_gate_passed") is not True:
        return False
    for field in ("run_id", "model_sha256", "data_through"):
        if not swing.get(field) or swing[field] != stress.get(field):
            return False
    for name in ("full_oos_1y_stress", "blind_holdout_1y_stress"):
        item = stress.get(name)
        if not isinstance(item, dict) or item.get("stress_gate_passed") is not True:
            return False
    try:
        generated = datetime.fromisoformat(swing["generated_at"])
        stressed = datetime.fromisoformat(stress["generated_at"])
        current = now or datetime.now(timezone.utc)
        return generated <= stressed <= current and (current - generated).days < 7
    except (ValueError, KeyError, TypeError, OverflowError):
        return False


def evaluate_system_readiness(
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    save_report: bool = True,
    ml_mode: str | None = None,
) -> dict[str, Any]:
    """Compute honest paper and live-capital readiness gates focused strictly on Swing Quant + Safety."""
    root_env = Path(__file__).parent.parent.parent / ".env"
    if root_env.is_file():
        load_dotenv(root_env)
    else:
        load_dotenv(find_dotenv())
    settings = get_settings()
    swing_status = get_swing_status()
    deep_status = get_deep_quant_status()
    stress_rep_path = DATA_DIR / "monte_carlo_stress_report.json"
    try:
        stress_status = json.loads(stress_rep_path.read_text(encoding="utf-8")) if stress_rep_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        stress_status = {}
    # No authenticated transport probe is available in this synchronous evaluator.
    # Never represent an unverified broker connection as ready for live capital.
    live_transport_ready = False

    analytics_tok = _jwt_expiry_status(os.getenv("UPSTOX_ANALYTICS_TOKEN"))
    access_tok = _jwt_expiry_status(os.getenv("UPSTOX_ACCESS_TOKEN"))
    try:
        from trading.live_state import emergency_kill_switch_is_active

        persisted_kill_switch_active = emergency_kill_switch_is_active()
    except Exception:
        persisted_kill_switch_active = True

    swing_oos_ready = swing_status.get("swing_oos_ready") is True
    deep_quant_ready = deep_status.get("passed_blind_holdout") is True
    swing_ho_ic = float((swing_status.get("blind_holdout") or {}).get("mean_daily_spearman_ic") or 0.0)
    deep_ho_ic = float((deep_status.get("blind_holdout") or {}).get("mean_daily_spearman_ic") or 0.0)
    deep_adds_oos_value = bool(deep_quant_ready and deep_ho_ic > swing_ho_ic)
    stress_passed = matching_stress_evidence(swing_status, stress_status)
    dsr_val = (swing_status.get("summary") or {}).get("deflated_sharpe_ratio")
    dsr_prob = (swing_status.get("summary") or {}).get("dsr_probability")
    try:
        dsr_score = float(dsr_val)
        dsr_probability = float(dsr_prob)
        dsr_passed = (
            math.isfinite(dsr_score)
            and math.isfinite(dsr_probability)
            and dsr_score >= 0.0
            and 0.50 <= dsr_probability <= 1.0
        )
    except (TypeError, ValueError):
        # Missing or malformed performance evidence must never count as a pass.
        dsr_passed = False
    live_kill_clear = False
    try:
        from trading.bot_engine import engine as _eng_rd
        kr = _eng_rd.get_performance_metrics().get("kill_rule") or {}
        live_kill_clear = kr.get("triggered") is False
    except Exception:
        # Unavailable risk state cannot authorize live capital.
        live_kill_clear = False

    checks = {
        "emergency_kill_switch_clear": not settings.emergency_kill_switch_active and not persisted_kill_switch_active,
        "live_kill_rule_clear": live_kill_clear,
        "live_broker_transport_ready": live_transport_ready,
        "analytics_token_valid": bool(analytics_tok["expires_at"] and not analytics_tok["expired"]),
        "trading_access_token_valid": bool(access_tok["expires_at"] and not access_tok["expired"]),
        "swing_15d_oos_validated": swing_oos_ready,
        "deep_quant_blind_holdout_validated": deep_quant_ready,
        "deep_quant_adds_oos_value": deep_adds_oos_value,
        "deflated_sharpe_non_negative": dsr_passed,
        "monte_carlo_stress_passed": stress_passed,
    }

    paper_ready = bool(
        checks["emergency_kill_switch_clear"]
        and checks["live_kill_rule_clear"]
        and swing_oos_ready
        and dsr_passed
        and stress_passed
    )
    recommended_strategy = "swing_15d_cnc_delivery" if paper_ready else "paper_only"

    # PyTorch DeepQuant is intentionally advisory: only keep it if it adds OOS value.
    active_check_names = [
        "emergency_kill_switch_clear",
        "live_kill_rule_clear",
        "live_broker_transport_ready",
        "analytics_token_valid",
        "trading_access_token_valid",
        "swing_15d_oos_validated",
        "deflated_sharpe_non_negative",
        "monte_carlo_stress_passed",
    ]
    live_capital_ready = all(checks.get(name, False) for name in active_check_names)
    blocking_reasons = [name for name in active_check_names if not checks.get(name, False)]
    research_blocking_reasons = [
        name for name, passed in checks.items() if name not in active_check_names and not passed
    ]
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "paper_ready": paper_ready,
        "swing_oos_ready": swing_oos_ready,
        "deep_quant_ready": deep_quant_ready,
        "deep_quant_adds_oos_value": deep_adds_oos_value,
        "intraday_oos_ready": False,
        "recommended_strategy": recommended_strategy,
        "live_capital_ready": live_capital_ready,
        "live_trading_enabled": settings.live_trading_enabled,
        "blocking_reasons": blocking_reasons,
        "research_blocking_reasons": research_blocking_reasons,
        "checks": checks,
        "tokens": {
            "upstox_analytics": analytics_tok,
            "upstox_access": access_tok,
        },
        "swing_15d_model": swing_status,
        "deep_quant_model": deep_status,
        "monte_carlo_stress": stress_status or None,
    }
    if save_report:
        READINESS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        READINESS_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def get_readiness_snapshot() -> dict[str, Any]:
    """Return readiness summary immediately using persisted Swing Quant metrics plus live token/config checks."""
    return evaluate_system_readiness(historical_data=None, save_report=False)
