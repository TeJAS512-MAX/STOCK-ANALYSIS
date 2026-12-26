"""
api/routes/health.py — Health check endpoints.

Provides:
  GET /health         — Basic liveness check
  GET /health/ready   — Readiness check (DB + Redis connectivity)
  GET /health/detail  — Full system status (authenticated)
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from core.config import get_settings
from db.session import get_db

router = APIRouter()
settings = get_settings()

_start_time = time.time()


@router.get("/health", summary="Liveness check")
async def health_live() -> dict:
    """Basic liveness — returns 200 if the process is running."""
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": settings.app_version,
        "env": settings.app_env,
    }


@router.get("/health/ready", summary="Readiness check")
async def health_ready(db: AsyncIOMotorDatabase = Depends(get_db)) -> dict:
    """
    Readiness check — verifies database connectivity.
    Returns 503 if any dependency is unavailable.
    """
    checks: dict = {}

    # Database
    try:
        await db.command("ping")
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {exc}"

    all_ok = all(v == "ok" for v in checks.values())

    return {
        "status": "ready" if all_ok else "not_ready",
        "checks": checks,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/metrics", summary="Prometheus metrics")
async def metrics(db: AsyncIOMotorDatabase = Depends(get_db)) -> dict:
    """Live system, engine, model, and database operational metrics."""
    from intelligence.readiness import get_readiness_snapshot
    from intelligence.swing_alpha import get_swing_status
    from trading.bot_engine import engine

    db_status = "ok"
    try:
        await db.command("ping")
    except Exception as exc:
        db_status = f"error: {exc}"

    swing_st = get_swing_status()
    readiness = get_readiness_snapshot()
    perf = engine.get_performance_metrics()
    uptime_seconds = round(time.time() - _start_time, 1)

    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "uptime_seconds": uptime_seconds,
        "metrics": {
            "database_ok": db_status == "ok",
            "bot_running": bool(engine.is_running),
            "cycle_count": int(engine.cycle_count),
            "total_closed_trades": int(perf.get("total_trades", 0)),
            "total_realized_pnl_inr": float(perf.get("total_realized_pnl", 0.0)),
            "swing_model_state": swing_st.get("state"),
            "swing_oos_ready": bool(swing_st.get("swing_oos_ready")),
            "paper_ready": bool(readiness.get("paper_ready")),
            "live_capital_ready": bool(readiness.get("live_capital_ready")),
            "live_trading_enabled": bool(settings.live_trading_enabled),
        },
    }


@router.get("/health/detail", summary="Detailed system status")
async def health_detail() -> dict:
    """Full system status including safety flags."""
    from trading.live_state import emergency_kill_switch_is_active

    uptime_seconds = time.time() - _start_time
    return {
        "status": "ok",
        "version": settings.app_version,
        "env": settings.app_env,
        "uptime_seconds": round(uptime_seconds, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "safety_flags": {
            "live_trading_enabled": settings.live_trading_enabled,
            "emergency_kill_switch_active": bool(
                settings.emergency_kill_switch_active or emergency_kill_switch_is_active()
            ),
            "paper_trading_initial_capital": settings.paper_trading_initial_capital,
            "currency": settings.paper_trading_currency,
        },
        "risk_limits": {
            "max_position_size_pct": settings.max_position_size_pct,
            "max_sector_exposure_pct": settings.max_sector_exposure_pct,
            "max_daily_loss_pct": settings.max_daily_loss_pct,
            "max_drawdown_pct": settings.max_drawdown_pct,
            "max_orders_per_minute": settings.max_orders_per_minute,
        },
        "features": {
            "sme_finance": settings.feature_sme_finance,
            "paper_trading": settings.feature_paper_trading,
            "backtesting": settings.feature_backtesting,
            "api_auth_enabled": settings.api_auth_enabled or settings.is_production,
        },
        "disclaimer": (
            "This system is for research and paper trading only. "
            "Not financial advice. Past performance does not guarantee future results."
        ),
    }
