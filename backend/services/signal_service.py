"""Decoupled Daily Target-Portfolio Signal Service (zero order placement side effects).

Clean architectural separation:
  1. Research pipeline: `intelligence.training_pipeline` + `intelligence.swing.*`
  2. Signal service (this module): validated Parquet + model + Indian factors -> target portfolio
  3. Execution service: `trading.bot_engine` (RiskManager + Kill Rule + Broker + EventLog)
"""

from __future__ import annotations

from typing import Any

from core.experiment_config import PRODUCTION_SWING_CFG, SwingExperimentConfig
from intelligence.swing_alpha import score_latest_swing_universe
from trading.event_log import record_event_sync


def generate_daily_target_portfolio(
    *,
    capital: float = 50_000.0,
    held_symbols: set[str] | None = None,
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    config: SwingExperimentConfig | None = None,
    log_event: bool = True,
) -> dict[str, Any]:
    """Generate a daily target portfolio strictly decoupled from execution/order APIs."""
    cfg = config or PRODUCTION_SWING_CFG
    scored = score_latest_swing_universe(
        historical_data=historical_data,
        capital=float(capital),
        total_allocation_pct=cfg.production_allocation_pct,
        held_symbols=held_symbols,
    )
    recs: list[dict[str, Any]] = list(scored.get("recommendations") or [])
    vol_alloc = float(scored.get("vol_targeted_allocation_pct") or 0.0)
    invested_inr = round(sum(float(r.get("suggested_budget_inr") or 0.0) for r in recs), 2)
    idle_inr = round(max(0.0, float(capital) - invested_inr), 2)
    fallback_inst = str(scored.get("fallback_instrument") or "CASH")

    portfolio = {
        "service": "signal_service",
        "schema_version": cfg.schema_version,
        "status": scored.get("status", "unknown"),
        "as_of": scored.get("as_of"),
        "data_source": scored.get("data_source"),
        "capital_inr": float(capital),
        "vol_targeted_allocation_pct": vol_alloc,
        "sizing_mode": scored.get("sizing_mode", "hrp"),
        "target_positions": recs,
        "target_count": len(recs),
        "invested_target_inr": invested_inr,
        "idle_fallback_inr": idle_inr,
        "fallback_instrument": fallback_inst,
        "skipped_cost_hurdle": len(scored.get("skipped_cost_hurdle") or []),
        "skipped_risk_veto": len(scored.get("skipped_risk_veto") or []),
        "skipped_liquidity": len(scored.get("skipped_liquidity") or []),
        "skipped_unaffordable": len(scored.get("skipped_unaffordable") or []),
        "raw_scored": scored,
    }

    if log_event and portfolio["status"] == "ok":
        record_event_sync(
            "SIGNAL_GENERATED",
            {
                "as_of": portfolio["as_of"],
                "target_count": len(recs),
                "symbols": [r.get("symbol") for r in recs],
                "vol_targeted_allocation_pct": vol_alloc,
                "fallback_instrument": fallback_inst,
                "sizing_mode": portfolio["sizing_mode"],
                "skipped_risk_veto": portfolio["skipped_risk_veto"],
                "skipped_cost_hurdle": portfolio["skipped_cost_hurdle"],
            },
            source="signal_service",
        )
    return portfolio
