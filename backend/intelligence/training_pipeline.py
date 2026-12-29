"""
intelligence/training_pipeline.py — Unified live Upstox retraining and paper-cycle orchestrator.

Refreshes split-adjusted daily Upstox V3 candles into the training cache, retrains
the 15-day CNC Swing Ensemble and PyTorch TemporalAlphaPatchNet (with Split Conformal
calibration), clears stale inference/API caches, re-evaluates OOS readiness gates,
and runs live-quoted autonomous paper-trading evaluation cycles without altering
fail-closed safety rules or fabricating fills/PnL.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Literal

from core.logging_config import get_logger

logger = get_logger("training_pipeline")

_TRAINING_LOCK = asyncio.Lock()


def _clear_inference_caches() -> None:
    """Invalidate in-memory swing, PyTorch DeepQuant, and API response caches."""
    try:
        from intelligence import swing_alpha

        swing_alpha._LATEST_SWING_CACHE.clear()
    except Exception:
        pass

    try:
        from intelligence import deep_quant_net

        deep_quant_net._CACHED_DEEP_SWING = None
        deep_quant_net._CACHED_DEEP_PREDS.clear()
        deep_quant_net._CACHED_DEEP_PREDS.update({"key": None, "results": {}})
    except Exception:
        pass

    try:
        from services.providers.upstox_market_data import clear_market_data_caches

        clear_market_data_caches()
    except Exception:
        pass

    try:
        from api.routes import signals as signals_route

        signals_route._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
        signals_route._SWING_CACHE.clear()
    except Exception:
        pass


def _summarize_swing_report(report: dict[str, Any]) -> dict[str, Any]:
    """Extract key OOS, blind-holdout, DSR, capital breakeven & benchmark metrics from a Swing CNC report."""
    summary = report.get("summary") or {}
    blind = report.get("blind_holdout") or {}
    return {
        "swing_oos_ready": report.get("swing_oos_ready") is True,
        "holdout_policy": report.get("holdout_policy"),
        "data_through": report.get("data_through"),
        "symbols_count": report.get("symbols_count"),
        "labeled_samples": report.get("labeled_samples"),
        "gates": report.get("gates") or {},
        "combined_oos_net_profit_inr": summary.get("combined_net_profit"),
        "combined_oos_profit_factor": summary.get("combined_profit_factor"),
        "combined_outperformance_vs_benchmark_inr": summary.get("combined_outperformance_vs_benchmark"),
        "combined_outperformance_vs_nifty50_inr": summary.get("combined_outperformance_vs_nifty50"),
        "deflated_sharpe_ratio": summary.get("deflated_sharpe_ratio"),
        "dsr_probability": summary.get("dsr_probability"),
        "minimum_viable_capital_inr": summary.get("minimum_viable_capital_inr"),
        "blind_holdout_net_profit_inr": blind.get("mean_net_profit"),
        "blind_holdout_nifty50_return_pct": blind.get("benchmark_nifty50_buy_hold_return_pct"),
        "blind_holdout_min_offset_profit_inr": blind.get("min_offset_net_profit"),
        "blind_holdout_max_offset_profit_inr": blind.get("max_offset_net_profit"),
        "blind_holdout_mean_daily_ic": blind.get("mean_daily_spearman_ic"),
        "blind_holdout_max_dd_pct": blind.get("worst_offset_max_drawdown_pct"),
        "capital_sensitivity": report.get("capital_sensitivity", []),
        "horizon_sensitivity": report.get("horizon_sensitivity", {}),
    }


def _summarize_deep_report(report: dict[str, Any]) -> dict[str, Any]:
    """Extract key blind-holdout and conformal calibration metrics from DeepQuant."""
    blind = report.get("blind_holdout") or {}
    conformal = report.get("conformal_calibration") or {}
    return {
        "passed_blind_holdout": bool(report.get("passed_blind_holdout")),
        "data_through": report.get("data_through"),
        "symbols_count": report.get("symbols_count"),
        "total_sequence_samples": report.get("total_sequence_samples"),
        "blind_holdout_net_profit_inr": blind.get("mean_net_profit"),
        "blind_holdout_min_offset_profit_inr": blind.get("min_offset_net_profit"),
        "blind_holdout_max_offset_profit_inr": blind.get("max_offset_net_profit"),
        "blind_holdout_mean_daily_ic": blind.get("mean_daily_spearman_ic"),
        "conformal_q90_pct": conformal.get("prod_conformal_q90_pct"),
        "empirical_coverage_pct": conformal.get("blind_holdout_empirical_coverage_pct"),
    }


async def run_live_training_pipeline(
    *,
    days_back: int = 60,
    full_refresh: bool = False,
    include_swing: bool = True,
    include_pytorch: bool = True,
    include_microstructure: bool = False,
    include_stress: bool = True,
    sync_parquet: bool = True,
    epochs: int = 18,
    refresh_intraday_readiness: bool = False,
    training_mode: Literal["standard", "aggressive"] = "standard",
) -> dict[str, Any]:
    """Refresh live Upstox candles, retrain Swing + PyTorch models, and update OOS readiness."""
    from core.config import get_settings
    from core.experiment_config import get_swing_experiment_config
    from intelligence.readiness import evaluate_system_readiness
    from intelligence.swing_alpha import (
        DAILY_CACHE_PATH,
        SWING_HOLDOUT_SESSIONS,
        DEFAULT_SWING_CFG,
        refresh_daily_cache_from_upstox,
        score_latest_swing_universe,
        train_and_evaluate_swing_alpha,
    )

    mode_norm: Literal["standard", "aggressive"] = (
        "aggressive" if str(training_mode).strip().lower() == "aggressive" else "standard"
    )
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    async with _TRAINING_LOCK:
        cache_refresh = await refresh_daily_cache_from_upstox(
            days_back=days_back,
            full_refresh=full_refresh,
        )

        if cache_refresh.get("status") not in {"ok", "no_updates"} or (
            cache_refresh.get("status") == "ok" and not cache_refresh.get("updated_symbols")
        ):
            return {"status": "error", "error": "No fresh market history. Existing candidate preserved.",
                    "cache_refresh": cache_refresh}

        if not DAILY_CACHE_PATH.is_file():
            return {
                "status": "error",
                "error": f"Daily candle cache missing at {DAILY_CACHE_PATH}",
                "cache_refresh": cache_refresh,
            }

        historical_data: dict[str, list[dict[str, Any]]] = json.loads(
            DAILY_CACHE_PATH.read_text(encoding="utf-8")
        )
        if not historical_data:
            return {
                "status": "error",
                "error": "Daily candle cache is empty after refresh.",
                "cache_refresh": cache_refresh,
            }

        prod_cfg = get_swing_experiment_config("production")
        settings = get_settings()
        eval_capital = float(settings.paper_trading_initial_capital)
        try:
            from trading.bot_engine import engine
            from trading.paper_broker import default_paper_state_path

            if engine.broker is not None:
                acct = await engine.broker.get_account()
                eq = float(acct.get("total_equity") or 0.0)
                if eq > 0:
                    eval_capital = eq
            else:
                st_path = default_paper_state_path()
                if st_path is not None and st_path.is_file():
                    raw_state = json.loads(st_path.read_text(encoding="utf-8"))
                    cash = float(raw_state.get("cash") or 0.0)
                    raw_positions = raw_state.get("positions") or {}
                    pos_iter = raw_positions.values() if isinstance(raw_positions, dict) else raw_positions
                    pos_val = sum(
                        float(p.get("quantity") or 0)
                        * float(
                            p.get("last_price")
                            or p.get("current_price")
                            or p.get("avg_entry_price")
                            or p.get("avg_price")
                            or 0.0
                        )
                        for p in pos_iter
                    )
                    if cash + pos_val > 0:
                        eval_capital = round(cash + pos_val, 2)
        except Exception:
            pass

        swing_summary: dict[str, Any] | None = None
        if include_swing:
            swing_report = await asyncio.to_thread(
                train_and_evaluate_swing_alpha,
                historical_data,
                initial_capital=eval_capital,
                holdout_sessions=SWING_HOLDOUT_SESSIONS,
                save_artifacts=True,
                target_mode="cross_sectional_excess",
                ridge_alpha=None,
                ensemble=False,
                regime_throttling=prod_cfg.regime_throttling,
                inverse_volatility=prod_cfg.sizing_mode != "equal",
                sizing_mode=prod_cfg.sizing_mode,
                model_family="stock_only_ml",
                config_profile="production",
                horizon_sessions=prod_cfg.horizon_sessions,
                total_allocation_pct=prod_cfg.total_allocation_pct,
                rebalance_step=prod_cfg.rebalance_step,
                max_positions=prod_cfg.max_positions,
                max_per_sector=prod_cfg.max_per_sector,
                max_position_pct=prod_cfg.max_position_pct,
                turnover_hysteresis_pct=prod_cfg.turnover_hysteresis_pct,
                max_vol_pct=prod_cfg.extreme_vol_threshold_pct,
                target_ann_vol_pct=prod_cfg.target_ann_vol_pct,
                drawdown_half_pct=prod_cfg.drawdown_half_pct,
                drawdown_halt_pct=prod_cfg.drawdown_halt_pct,
                hard_stop_pct=prod_cfg.hard_stop_pct,
                trail_arm_pct=prod_cfg.trail_arm_pct,
                trail_lock_pct=prod_cfg.trail_lock_pct,
                auto_tune=True,
            )
            swing_summary = _summarize_swing_report(swing_report)

        deep_summary: dict[str, Any] | None = None
        if include_pytorch:
            from intelligence.deep_quant_net import train_and_evaluate_deep_swing_net
            deep_report = await asyncio.to_thread(
                train_and_evaluate_deep_swing_net,
                historical_data,
                initial_capital=eval_capital,
                holdout_sessions=SWING_HOLDOUT_SESSIONS,
                epochs=max(1, int(epochs)),
                save_artifacts=True,
                total_allocation_pct=prod_cfg.total_allocation_pct,
            )
            deep_summary = _summarize_deep_report(deep_report)

        _clear_inference_caches()

        parquet_sync: dict[str, Any] = {"daily_symbols": 0}
        if sync_parquet and historical_data:
            try:
                from services.parquet_store import save_versioned_parquet_snapshot

                snap_meta = await asyncio.to_thread(
                    save_versioned_parquet_snapshot,
                    historical_data,
                    interval="daily",
                )
                parquet_sync["daily_symbols"] = snap_meta.get("symbols_written", 0)
                parquet_sync["snapshot_id"] = snap_meta.get("snapshot_id")
                parquet_sync["quality_audit"] = snap_meta.get("quality_audit")
            except Exception as exc:
                parquet_sync["daily_error"] = str(exc)

        factors_sync: dict[str, Any] | None = None
        if historical_data and "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from intelligence.indian_factors import refresh_indian_factors_batch

                eq_syms = [str(s).upper() for s in historical_data.keys() if str(s).upper() != "NIFTY50"]
                factors_sync = await asyncio.to_thread(
                    refresh_indian_factors_batch,
                    eq_syms,
                    max_symbols=12,
                    allow_network=True,
                )
            except Exception as exc:
                factors_sync = {"error": str(exc)}

        monte_carlo_summary: dict[str, Any] | None = None
        if include_stress and historical_data:
            try:
                from intelligence.monte_carlo_agent import evaluate_live_swing_stress

                monte_carlo_summary = await asyncio.to_thread(
                    evaluate_live_swing_stress,
                    n_simulations=10_000,
                    save_report=True,
                )
            except Exception as exc:
                monte_carlo_summary = {"status": "error", "stress_gate_passed": False, "error": str(exc)}

        readiness = await asyncio.to_thread(
            evaluate_system_readiness,
            historical_data=None,
            save_report=True,
            ml_mode=mode_norm,
        )

        cc_status: dict[str, Any] | None = None
        if (include_swing and swing_summary and swing_summary.get("swing_oos_ready") is True
                and readiness.get("paper_ready") is True
                and swing_report.get("run_id")
                and swing_report["run_id"] == (readiness.get("swing_15d_model") or {}).get("run_id")):
            try:
                from intelligence.champion_challenger import register_candidate_model
                from intelligence.swing_alpha import SWING_MODEL_PATH

                reg_res = await asyncio.to_thread(
                    register_candidate_model,
                    version_tag=f"swing_v{DEFAULT_SWING_CFG.schema_version}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                    model_path=SWING_MODEL_PATH,
                    holdout_metrics=swing_summary,
                )
                cc_status = {"assigned_role": reg_res.get("assigned_role")}
            except Exception as exc:
                cc_status = {"error": str(exc)}

        backtest_report_path: str | None = None
        try:
            from backtesting.metrics import BACKTEST_HTML_PATH, generate_backtest_html_report

            await asyncio.to_thread(
                generate_backtest_html_report,
                swing_report=None,
                stress_report=monte_carlo_summary,
                micro_report=None,
                readiness_report=readiness,
            )
            backtest_report_path = str(BACKTEST_HTML_PATH)
        except Exception as exc:
            backtest_report_path = f"error:{exc}"

        meta_snapshot: dict[str, Any] | None = None
        try:
            from intelligence.meta_agent import snapshot_model_artifacts

            meta_snapshot = await asyncio.to_thread(
                snapshot_model_artifacts,
                reason="live_training_pipeline",
                metrics={
                    "training_mode": mode_norm,
                    "swing_net_cagr_pct": (swing_summary or {}).get("net_cagr_pct"),
                    "pytorch_net_cagr_pct": (deep_summary or {}).get("net_cagr_pct"),
                    "stress_gate_passed": (monte_carlo_summary or {}).get("stress_gate_passed"),
                },
            )
        except Exception as exc:
            meta_snapshot = {"status": "error", "error": str(exc)}

        active_capital = eval_capital
        try:
            from trading.bot_engine import engine

            if engine.broker is not None:
                acct = await engine.broker.get_account()
                eq = float(acct.get("total_equity") or 0.0)
                if eq > 0:
                    active_capital = eq
        except Exception:
            pass

        top_candidates: list[dict[str, Any]] = []
        try:
            scored = await asyncio.to_thread(score_latest_swing_universe, capital=active_capital)
            candidate_rows = scored.get("recommendations") or []
            for row in candidate_rows[:5]:
                top_candidates.append({
                    "symbol": row.get("symbol"),
                    "rank": row.get("rank"),
                    "sector": row.get("sector"),
                    "last_close": row.get("last_close"),
                    "predicted_15d_net_pct": row.get("predicted_15d_net_pct"),
                    "predicted_15d_gross_pct": row.get("predicted_15d_gross_pct"),
                    "suggested_budget_inr": row.get("suggested_budget_inr"),
                    "suggested_qty": row.get("suggested_qty"),
                })
        except Exception as exc:
            logger.warning("Failed to score fresh top candidates after training", error=str(exc))

        duration_seconds = round(time.monotonic() - t0, 2)
        completed_at = datetime.now(timezone.utc).isoformat()
        logger.info(
            "Live training pipeline completed",
            training_mode=mode_norm,
            duration_seconds=duration_seconds,
            repaired_splits=cache_refresh.get("repaired_split_symbols"),
            swing_oos_ready=readiness.get("swing_oos_ready"),
        )

        return {
            "status": "ok",
            "training_mode": mode_norm,
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": duration_seconds,
            "cache_refresh": cache_refresh,
            "swing_model": swing_summary,
            "pytorch_model": deep_summary,
            "monte_carlo_stress": monte_carlo_summary,
            "parquet_sync": parquet_sync,
            "indian_factors_sync": factors_sync,
            "backtest_report_path": backtest_report_path,
            "meta_snapshot": meta_snapshot,
            "readiness": {
                "paper_ready": readiness.get("paper_ready"),
                "swing_oos_ready": readiness.get("swing_oos_ready"),
                "deep_quant_ready": readiness.get("deep_quant_ready"),
                "intraday_oos_ready": False,
                "live_capital_ready": readiness.get("live_capital_ready"),
                "live_trading_enabled": readiness.get("live_trading_enabled"),
                "recommended_strategy": readiness.get("recommended_strategy"),
                "blocking_reasons": readiness.get("blocking_reasons") or [],
                "research_blocking_reasons": readiness.get("research_blocking_reasons") or [],
            },
            "top_swing_candidates": top_candidates,
        }


async def run_live_paper_trading_step(
    *,
    auto_strategy: Literal["swing_cnc", "hybrid", "intraday"] = "swing_cnc",
    target_profit_inr: float = 1000.0,
) -> dict[str, Any]:
    """Mark open PaperBroker positions to live Upstox LTPs and run one autonomous paper AI cycle."""
    from core.config import get_settings
    from trading.bot_engine import engine

    settings = get_settings()
    if settings.live_trading_enabled:
        return {"status": "blocked", "reason": "SAFE_PAPER_ONLY", "live_trading_enabled": True}
    broker = await engine._ensure_broker()

    if getattr(broker, "is_paper", None) is not True:
        return {
            "status": "blocked",
            "reason": "SAFE_PAPER_ONLY: autonomous AI cycle via chat/train pipeline only executes on PaperBroker.",
            "live_trading_enabled": bool(settings.live_trading_enabled),
        }

    account_before = await broker.get_account()
    cycle_result = await engine.run_single_cycle(auto_strategy=auto_strategy)
    account_after = cycle_result.get("account") or (await broker.get_account())
    positions = await broker.get_positions()

    initial_capital = float(account_after.get("initial_capital") or settings.paper_trading_initial_capital)
    total_equity = float(account_after.get("total_equity") or initial_capital)
    cash = float(account_after.get("cash") or total_equity)
    total_pnl = float(account_after.get("total_pnl") or (total_equity - initial_capital))
    unrealized_open_pnl = round(sum(float(pos.get("pnl") or 0.0) for pos in positions), 2)
    realized_net_pnl = round(total_pnl - unrealized_open_pnl, 2)
    target = float(target_profit_inr)
    remaining_to_target = round(target - total_pnl, 2)

    formatted_positions = [
        {
            "symbol": pos.get("symbol"),
            "quantity": pos.get("quantity"),
            "avg_price": round(float(pos.get("avg_price") or 0.0), 2),
            "current_price": round(float(pos.get("current_price") or 0.0), 2),
            "pnl": round(float(pos.get("pnl") or 0.0), 2),
            "pnl_pct": round(float(pos.get("pnl_pct") or 0.0), 2),
            "side": pos.get("side", "LONG"),
        }
        for pos in positions
    ]

    return {
        "status": "ok",
        "is_paper": True,
        "live_trading_enabled": bool(settings.live_trading_enabled),
        "cycle": cycle_result.get("cycle"),
        "auto_strategy": cycle_result.get("auto_strategy"),
        "timestamp": cycle_result.get("timestamp"),
        "quotes_refreshed": cycle_result.get("quotes_refreshed", 0),
        "swing_summary": cycle_result.get("swing_summary") or {},
        "protected_swing_symbols": cycle_result.get("protected_swing_symbols") or [],
        "initial_capital_inr": round(initial_capital, 2),
        "equity_before_inr": round(float(account_before.get("total_equity") or initial_capital), 2),
        "total_equity_inr": round(total_equity, 2),
        "cash_inr": round(cash, 2),
        "total_pnl_inr": round(total_pnl, 2),
        "unrealized_open_pnl_inr": unrealized_open_pnl,
        "realized_net_pnl_inr": realized_net_pnl,
        "target_profit_inr": round(target, 2),
        "remaining_to_target_inr": remaining_to_target,
        "target_reached": total_pnl >= target,
        "open_positions_count": len(formatted_positions),
        "open_positions": formatted_positions[:10],
        "honesty_note": (
            "PaperBroker executes strictly at live Upstox LTPs with simulated slippage and delivery/brokerage charges. "
            "No AI can guarantee future real-market profits; positive live PnL requires real favourable price movement."
        ),
    }
