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
    """Extract key OOS, blind-holdout, and gate metrics from a Swing CNC report."""
    summary = report.get("summary") or {}
    blind = report.get("blind_holdout") or {}
    return {
        "swing_oos_ready": bool(report.get("swing_oos_ready")),
        "data_through": report.get("data_through"),
        "symbols_count": report.get("symbols_count"),
        "labeled_samples": report.get("labeled_samples"),
        "gates": report.get("gates") or {},
        "combined_oos_net_profit_inr": summary.get("combined_net_profit"),
        "combined_oos_profit_factor": summary.get("combined_profit_factor"),
        "combined_outperformance_vs_benchmark_inr": summary.get("combined_outperformance_vs_benchmark"),
        "blind_holdout_net_profit_inr": blind.get("mean_net_profit"),
        "blind_holdout_min_offset_profit_inr": blind.get("min_offset_net_profit"),
        "blind_holdout_max_offset_profit_inr": blind.get("max_offset_net_profit"),
        "blind_holdout_mean_daily_ic": blind.get("mean_daily_spearman_ic"),
        "blind_holdout_max_dd_pct": blind.get("worst_offset_max_drawdown_pct"),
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


def _train_microstructure_bundle(intraday_data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Train MicrostructureAgent (LGBM+XGB+LSTM) in an isolated instance and hot-reload singleton."""
    from intelligence.microstructure_agent import microstructure_agent

    prod_micro = type(microstructure_agent)()
    micro_res = prod_micro.train(
        intraday_data,
        horizon_bars=2,
        barrier_pct=0.25,
        lstm_epochs=6,
        max_rows=200_000,
        save_artifacts=True,
    )
    if micro_res.get("trained"):
        microstructure_agent._load_if_exists()
    return micro_res


async def run_live_training_pipeline(
    *,
    days_back: int = 60,
    full_refresh: bool = False,
    include_swing: bool = True,
    include_pytorch: bool = True,
    include_microstructure: bool = True,
    include_stress: bool = True,
    sync_parquet: bool = True,
    epochs: int = 18,
    refresh_intraday_readiness: bool = False,
    training_mode: Literal["standard", "aggressive"] = "standard",
) -> dict[str, Any]:
    """Refresh live Upstox candles, retrain Swing + PyTorch (+ Intraday/Daily) models, and update OOS readiness."""
    from intelligence.deep_quant_net import train_and_evaluate_deep_swing_net
    from intelligence.readiness import evaluate_system_readiness, get_readiness_snapshot
    from intelligence.swing_alpha import (
        DAILY_CACHE_PATH,
        SWING_HOLDOUT_SESSIONS,
        SWING_PRODUCTION_ALLOCATION_PCT,
        SWING_RIDGE_ALPHA,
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

        swing_summary: dict[str, Any] | None = None
        if include_swing:
            swing_report = await asyncio.to_thread(
                train_and_evaluate_swing_alpha,
                historical_data,
                initial_capital=50_000.0,
                holdout_sessions=SWING_HOLDOUT_SESSIONS,
                save_artifacts=True,
                target_mode="absolute_return",
                ridge_alpha=800.0 if mode_norm == "aggressive" else SWING_RIDGE_ALPHA,
                ensemble=True,
                regime_throttling=False,
                inverse_volatility=False,
                model_family="gpu_ensemble",
                total_allocation_pct=SWING_PRODUCTION_ALLOCATION_PCT,
            )
            swing_summary = _summarize_swing_report(swing_report)

        deep_summary: dict[str, Any] | None = None
        if include_pytorch:
            deep_report = await asyncio.to_thread(
                train_and_evaluate_deep_swing_net,
                historical_data,
                initial_capital=50_000.0,
                holdout_sessions=250,
                epochs=max(1, int(epochs)),
                save_artifacts=True,
                total_allocation_pct=SWING_PRODUCTION_ALLOCATION_PCT,
            )
            deep_summary = _summarize_deep_report(deep_report)

        _clear_inference_caches()

        parquet_sync: dict[str, Any] = {"daily_symbols": 0, "intraday_30m_symbols": 0}
        if sync_parquet and historical_data:
            try:
                from services.parquet_store import save_universe_parquet

                parquet_sync["daily_symbols"] = await asyncio.to_thread(
                    save_universe_parquet,
                    historical_data,
                    interval="daily",
                )
            except Exception as exc:
                parquet_sync["daily_error"] = str(exc)

        intraday_data: dict[str, list[dict[str, Any]]] | None = None
        if include_microstructure or refresh_intraday_readiness or mode_norm == "aggressive":
            try:
                from backtesting.historical_fetcher import fetch_historical_data

                intraday_data = await fetch_historical_data(
                    days_back=max(365, days_back),
                    force_refresh=full_refresh,
                )
                if sync_parquet and intraday_data:
                    from services.parquet_store import save_universe_parquet

                    parquet_sync["intraday_30m_symbols"] = await asyncio.to_thread(
                        save_universe_parquet,
                        intraday_data,
                        interval="30m",
                    )
            except Exception as exc:
                parquet_sync["intraday_fetch_error"] = str(exc)

        microstructure_summary: dict[str, Any] | None = None
        if include_microstructure:
            try:
                if intraday_data:
                    microstructure_summary = await asyncio.to_thread(
                        _train_microstructure_bundle,
                        intraday_data,
                    )
                else:
                    microstructure_summary = {"status": "skipped", "reason": "no_intraday_data"}
            except Exception as exc:
                microstructure_summary = {"status": "error", "error": str(exc)}

        daily_direction_summary: dict[str, Any] | None = None
        if refresh_intraday_readiness or mode_norm == "aggressive":
            from backtesting.train_ml import build_triple_barrier_dataset
            from intelligence.ml_filter import ml_filter

            if intraday_data:
                tb_df = await asyncio.to_thread(build_triple_barrier_dataset, intraday_data)
                if tb_df is not None and len(tb_df) >= 2000:
                    prod_flt = type(ml_filter)()
                    trained_ok = await asyncio.to_thread(prod_flt.train_on_backtest_data, tb_df, mode_norm, 0.2)
                    if trained_ok:
                        ml_filter._load_if_exists()

            try:
                import shutil
                from pathlib import Path
                from tempfile import TemporaryDirectory
                from intelligence.stock_direction import (
                    METADATA_PATH as SD_META_PATH,
                    MODEL_PATH as SD_MODEL_PATH,
                    SHADOW_MODEL_PATH as SD_SHADOW_PATH,
                    get_candidate_status,
                    train_stock_direction_candidate,
                )

                def _refresh_daily_direction() -> dict[str, Any]:
                    SD_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(prefix="sd_live_", dir=SD_MODEL_PATH.parent) as tmpd:
                        st_model = Path(tmpd) / SD_MODEL_PATH.name
                        st_meta = Path(tmpd) / SD_META_PATH.name
                        rep = train_stock_direction_candidate(
                            historical_data,
                            model_path=st_model,
                            metadata_path=st_meta,
                            data_source="upstox_live",
                            data_report={"provider": "upstox", "refreshed_at": datetime.now(timezone.utc).isoformat()},
                            training_sessions=None,
                            test_sessions=90,
                            allow_historical_promotion=False,
                        )
                        tmp_sh = SD_SHADOW_PATH.with_suffix(SD_SHADOW_PATH.suffix + ".tmp")
                        shutil.copy2(st_model, tmp_sh)
                        tmp_sh.replace(SD_SHADOW_PATH)
                        existing_st = get_candidate_status(SD_MODEL_PATH).get("state")
                        if rep.get("eligible_for_live_display") or existing_st in {"not_trained", "needs_retraining", "withheld"}:
                            st_model.replace(SD_MODEL_PATH)
                            st_meta.replace(SD_META_PATH)
                        return {
                            "eligible_for_live_display": rep.get("eligible_for_live_display"),
                            "mean_accuracy": (rep.get("oos_summary") or {}).get("accuracy"),
                            "mean_ic": (rep.get("oos_summary") or {}).get("spearman_ic"),
                        }

                daily_direction_summary = await asyncio.to_thread(_refresh_daily_direction)
            except Exception as exc:
                daily_direction_summary = {"error": str(exc)}

        monte_carlo_summary: dict[str, Any] | None = None
        if include_stress and historical_data:
            try:
                from intelligence.monte_carlo_agent import evaluate_live_swing_stress

                monte_carlo_summary = await asyncio.to_thread(
                    evaluate_live_swing_stress,
                    historical_data=historical_data,
                    n_simulations=10_000,
                    save_report=True,
                )
            except Exception as exc:
                monte_carlo_summary = {"status": "error", "stress_gate_passed": False, "error": str(exc)}

        wf_source = (
            (intraday_data or historical_data)
            if (refresh_intraday_readiness or mode_norm == "aggressive")
            else None
        )
        readiness = await asyncio.to_thread(
            evaluate_system_readiness,
            historical_data=wf_source,
            save_report=True,
            ml_mode=mode_norm,
        )

        backtest_report_path: str | None = None
        try:
            from backtesting.metrics import BACKTEST_HTML_PATH, generate_backtest_html_report

            await asyncio.to_thread(
                generate_backtest_html_report,
                swing_report=None,
                stress_report=monte_carlo_summary,
                micro_report=microstructure_summary,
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
                    "microstructure_val_auc": ((microstructure_summary or {}).get("validation_metrics") or {}).get("roc_auc"),
                    "stress_gate_passed": (monte_carlo_summary or {}).get("stress_gate_passed"),
                },
            )
        except Exception as exc:
            meta_snapshot = {"status": "error", "error": str(exc)}

        active_capital = 50_000.0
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
            candidate_rows = scored.get("recommendations") or scored.get("all_ranked") or []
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
            "microstructure_model": microstructure_summary,
            "monte_carlo_stress": monte_carlo_summary,
            "daily_direction_model": daily_direction_summary,
            "parquet_sync": parquet_sync,
            "backtest_report_path": backtest_report_path,
            "meta_snapshot": meta_snapshot,
            "readiness": {
                "paper_ready": readiness.get("paper_ready"),
                "swing_oos_ready": readiness.get("swing_oos_ready"),
                "deep_quant_ready": readiness.get("deep_quant_ready"),
                "intraday_oos_ready": readiness.get("intraday_oos_ready"),
                "live_capital_ready": readiness.get("live_capital_ready"),
                "live_trading_enabled": readiness.get("live_trading_enabled"),
                "recommended_strategy": readiness.get("recommended_strategy"),
                "intraday_model": readiness.get("intraday_model"),
                "walk_forward_oos": readiness.get("walk_forward_oos"),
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
    broker = await engine._ensure_broker()

    if not getattr(broker, "is_paper", True):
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
