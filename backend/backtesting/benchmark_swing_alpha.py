"""Run survivorship-free, multi-capital & multi-horizon swing ablations on the daily cache."""

from __future__ import annotations

import json
from typing import Any

from backtesting.historical_constituents import fetch_missing_pit_constituents
from intelligence.swing_alpha import (
    DAILY_CACHE_PATH,
    SWING_HOLDOUT_SESSIONS,
    SWING_HORIZON_CANDIDATES,
    SWING_RIDGE_ALPHA,
    train_and_evaluate_swing_alpha,
)

REPORT_PATH = DAILY_CACHE_PATH.with_name("swing_15d_ablations_report.json")


def _unique_universe(
    historical_data: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    result = dict(historical_data)
    if "ETERNAL" in result:
        result.pop("ZOMATO", None)
    return result


def run_benchmark(*, allow_network_pit: bool = True) -> dict[str, Any]:
    if not DAILY_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Daily Upstox cache is missing: {DAILY_CACHE_PATH}")
    cached = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))
    if not isinstance(cached, dict):
        raise ValueError(f"Daily Upstox cache has an invalid shape: {DAILY_CACHE_PATH}")
    universe = _unique_universe(cached)
    universe, pit_meta = fetch_missing_pit_constituents(universe, allow_network=allow_network_pit)
    market = universe.get("NIFTY50")
    if not market:
        raise ValueError("Daily Upstox cache is missing NIFTY50 market context")

    equity_symbols = set(universe) - {"NIFTY50"}
    variants: list[tuple[str, dict[str, Any]]] = [
        (
            "pit_ridge_50k_rupee_cost_tuned",
            {
                "initial_capital": 50_000.0,
                "target_mode": "absolute_return",
                "ridge_alpha": None,
                "auto_tune": True,
                "ensemble": False,
                "regime_throttling": True,
                "inverse_volatility": True,
                "evaluate_horizons": True,
                "evaluate_capitals": True,
            },
        ),
        (
            "pit_ridge_500k_rupee_cost_tuned",
            {
                "initial_capital": 500_000.0,
                "target_mode": "absolute_return",
                "ridge_alpha": None,
                "auto_tune": True,
                "ensemble": False,
                "regime_throttling": True,
                "inverse_volatility": True,
                "evaluate_horizons": False,
                "evaluate_capitals": False,
            },
        ),
        (
            "pit_ridge_hgb_ensemble_500k",
            {
                "initial_capital": 500_000.0,
                "target_mode": "absolute_return",
                "ridge_alpha": SWING_RIDGE_ALPHA,
                "auto_tune": False,
                "ensemble": True,
                "regime_throttling": True,
                "inverse_volatility": True,
                "evaluate_horizons": False,
                "evaluate_capitals": False,
            },
        ),
    ]

    results: dict[str, Any] = {}
    for idx, (name, opts) in enumerate(variants, start=1):
        print(f"[{idx}/{len(variants)}] Evaluating {name}", flush=True)
        report = train_and_evaluate_swing_alpha(
            universe,
            holdout_sessions=SWING_HOLDOUT_SESSIONS,
            save_artifacts=False,
            pit_constituent_filter=True,
            **opts,
        )
        results[name] = {
            "holdout_policy": report["holdout_policy"],
            "pit_constituency_audit": report["pit_constituency_audit"],
            "model_configuration": report["model_configuration"],
            "data_through": report["data_through"],
            "labeled_samples": report["labeled_samples"],
            "symbols_count": report["symbols_count"],
            "summary": report["summary"],
            "dev_folds": report["dev_folds"],
            "blind_holdout": report["blind_holdout"],
            "capital_sensitivity": report.get("capital_sensitivity", []),
            "horizon_sensitivity": report.get("horizon_sensitivity", {}),
            "gates": report["gates"],
            "swing_oos_ready": report["swing_oos_ready"],
        }
        print(f"[{idx}/{len(variants)}] Completed {name}", flush=True)

    output = {
        "schema_version": 2,
        "evaluation_design": {
            "development_folds": 5,
            "immutable_holdout_start": "2026-01-01",
            "horizon_candidates": list(SWING_HORIZON_CANDIDATES),
            "cost_model": "rupee_dp_23_60_brokerage_statutory_and_20pct_stcg",
            "pit_audit": pit_meta,
            "artifacts_saved": False,
        },
        "cache_file": DAILY_CACHE_PATH.name,
        "cache_symbols": len(equity_symbols),
        "cache_as_of": max(
            str(candle["timestamp"])[:10]
            for candles in universe.values()
            for candle in candles
        ),
        "variants": results,
    }
    temporary_path = REPORT_PATH.with_suffix(REPORT_PATH.suffix + ".tmp")
    temporary_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    temporary_path.replace(REPORT_PATH)
    return output


def main() -> None:
    report = run_benchmark()
    compact = {
        "report_path": str(REPORT_PATH),
        "cache_symbols": report["cache_symbols"],
        "cache_as_of": report["cache_as_of"],
        "variants": {
            name: {
                "samples": result["labeled_samples"],
                "symbols": result["symbols_count"],
                "net_profit": result["summary"]["combined_net_profit"],
                "profit_factor": result["summary"]["combined_profit_factor"],
                "deflated_sharpe_ratio": result["summary"]["deflated_sharpe_ratio"],
                "minimum_viable_capital_inr": result["summary"]["minimum_viable_capital_inr"],
                "holdout_net_profit": result["blind_holdout"]["mean_net_profit"],
                "holdout_nifty50_bh": result["blind_holdout"]["benchmark_nifty50_buy_hold_profit"],
                "holdout_ew_bh": result["blind_holdout"]["benchmark_equal_weight_profit"],
                "holdout_max_drawdown_pct": result["blind_holdout"]["daily_mtm_max_drawdown_pct"],
                "capital_sensitivity": result["capital_sensitivity"],
                "horizon_sensitivity": result["horizon_sensitivity"],
                "swing_oos_ready": result["swing_oos_ready"],
            }
            for name, result in report["variants"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
