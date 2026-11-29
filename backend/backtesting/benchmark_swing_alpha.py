"""Run isolated purged-walk-forward swing-model ablations on the daily cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from intelligence.swing_alpha import (
    CORE_SWING_SYMBOLS,
    DAILY_CACHE_PATH,
    SWING_HOLDOUT_SESSIONS,
    train_and_evaluate_swing_alpha,
)

REPORT_PATH = DAILY_CACHE_PATH.with_name("swing_15d_ablations_report.json")
RIDGE_ALPHA_SWEEP = (500.0, 800.0, 1000.0, 1300.0, 1600.0)


def _unique_universe(
    historical_data: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    result = dict(historical_data)
    if "ETERNAL" in result:
        result.pop("ZOMATO", None)
    return result


def run_benchmark() -> dict[str, Any]:
    if not DAILY_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Daily Upstox cache is missing: {DAILY_CACHE_PATH}")
    cached = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))
    if not isinstance(cached, dict):
        raise ValueError(f"Daily Upstox cache has an invalid shape: {DAILY_CACHE_PATH}")
    universe = _unique_universe(cached)
    market = universe.get("NIFTY50")
    if not market:
        raise ValueError("Daily Upstox cache is missing NIFTY50 market context")

    equity_symbols = set(universe) - {"NIFTY50"}
    core_symbols = equity_symbols & set(CORE_SWING_SYMBOLS)
    if len(core_symbols) != len(CORE_SWING_SYMBOLS):
        missing = sorted(set(CORE_SWING_SYMBOLS) - core_symbols)
        raise ValueError(f"Core evaluation universe is incomplete: {', '.join(missing)}")
    unseen_symbols = equity_symbols - core_symbols
    core_data = {
        **{symbol: universe[symbol] for symbol in sorted(core_symbols)},
        "NIFTY50": market,
    }
    extra_data = {symbol: universe[symbol] for symbol in sorted(unseen_symbols)}
    full_data = {**universe}

    variants: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
        (
            "core37_absolute_ridge_800",
            {
                "target_mode": "absolute_return",
                "ridge_alpha": 800.0,
                "ensemble": False,
            },
            extra_data,
        ),
        (
            "full66_absolute_ridge_800",
            {
                "target_mode": "absolute_return",
                "ridge_alpha": 800.0,
                "ensemble": False,
            },
            None,
        ),
        (
            "full66_excess_ridge_500",
            {
                "target_mode": "cross_sectional_excess",
                "ridge_alpha": 500.0,
                "ensemble": False,
            },
            None,
        ),
        (
            "full66_excess_regime_inverse_vol_ridge_500",
            {
                "target_mode": "cross_sectional_excess",
                "ridge_alpha": 500.0,
                "ensemble": False,
                "regime_throttling": True,
                "inverse_volatility": True,
            },
            None,
        ),
        (
            "full66_excess_regime_inverse_vol_ridge_hgb_500",
            {
                "target_mode": "cross_sectional_excess",
                "ridge_alpha": 500.0,
                "ensemble": True,
                "regime_throttling": True,
                "inverse_volatility": True,
            },
            None,
        ),
    ]
    variants.extend(
        (
            f"full66_excess_regime_inverse_vol_ridge_{alpha:g}",
            {
                "target_mode": "cross_sectional_excess",
                "ridge_alpha": alpha,
                "ensemble": False,
                "regime_throttling": True,
                "inverse_volatility": True,
            },
            None,
        )
        for alpha in RIDGE_ALPHA_SWEEP
        if alpha != 500.0
    )

    results: dict[str, Any] = {}
    for variant_index, (name, options, extra) in enumerate(variants, start=1):
        print(f"[{variant_index}/{len(variants)}] Evaluating {name}", flush=True)
        data = core_data if name.startswith("core37_") else full_data
        report = train_and_evaluate_swing_alpha(
            data,
            holdout_sessions=SWING_HOLDOUT_SESSIONS,
            save_artifacts=False,
            extra_training_data=extra,
            **options,
        )
        results[name] = {
            "model_configuration": report["model_configuration"],
            "data_through": report["data_through"],
            "labeled_samples": report["labeled_samples"],
            "training_samples": report["training_samples"],
            "training_symbols_count": report["training_symbols_count"],
            "symbols_count": report["symbols_count"],
            "summary": report["summary"],
            "dev_folds": report["dev_folds"],
            "blind_holdout": report["blind_holdout"],
            "gates": report["gates"],
            "swing_oos_ready": report["swing_oos_ready"],
        }
        print(f"[{variant_index}/{len(variants)}] Completed {name}", flush=True)

    output = {
        "schema_version": 1,
        "evaluation_design": {
            "development_folds": 5,
            "blind_holdout_sessions": SWING_HOLDOUT_SESSIONS,
            "purge_sessions": 17,
            "candidate_promotion": "disabled",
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
                "training_samples": result["training_samples"],
                "symbols": result["symbols_count"],
                "net_profit": result["summary"]["combined_net_profit"],
                "profit_factor": result["summary"]["combined_profit_factor"],
                "holdout_net_profit": result["blind_holdout"]["mean_net_profit"],
                "holdout_profit_factor": result["blind_holdout"]["mean_profit_factor"],
                "holdout_period_pnl_95pct_ci": result["blind_holdout"]["period_pnl_95pct_ci"],
                "holdout_max_drawdown_pct": result["blind_holdout"]["worst_offset_max_drawdown_pct"],
                "swing_oos_ready": result["swing_oos_ready"],
            }
            for name, result in report["variants"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
