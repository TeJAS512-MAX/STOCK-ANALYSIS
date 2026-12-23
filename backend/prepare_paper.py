"""Prepare a private, candles-only ZIP or run a local research evaluation. No orders."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import tempfile
import zipfile

DATA = Path(__file__).resolve().parent / "data"
CACHE = DATA / "historical_candles_upstox_daily.json"
IST = timezone(timedelta(hours=5, minutes=30))


def clean_history(raw: dict, symbols: set[str], now: datetime) -> dict:
    """Rebuild the export from recognized ticker keys and numeric OHLCV only."""
    if not isinstance(raw, dict):
        raise ValueError("Expected a candle dictionary")
    result = {}
    for name in sorted(symbols):
        rows = raw.get(name)
        if not rows:
            continue
        days = {}
        for row in rows:
            stamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                raise ValueError("Missing candle timezone")
            day = stamp.astimezone(IST).replace(hour=0, minute=0, second=0, microsecond=0)
            if day + timedelta(hours=15, minutes=45) > now:
                continue
            prices = {key: float(row[key]) for key in ("open", "high", "low", "close", "volume")}
            if (not all(math.isfinite(v) for v in prices.values()) or prices["volume"] < 0
                    or prices["low"] <= 0 or prices["low"] > min(prices["open"], prices["close"])
                    or prices["high"] < max(prices["open"], prices["close"])):
                raise ValueError("Invalid OHLCV")
            if day in days and days[day] != prices:
                raise ValueError("Conflicting daily candles")
            days[day] = prices
        if days:
            result[name] = [{"timestamp": d.isoformat(), **days[d]} for d in sorted(days)]
    if "NIFTY50" not in result or len(result) < 2:
        raise ValueError("Missing benchmark or equity history")
    return result


def make_zip(history: dict, output: Path) -> None:
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / "candles.zip"
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(CACHE.name, json.dumps(history, allow_nan=False, separators=(",", ":")))
        temp.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Fetch daily history without overwriting the cache.")
    parser.add_argument("--evaluate", action="store_true", help="Run a research backtest without replacing the bot model.")
    args = parser.parse_args()
    from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_market_data_token

    if args.refresh or not CACHE.exists():
        if not get_market_data_token():
            print("No candle file or market data token. Configure Upstox locally. Never share the token.")
            return 2
        from backtesting.upstox_stock_history import fetch_upstox_daily_data
        print("Downloading daily prices from Upstox. No broker orders will be requested.")
        raw, meta = asyncio.run(fetch_upstox_daily_data(persist_cache=False))
        if meta.get("failed_symbols") or meta.get("failed_market_context"):
            print("Incomplete download. Check your local data connection and retry.")
            return 2
    else:
        raw = json.loads(CACHE.read_text(encoding="utf-8"))
    data = clean_history(raw, set(INSTRUMENT_KEYS) | {"NIFTY50"}, datetime.now(IST))
    output = DATA / "paper-candles.zip"
    make_zip(data, output)
    print(f"Created {output} with {len(data)} instruments through {data['NIFTY50'][-1]['timestamp'][:10]}.")
    if args.evaluate:
        from core.config import get_settings
        from intelligence.swing_alpha import train_and_evaluate_swing_alpha
        from intelligence.monte_carlo_agent import run_block_monte_carlo
        if get_settings().live_trading_enabled:
            print("Local evaluation requires LIVE_TRADING_ENABLED=false.")
            return 2
        report = train_and_evaluate_swing_alpha(data, save_artifacts=False, model_family="gpu_ensemble")
        metrics = report["summary"]
        diagnostics = {
            "schema_version": report["schema_version"],
            "run_id": report["run_id"],
            "holdout_policy": report["holdout_policy"],
            "holdout_progress": report["holdout_progress"],
            "data_through": report["data_through"],
            "failed_checks": [k for k, v in report["gates"].items() if v is not True],
            "metrics": {k: metrics[k] for k in ("combined_net_profit", "combined_profit_factor",
                        "deflated_sharpe_ratio", "dsr_probability", "worst_fold_max_drawdown_pct")},
            "stress": {k: run_block_monte_carlo(v, horizon_periods=50)
                       for k, v in report["stress_inputs"].items()},
        }
        path = DATA / "paper-diagnostics.json"
        path.write_text(json.dumps(diagnostics, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Research results saved to {path}. No active model was replaced.")
        print("Failed checks", diagnostics["failed_checks"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ImportError as exc:
        print("Install backend requirements in the project environment. Missing dependency", exc.name)
        raise SystemExit(2)
    except Exception as exc:
        # Broker and settings exceptions can include private information.
        print("Preparation failed.", type(exc).__name__, "Check the local settings and candle history.")
        raise SystemExit(2)
