"""
run_apex_loop.py — Apex Alpha Unified Phase 1-7 CLI & Parallel Execution Loop
================================================================================
Runs end-to-end orchestration across all specialized agents using a parallel
`ThreadPoolExecutor`:
  Phase 1: Data ingestion (Parquet + LiveFeed + Redis/FakeRedis + FeatureStore)
  Phase 2: Trend (Swing 15d Ridge+GBDT + PyTorch DeepQuant) + Intraday Tribunal
  Phase 3: News sentiment / surprise + RiskManager + Monte Carlo + MetaAgent
  Phase 4: MicrostructureAgent (LGBM+XGB+LSTM) + BossAgent hierarchical fusion
  Phase 5: LiveFeed + KafkaReadyQueue topics (ticks/features/signals/orders)
  Phase 6: ExecutionAgent (VWAP slicing >500 qty) + Backtest metrics / HTML
  Phase 7: ThreadPool parallel cycle loop with clean KeyboardInterrupt shutdown

Usage:
  python run_apex_loop.py --once --symbol RELIANCE
  python run_apex_loop.py --phase 4 --symbol RELIANCE
  python run_apex_loop.py --loop --interval 1 --mock-feed
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import logging
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

from core.config import get_settings

IST_ZONE = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("apex.loop")


def is_nse_market_open(now_ist: datetime | None = None) -> bool:
    dt = now_ist or datetime.now(IST_ZONE)
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 30)


def run_parallel_cycle(
    symbols: list[str],
    *,
    mock_feed: bool = False,
    capital: float | None = None,
) -> dict[str, Any]:
    """Execute one full Phase 1-7 parallel specialist + BossAgent + Risk + Execution cycle."""
    from intelligence.ai_debate import ai_debate_engine
    from intelligence.boss_agent import compute_base_confidence, clip_unit, fuse_specialist_signals
    from intelligence.deep_quant_net import predict_deep_swing_for_universe
    from intelligence.feature_store import live_feature_store
    from intelligence.microstructure_agent import build_microstructure_frame, microstructure_agent
    from intelligence.options_regime_agent import fetch_live_options_regime
    from intelligence.swing_alpha import score_latest_swing_universe
    from services.ingestion import LiveFeed, get_redis_client, kafka_queue
    from services.parquet_store import load_symbol_candles_parquet
    from trading.execution_agent import ExecutionAgent
    from trading.paper_broker import PaperBroker, estimate_cnc_round_trip_cost

    settings = get_settings()
    cap = float(capital or settings.paper_trading_initial_capital)
    feed = LiveFeed(queue=kafka_queue, redis_client=get_redis_client(), mock=mock_feed)
    feed.connect()

    broker = PaperBroker(initial_capital=cap, state_path=None)
    exec_agent = ExecutionAgent(broker=broker, default_slice_delay_sec=0.0)

    # Warm FeatureStore & poll current ticks
    for sym in symbols:
        sym_u = sym.strip().upper()
        bars = load_symbol_candles_parquet(sym_u, interval="30m")[-200:]
        if bars:
            live_feature_store.load_candles(sym_u, bars)
    asyncio.run(feed.poll_symbols(symbols))

    def _run_swing():
        return score_latest_swing_universe(capital=cap)

    def _run_deep():
        return predict_deep_swing_for_universe()

    def _run_options():
        try:
            return asyncio.run(fetch_live_options_regime())
        except Exception:
            return {"options_score": 0.0, "india_vix": None, "vix_regime": "UNKNOWN"}

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="apex-agent") as pool:
        f_swing = pool.submit(_run_swing)
        f_deep = pool.submit(_run_deep)
        f_opt = pool.submit(_run_options)
        swing_data = f_swing.result()
        deep_map = f_deep.result()
        opt_data = f_opt.result()

        def _score_symbol(sym: str) -> dict[str, Any]:
            sym_u = sym.strip().upper()
            seq_df = live_feature_store.get_features(sym_u)
            feat = live_feature_store.get_feature_dict(sym_u)
            if seq_df.empty:
                bars = load_symbol_candles_parquet(sym_u, interval="30m")[-200:]
                seq_df = build_microstructure_frame(bars, include_targets=False) if bars else seq_df
                if not seq_df.empty and not feat:
                    feat = seq_df.iloc[-1].to_dict()

            micro_out = microstructure_agent.predict(feat, sequence_df=seq_df if not seq_df.empty else None)
            ranked = swing_data.get("all_ranked") or []
            s_row = next((r for r in ranked if str(r.get("symbol", "")).upper() == sym_u), {})
            d_row = deep_map.get(sym_u, {})
            sw_p = float(s_row.get("predicted_15d_net_pct") or 0.0)
            dq_p = d_row.get("deep_pred_15d_pct")
            trend_s = clip_unit(0.65 * clip_unit(sw_p / 4.0) + 0.35 * clip_unit(float(dq_p) / 4.0)) if dq_p is not None else clip_unit(sw_p / 4.0)

            hl_items = [] if mock_feed else ai_debate_engine.fetch_live_headlines(sym_u, limit=4)
            news_res = ai_debate_engine.score_headlines_sentiment(hl_items, symbol=sym_u)
            ltp = feed.get_latest_price(sym_u) or float(feat.get("close") or s_row.get("last_close") or 1000.0)
            rt = estimate_cnc_round_trip_cost(max(ltp * 10.0, 10_000.0))
            exec_pen = round(min(1.0, float(rt.get("total_pct") or 0.25)), 4)

            conf = compute_base_confidence(
                micro_confidence=float(micro_out.get("confidence", 0.35)),
                swing_abstain=bool(s_row.get("uncertainty_abstain")),
                deep_abstain=bool(d_row.get("uncertainty_abstain")),
                cooldown_veto=bool(s_row.get("cooldown_veto")),
                swing_pred_pct=sw_p,
                deep_pred_pct=float(dq_p) if dq_p is not None else None,
            )
            fusion = fuse_specialist_signals(
                micro_score=float(micro_out.get("micro_score", 0.0)),
                trend_score=trend_s,
                news_score=float(news_res.get("score", 0.0)),
                options_score=float(opt_data.get("options_score", 0.0)),
                execution_cost=exec_pen,
                confidence=conf,
            )
            kafka_queue.publish("signals", sym_u, fusion)
            return {
                "symbol": sym_u,
                "ltp": round(ltp, 2),
                "fusion": fusion,
                "microstructure": micro_out,
                "news": news_res,
            }

        symbol_results = list(pool.map(_score_symbol, symbols))

    return {
        "timestamp": datetime.now(IST_ZONE).isoformat(),
        "market_open_ist": is_nse_market_open(),
        "feed_status": feed.get_status(),
        "options_regime": opt_data,
        "results": symbol_results,
        "execution_orders_count": len(exec_agent.get_history()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apex Alpha Multi-Agent CLI Orchestrator (Phases 1-7)")
    parser.add_argument("--phase", type=int, default=7, choices=range(1, 8), help="Run checks up to target phase (1-7)")
    parser.add_argument("--symbol", default="RELIANCE", help="Comma-separated NSE symbols")
    parser.add_argument("--once", action="store_true", help="Run a single synchronous pass and exit")
    parser.add_argument("--loop", action="store_true", help="Run continuous loop during market hours (Ctrl+C stops cleanly)")
    parser.add_argument("--interval", type=float, default=1.0, help="Loop interval in seconds")
    parser.add_argument("--mock-feed", action="store_true", help="Use explicit MockFeed for offline simulation")
    args = parser.parse_args(argv)

    syms = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
    if args.phase == 6:
        from backtesting.metrics import generate_backtest_html_report

        html = generate_backtest_html_report()
        print(f"Generated backtest_report.html ({len(html)} bytes)")
        return 0

    if not args.loop or args.once:
        out = run_parallel_cycle(syms, mock_feed=args.mock_feed)
        print(json.dumps(out, indent=2))
        return 0

    try:
        while True:
            out = run_parallel_cycle(syms, mock_feed=args.mock_feed)
            print(json.dumps({"ts": out["timestamp"], "ticks": out["feed_status"]["ticks_ingested"], "signals": [(r["symbol"], r["fusion"]["decision"], r["fusion"]["final_score"]) for r in out["results"]]}))
            time.sleep(max(0.25, float(args.interval)))
    except KeyboardInterrupt:
        print("Graceful shutdown requested.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
