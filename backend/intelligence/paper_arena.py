"""
intelligence/paper_arena.py — Causal Paper-Money Arena & Online Self-Learning Trainer.

Evaluates the multi-model AI strictly out-of-sample on unseen real Upstox NSE bars using a
sandboxed PaperBroker (with real brokerage/commission & slippage), demonstrates Static AI vs
Adaptive Online-Learning AI side-by-side, runs real LLM post-mortems on closed mistakes,
and optionally warm-starts the persistent OnlineLearner from OOS experience without altering
the user's active live PaperBroker wallet.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.logging_config import get_logger
from trading.paper_broker import PaperBroker

logger = get_logger("intelligence.paper_arena")

DATA_DIR = Path(__file__).parent.parent / "data"
ARENA_REPORT_PATH = DATA_DIR / "paper_arena_report.json"

TRAILING_ACTIVATE_PCT = 5.5
TRAILING_LOCK_PCT = 2.2
PROTECTIVE_STOP_PCT = -7.5


def get_latest_paper_arena_report() -> dict[str, Any]:
    """Return the latest saved Paper-Money Arena simulation report."""
    if not ARENA_REPORT_PATH.is_file():
        return {"status": "not_run", "report": None}
    try:
        return {"status": "ok", "report": json.loads(ARENA_REPORT_PATH.read_text(encoding="utf-8"))}
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "error", "error": str(exc), "report": None}


def _summarize_trades(
    trades: list[dict[str, Any]],
    initial_capital: float,
    final_equity: float,
    equity_curve: list[float],
) -> dict[str, Any]:
    n = len(trades)
    pnls = [float(t["realized_pnl"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gw = sum(wins)
    gl = abs(sum(losses))
    pf = round(gw / gl, 2) if gl > 0 else (round(gw, 2) if gw > 0 else 0.0)
    win_rate = round(len(wins) / n * 100.0, 2) if n > 0 else 0.0

    peak = float(initial_capital)
    max_dd_pct = 0.0
    for eq in equity_curve:
        peak = max(peak, float(eq))
        if peak > 0:
            max_dd_pct = max(max_dd_pct, (peak - float(eq)) / peak * 100.0)

    net_pnl = round(final_equity - initial_capital, 2)
    ret_pct = round(net_pnl / max(1.0, initial_capital) * 100.0, 2)
    return {
        "initial_capital_inr": round(initial_capital, 2),
        "final_equity_inr": round(final_equity, 2),
        "net_profit_inr": net_pnl,
        "return_pct": ret_pct,
        "total_trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": win_rate,
        "profit_factor": pf,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "avg_trade_pnl_inr": round(sum(pnls) / n, 2) if n > 0 else 0.0,
    }


def _build_ohlc_lookup(historical_data: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, pd.Timestamp], dict[str, float]]:
    lookup: dict[tuple[str, pd.Timestamp], dict[str, float]] = {}
    for sym, bars in historical_data.items():
        sym_u = str(sym).upper()
        if sym_u in {"NIFTY50", "ZOMATO"} and "ETERNAL" in historical_data:
            if sym_u == "ZOMATO":
                continue
        for b in bars:
            ts = pd.to_datetime(b.get("timestamp"), errors="coerce")
            if pd.isna(ts):
                continue
            lookup[(sym_u, ts)] = {
                "open": float(b.get("open") or b.get("close") or 0.0),
                "high": float(b.get("high") or b.get("close") or 0.0),
                "low": float(b.get("low") or b.get("close") or 0.0),
                "close": float(b.get("close") or 0.0),
            }
    return lookup


async def _simulate_swing_arena_pass(
    *,
    panel_arena: pd.DataFrame,
    arena_dates: list[pd.Timestamp],
    ohlc_lookup: dict[tuple[str, pd.Timestamp], dict[str, float]],
    deep_pred_map: dict[tuple[str, pd.Timestamp], dict[str, Any]],
    initial_capital: float,
    adaptive: bool,
    run_llm_post_mortem: bool,
) -> dict[str, Any]:
    """Run one causal daily PaperBroker replay over unseen sessions (static vs adaptive online learning)."""
    from intelligence.online_learner import OnlineLearner
    from intelligence.swing_alpha import (
        SWING_CONVICTION_ENTRY_PCT,
        SWING_DELIVERY_RT_COST_PCT,
        SWING_HORIZON_SESSIONS,
        SWING_MAX_ENTRY_RSI,
        SWING_MAX_PER_SECTOR,
        SWING_MAX_POSITIONS,
        SWING_MAX_SMA20_DIST_PCT,
        SWING_REBALANCE_STEP,
        SWING_TOTAL_ALLOCATION_PCT,
    )

    broker = PaperBroker(initial_capital=initial_capital, market_mode="stocks", state_path=None)
    learner = OnlineLearner(persist=False) if adaptive else None
    if learner is not None:
        learner.reset(keep_llm_lessons=False)

    by_dt: dict[pd.Timestamp, pd.DataFrame] = {
        dt_val: grp.copy() for dt_val, grp in panel_arena.groupby("dt", sort=True)
    }

    open_meta: dict[str, dict[str, Any]] = {}
    closed_trades: list[dict[str, Any]] = []
    equity_curve: list[float] = [float(initial_capital)]
    vetoed_by_learner = 0
    vetoed_by_conformal = 0
    llm_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []

    rebalance_dates = set(arena_dates[::SWING_REBALANCE_STEP])
    n_tranches = SWING_HORIZON_SESSIONS // SWING_REBALANCE_STEP

    for session_idx, dt_val in enumerate(arena_dates):
        # 1. Mark-to-market & exit management against real unseen high/low/close bars
        for sym in list(open_meta.keys()):
            bar = ohlc_lookup.get((sym, dt_val))
            if bar is None or bar["close"] <= 0:
                continue
            broker.update_price(sym, bar["close"])
            meta = open_meta[sym]
            entry_px = meta["entry_price"]
            meta["peak_price"] = max(meta["peak_price"], bar["high"])
            peak_gain_pct = ((meta["peak_price"] - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0
            if adaptive and peak_gain_pct >= TRAILING_ACTIVATE_PCT:
                meta["trailing_active"] = True
                meta["trailing_stop"] = max(meta["trailing_stop"], entry_px * (1.0 + TRAILING_LOCK_PCT / 100.0))

            held = session_idx - meta["entry_idx"]
            exit_px: float | None = None
            reason: str | None = None

            if bar["low"] <= entry_px * (1.0 + PROTECTIVE_STOP_PCT / 100.0):
                sl_px = entry_px * (1.0 + PROTECTIVE_STOP_PCT / 100.0)
                exit_px = min(bar["open"], sl_px) if bar["open"] > 0 else sl_px
                reason = f"STOP_LOSS ({PROTECTIVE_STOP_PCT:.1f}%)"
            elif adaptive and meta["trailing_active"] and bar["low"] <= meta["trailing_stop"]:
                exit_px = min(bar["open"], meta["trailing_stop"]) if bar["open"] > 0 else meta["trailing_stop"]
                reason = f"TRAILING_PROFIT_LOCK (+{TRAILING_LOCK_PCT:.1f}%)"
            elif held >= SWING_HORIZON_SESSIONS:
                exit_px = bar["close"]
                reason = f"HORIZON_{SWING_HORIZON_SESSIONS}D"

            if exit_px is not None and reason is not None:
                sell_res = await broker.place_order(
                    ticker=sym,
                    direction="SELL",
                    quantity=meta["qty"],
                    order_type="MARKET",
                    price=exit_px,
                    tag="paper_arena_swing_exit",
                )
                if sell_res.get("status") == "FILLED":
                    realized = float(sell_res.get("realized_pnl") or 0.0)
                    cost_basis = entry_px * meta["qty"]
                    ret_pct = (realized / cost_basis * 100.0) if cost_basis > 0 else 0.0
                    rec_item = {
                        "symbol": sym,
                        "sector": meta["sector"],
                        "entry_date": meta["entry_date"],
                        "exit_date": str(dt_val)[:10],
                        "qty": meta["qty"],
                        "entry_price": round(entry_px, 2),
                        "exit_price": round(exit_px, 2),
                        "realized_pnl": round(realized, 2),
                        "realized_pct": round(ret_pct, 2),
                        "reason": reason,
                    }
                    closed_trades.append(rec_item)
                    if learner is not None:
                        out_rec = learner.record_outcome(
                            symbol=sym,
                            strategy="swing_cnc_arena",
                            sector=meta["sector"],
                            regime=meta["regime"],
                            entry_price=entry_px,
                            exit_price=exit_px,
                            realized_pnl=realized,
                            realized_pct=ret_pct,
                            predicted_swing_pct=meta["pred_swing"],
                            predicted_deep_pct=meta["pred_deep"],
                            reason=reason,
                            entry_features=meta["features"],
                        )
                        if realized < 0:
                            llm_candidates.append((out_rec, meta["features"]))
                    open_meta.pop(sym, None)

        # 2. Entry scan on staggered 5-session rebalance days
        if dt_val in rebalance_dates and dt_val in by_dt and session_idx + 2 < len(arena_dates):
            day_df = by_dt[dt_val].copy()
            if "ETERNAL" in set(day_df["symbol"].str.upper()):
                day_df = day_df[day_df["symbol"].str.upper() != "ZOMATO"].copy()

            w_swing, w_deep = learner.get_ensemble_weights() if learner is not None else (0.72, 0.28)
            mkt_up = float(day_df["mkt_above_sma200"].iloc[0]) >= 0.5
            mkt_vol = float(day_df["mkt_vol_20"].iloc[0])
            regime = "high_volatility" if mkt_vol >= 20.0 else ("trending" if mkt_up else "ranging")

            scored_candidates: list[dict[str, Any]] = []
            for _, row in day_df.iterrows():
                sym = str(row["symbol"]).upper()
                if sym in open_meta:
                    continue
                close_px = float(row["close"])
                if close_px <= 0:
                    continue
                pred_sw = float(row["base_pred_15d"])
                dp = deep_pred_map.get((sym, dt_val))
                pred_dp = float(dp["deep_pred_15d_pct"]) if dp else None

                if adaptive and pred_dp is not None:
                    blended = w_swing * pred_sw + w_deep * pred_dp
                else:
                    blended = pred_sw

                if adaptive and dp and dp.get("uncertainty_abstain"):
                    vetoed_by_conformal += 1
                    continue

                feats = {
                    "rsi14": float(row["rsi14"]),
                    "sma20_dist": float(row.get("sma20_dist", 0.0)),
                    "ret_20": float(row["ret_20"]),
                    "vol_ratio": float(row.get("vol_ratio", 1.0)),
                    "vol_20": float(row.get("vol_20", 1.5)),
                    "conformal_width_90_pct": float(dp["conformal_width_90_pct"]) if dp else 14.0,
                }
                size_mult = 1.0
                eff_pred = blended
                if learner is not None:
                    adj = learner.adjust_prediction(
                        symbol=sym,
                        sector=str(row["sector"]),
                        regime=regime,
                        features=feats,
                    )
                    if adj.get("cooldown_veto"):
                        vetoed_by_learner += 1
                        continue
                    eff_pred += float(adj.get("adjustment_pct", 0.0))
                    size_mult = float(adj.get("size_multiplier", 1.0))

                if (
                    float(row["rsi14"]) > SWING_MAX_ENTRY_RSI
                    or float(row.get("sma20_dist", 0.0)) > SWING_MAX_SMA20_DIST_PCT
                ):
                    continue
                if eff_pred >= SWING_CONVICTION_ENTRY_PCT:
                    scored_candidates.append({
                        "symbol": sym,
                        "sector": str(row["sector"]),
                        "close": close_px,
                        "eff_pred": eff_pred,
                        "pred_sw": pred_sw,
                        "pred_dp": pred_dp,
                        "size_mult": size_mult,
                        "feats": feats,
                    })

            scored_candidates.sort(key=lambda x: x["eff_pred"], reverse=True)
            acct = await broker.get_account()
            equity = float(acct.get("total_equity") or initial_capital)
            cash = float(acct.get("cash") or equity)
            slot_budget = equity * ((SWING_TOTAL_ALLOCATION_PCT / SWING_MAX_POSITIONS / max(n_tranches, 1)) / 100.0)

            sec_counts: dict[str, int] = {}
            picked_n = 0
            for cand in scored_candidates:
                if picked_n >= SWING_MAX_POSITIONS or cash < cand["close"] * 1.01:
                    break
                sec = cand["sector"]
                if sec_counts.get(sec, 0) >= SWING_MAX_PER_SECTOR:
                    continue
                eff_budget = slot_budget * cand["size_mult"]
                qty = int(eff_budget / cand["close"])
                if qty == 0 and cand["close"] <= equity * 0.10:
                    qty = 1
                if qty <= 0 or (qty * cand["close"] > equity * 0.15):
                    continue
                buy_res = await broker.place_order(
                    ticker=cand["symbol"],
                    direction="BUY",
                    quantity=qty,
                    order_type="MARKET",
                    price=cand["close"],
                    tag="paper_arena_swing_entry",
                )
                if buy_res.get("status") == "FILLED":
                    fill_px = float(buy_res.get("fill_price") or cand["close"])
                    open_meta[cand["symbol"]] = {
                        "entry_idx": session_idx,
                        "entry_date": str(dt_val)[:10],
                        "entry_price": fill_px,
                        "peak_price": fill_px,
                        "trailing_active": False,
                        "trailing_stop": 0.0,
                        "qty": qty,
                        "sector": sec,
                        "regime": regime,
                        "pred_swing": cand["pred_sw"],
                        "pred_deep": cand["pred_dp"],
                        "features": cand["feats"],
                    }
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    picked_n += 1
                    cash = float((await broker.get_account()).get("cash") or 0.0)

        acct_eod = await broker.get_account()
        equity_curve.append(float(acct_eod.get("total_equity") or initial_capital))

    # Liquidate remaining open positions cleanly at final arena date close
    last_dt = arena_dates[-1]
    for sym in list(open_meta.keys()):
        bar = ohlc_lookup.get((sym, last_dt))
        meta = open_meta[sym]
        exit_px = bar["close"] if (bar and bar["close"] > 0) else meta["entry_price"]
        sell_res = await broker.place_order(
            ticker=sym,
            direction="SELL",
            quantity=meta["qty"],
            order_type="MARKET",
            price=exit_px,
            tag="paper_arena_closeout",
        )
        if sell_res.get("status") == "FILLED":
            realized = float(sell_res.get("realized_pnl") or 0.0)
            cost_basis = meta["entry_price"] * meta["qty"]
            ret_pct = (realized / cost_basis * 100.0) if cost_basis > 0 else 0.0
            rec_item = {
                "symbol": sym,
                "sector": meta["sector"],
                "entry_date": meta["entry_date"],
                "exit_date": str(last_dt)[:10],
                "qty": meta["qty"],
                "entry_price": round(meta["entry_price"], 2),
                "exit_price": round(exit_px, 2),
                "realized_pnl": round(realized, 2),
                "realized_pct": round(ret_pct, 2),
                "reason": "ARENA_END_MARK",
            }
            closed_trades.append(rec_item)
            if learner is not None:
                out_rec = learner.record_outcome(
                    symbol=sym,
                    strategy="swing_cnc_arena",
                    sector=meta["sector"],
                    regime=meta["regime"],
                    entry_price=meta["entry_price"],
                    exit_price=exit_px,
                    realized_pnl=realized,
                    realized_pct=ret_pct,
                    predicted_swing_pct=meta["pred_swing"],
                    predicted_deep_pct=meta.get("pred_deep"),
                    reason="ARENA_END_MARK",
                    entry_features=meta["features"],
                )
                if realized < 0:
                    llm_candidates.append((out_rec, meta["features"]))
            open_meta.pop(sym, None)

    final_acct = await broker.get_account()
    final_eq = float(final_acct.get("total_equity") or initial_capital)
    equity_curve.append(final_eq)

    llm_lessons_generated: list[dict[str, Any]] = []
    if adaptive and learner is not None and run_llm_post_mortem and llm_candidates and "PYTEST_CURRENT_TEST" not in os.environ:
        worst_mistakes = sorted(llm_candidates, key=lambda x: float(x[0].get("realized_pnl", 0.0)))[:4]
        logger.info("Running LLM post-mortems on closed arena mistakes", count=len(worst_mistakes))
        for out_rec, feats in worst_mistakes:
            try:
                lesson = await asyncio.wait_for(learner.run_llm_post_mortem(out_rec, feats), timeout=20.0)
                if lesson:
                    llm_lessons_generated.append(lesson)
            except Exception as exc:
                logger.warning("Arena LLM post-mortem skipped", symbol=out_rec.get("symbol"), error=str(exc))
        logger.info("Completed arena LLM post-mortems", generated=len(llm_lessons_generated))

    stats = _summarize_trades(closed_trades, initial_capital, final_eq, equity_curve)
    return {
        "stats": stats,
        "vetoed_by_learner": vetoed_by_learner,
        "vetoed_by_conformal": vetoed_by_conformal,
        "final_learner_summary": learner.get_summary() if learner is not None else None,
        "llm_lessons_generated": llm_lessons_generated,
        "top_winners": sorted(closed_trades, key=lambda x: x["realized_pnl"], reverse=True)[:5],
        "worst_losers": sorted(closed_trades, key=lambda x: x["realized_pnl"])[:5],
        "_learner_instance": learner,
    }


def _run_intraday_unseen_arena(
    *,
    intraday_data: dict[str, list[dict[str, Any]]],
    initial_capital: float,
    ml_mode: str = "aggressive",
) -> dict[str, Any]:
    """Train a strictly causal 7-model ML Tribunal on first 75% of 30m bars and trade the final 25%."""
    import backtesting.engine as bt_eng
    from backtesting.train_ml import build_triple_barrier_dataset
    from intelligence.ml_filter import MLQualityFilter

    tr_slice: dict[str, list[dict[str, Any]]] = {}
    oos_slice: dict[str, list[dict[str, Any]]] = {}
    for sym, bars in intraday_data.items():
        if len(bars) < 80:
            continue
        sub = bars[-1600:] if len(bars) > 1600 else bars
        split_i = int(len(sub) * 0.70)
        tr_slice[sym] = sub[:split_i]
        oos_slice[sym] = sub[split_i:]

    if len(tr_slice) < 5 or len(oos_slice) < 5:
        return {"status": "skipped", "reason": "insufficient_intraday_bars"}

    train_tb = build_triple_barrier_dataset(tr_slice)
    if train_tb.empty or len(train_tb) < 200:
        return {"status": "skipped", "reason": "insufficient_triple_barrier_rows"}
    logger.info("Intraday arena triple-barrier built", rows=len(train_tb))

    with tempfile.TemporaryDirectory() as tmpdir:
        flt = MLQualityFilter(model_prefix="arena_intraday")
        flt.model_dir = Path(tmpdir)
        ok = flt.train_on_backtest_data(train_tb, mode=ml_mode, validation_fraction=0.2)
        if not ok:
            return {"status": "skipped", "reason": "causal_intraday_fit_failed"}
        logger.info("Intraday arena 7-model tribunal fit done", threshold=flt.approval_threshold)

        orig_flt = bt_eng.ml_filter
        bt_eng.ml_filter = flt
        try:
            res = bt_eng.run_backtest(
                oos_slice,
                use_phase1=True,
                use_ml_filter=True,
                initial_capital=initial_capital,
                market_trend_filter=True,
                top_k_per_bar=1,
                max_concurrent_positions=2,
                ml_threshold_override=max(0.40 if ml_mode == "aggressive" else 0.45, float(flt.approval_threshold)),
            )
            p1 = bt_eng.run_backtest(
                oos_slice,
                use_phase1=True,
                use_ml_filter=False,
                initial_capital=initial_capital,
            )
        finally:
            bt_eng.ml_filter = orig_flt

        return {
            "status": "ok",
            "ml_mode": ml_mode,
            "calibrated_threshold": float(flt.approval_threshold),
            "model_weights": dict(flt.model_weights),
            "phase1_baseline_net_profit_inr": round(float(p1.get("net_profit", 0.0)), 2),
            "phase1_baseline_trades": int(p1.get("total_trades", 0)),
            "ai_trades": int(res.get("total_trades", 0)),
            "ai_win_rate_pct": float(res.get("win_rate_pct", 0.0)),
            "ai_net_profit_inr": round(float(res.get("net_profit", 0.0)), 2),
            "ai_profit_factor": float(res.get("profit_factor", 0.0)),
            "ai_max_drawdown_inr": round(float(res.get("max_drawdown", 0.0)), 2),
            "capital_preserved_vs_phase1_inr": round(float(res.get("net_profit", 0.0)) - float(p1.get("net_profit", 0.0)), 2),
        }


def _write_arena_report(report: dict[str, Any]) -> None:
    """Atomically persist the paper-arena summary report to disk."""
    ARENA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ARENA_REPORT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    tmp.replace(ARENA_REPORT_PATH)


async def _run_intraday_arena_subprocess(
    initial_capital: float,
    ml_mode: str,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run Track B intraday 30m arena in a clean child process to avoid Windows OpenMP/LGBM thread contention."""
    backend_dir = Path(__file__).resolve().parent.parent
    script = (
        "import json, sys; "
        "from pathlib import Path; "
        "from intelligence.paper_arena import _run_intraday_unseen_arena, DATA_DIR; "
        "data = json.loads((DATA_DIR / 'historical_candles_90d.json').read_text(encoding='utf-8')); "
        "res = _run_intraday_unseen_arena(intraday_data=data, initial_capital=float(sys.argv[2]), ml_mode=sys.argv[3]); "
        "Path(sys.argv[1]).write_text(json.dumps(res, default=str), encoding='utf-8')"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "intraday_arena_result.json"
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            str(out_path),
            str(float(initial_capital)),
            str(ml_mode),
            cwd=str(backend_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            logger.warning("Track B intraday subprocess timed out", timeout_s=timeout_s)
            return {"status": "error", "reason": f"timeout_after_{int(timeout_s)}s"}

        if proc.returncode != 0 or not out_path.is_file():
            err_tail = (stderr_b or stdout_b or b"").decode("utf-8", errors="replace")[-400:]
            logger.warning(
                "Track B intraday subprocess failed",
                returncode=proc.returncode,
                tail=err_tail,
            )
            return {"status": "error", "reason": f"subprocess_exit_{proc.returncode}"}

        return json.loads(out_path.read_text(encoding="utf-8"))


async def run_paper_arena_simulation(
    *,
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    intraday_data: dict[str, list[dict[str, Any]]] | None = None,
    initial_capital: float = 20_000.0,
    arena_sessions: int = 120,
    deep_epochs: int = 8,
    run_llm_post_mortem: bool = True,
    warm_online_learner: bool = True,
    save_report: bool = True,
    ml_mode: str = "aggressive",
) -> dict[str, Any]:
    """Run causal paper-money self-play simulation & mistake-learning benchmark on unseen NSE sessions."""
    from intelligence.deep_quant_net import (
        SEQ_LOOKBACK,
        _fit_deep_model_on_slice,
        _predict_quantiles,
        build_swing_sequence_dataset,
    )
    from intelligence.online_learner import online_learner
    from intelligence.swing_alpha import (
        DAILY_CACHE_PATH,
        SWING_FEATURE_COLUMNS,
        SWING_PURGE_SESSIONS,
        _fit_swing_model,
        build_swing_panel,
    )

    t0 = time.monotonic()
    if historical_data is None:
        if not DAILY_CACHE_PATH.is_file():
            return {"status": "error", "error": f"Daily cache missing at {DAILY_CACHE_PATH}"}
        historical_data = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))

    if "ETERNAL" in historical_data and "ZOMATO" in historical_data:
        historical_data = {k: v for k, v in historical_data.items() if k != "ZOMATO"}

    panel_labeled = build_swing_panel(historical_data, include_targets=True)
    all_dates = sorted(panel_labeled["dt"].unique())
    if len(all_dates) < arena_sessions + SWING_PURGE_SESSIONS + 60:
        return {"status": "error", "error": f"Insufficient history ({len(all_dates)} sessions) for arena={arena_sessions}."}

    arena_start = all_dates[-arena_sessions]
    train_cutoff = all_dates[-arena_sessions - SWING_PURGE_SESSIONS]

    clean_tr = panel_labeled.dropna(subset=[*SWING_FEATURE_COLUMNS, "fwd_15d"]).copy()
    clean_tr = clean_tr[clean_tr["dt"] <= train_cutoff].copy()
    ridge_alpha = 400.0 if ml_mode == "aggressive" else 800.0
    causal_swing = await asyncio.to_thread(
        _fit_swing_model, clean_tr, "fwd_15d", ridge_alpha, True, "gpu_ensemble"
    )

    # Causal PyTorch TemporalAlphaPatchNet strictly trained before arena_start
    deep_pred_map: dict[tuple[str, pd.Timestamp], dict[str, Any]] = {}
    try:
        X_seq, y_seq, meta = await asyncio.to_thread(
            build_swing_sequence_dataset,
            panel_labeled,
            seq_len=SEQ_LOOKBACK,
            include_targets=True,
        )
        cal_dates = [d for d in all_dates if d <= train_cutoff][-90:]
        cal_start = cal_dates[0] if cal_dates else train_cutoff
        fit_cutoff_idx = max(0, all_dates.index(cal_start) - SWING_PURGE_SESSIONS)
        fit_cutoff = all_dates[fit_cutoff_idx]
        fit_mask = (meta["dt"] <= fit_cutoff).to_numpy()
        cal_mask = ((meta["dt"] >= cal_start) & (meta["dt"] <= train_cutoff)).to_numpy()
        arena_mask = (meta["dt"] >= arena_start).to_numpy()
        if fit_mask.sum() >= 150 and arena_mask.sum() >= 10:
            y_ex = meta["fwd_15d_excess"].clip(-25.0, 25.0).to_numpy(dtype=np.float32) if "fwd_15d_excess" in meta.columns else y_seq
            x_fit = X_seq[fit_mask]
            y_fit = y_seq[fit_mask]
            dt_fit = meta.loc[fit_mask, "dt"].to_numpy()
            ex_fit = y_ex[fit_mask]
            if len(x_fit) > 65_000:
                order_idx = np.argsort(dt_fit, kind="stable")[-65_000:]
                x_fit, y_fit, dt_fit, ex_fit = x_fit[order_idx], y_fit[order_idx], dt_fit[order_idx], ex_fit[order_idx]
            d_model, d_mean, d_std, _ = await asyncio.to_thread(
                _fit_deep_model_on_slice,
                x_fit,
                y_fit,
                dt_fit,
                y_excess_tr=ex_fit,
                epochs=max(2, int(deep_epochs)),
                label="paper_arena",
            )
            q90_adj = 2.5
            if cal_mask.sum() >= 20:
                c_preds = _predict_quantiles(d_model, X_seq[cal_mask], d_mean, d_std)
                c_y = y_seq[cal_mask]
                c_scores = np.maximum(c_preds[:, 0] - c_y, c_y - c_preds[:, 2])
                q_lvl = min(1.0, np.ceil((len(c_scores) + 1) * 0.90) / max(1, len(c_scores)))
                q90_adj = float(np.quantile(c_scores, q_lvl))

            a_preds = _predict_quantiles(d_model, X_seq[arena_mask], d_mean, d_std)
            a_meta = meta.loc[arena_mask].reset_index(drop=True)
            for idx_row, (p10, p50, p90) in zip(a_meta.itertuples(index=False), a_preds):
                conf_w = float((p90 + q90_adj) - (p10 - q90_adj))
                deep_pred_map[(str(idx_row.symbol).upper(), pd.Timestamp(idx_row.dt))] = {
                    "deep_pred_15d_pct": float(p50),
                    "conformal_width_90_pct": conf_w,
                    "uncertainty_abstain": bool(conf_w > 22.0),
                }
    except Exception as exc:
        logger.warning("Causal PyTorch DeepQuant arena fit skipped", error=str(exc))

    panel_full = build_swing_panel(historical_data, include_targets=False)
    panel_arena = panel_full[panel_full["dt"] >= arena_start].dropna(subset=SWING_FEATURE_COLUMNS).copy()
    panel_arena["base_pred_15d"] = causal_swing.predict(panel_arena[SWING_FEATURE_COLUMNS])
    arena_dates = sorted(panel_arena["dt"].unique())
    ohlc_lookup = _build_ohlc_lookup(historical_data)

    static_res = await _simulate_swing_arena_pass(
        panel_arena=panel_arena,
        arena_dates=arena_dates,
        ohlc_lookup=ohlc_lookup,
        deep_pred_map=deep_pred_map,
        initial_capital=initial_capital,
        adaptive=False,
        run_llm_post_mortem=False,
    )
    adaptive_res = await _simulate_swing_arena_pass(
        panel_arena=panel_arena,
        arena_dates=arena_dates,
        ohlc_lookup=ohlc_lookup,
        deep_pred_map=deep_pred_map,
        initial_capital=initial_capital,
        adaptive=True,
        run_llm_post_mortem=run_llm_post_mortem,
    )

    nifty_bars = [b for b in historical_data.get("NIFTY50", []) if pd.to_datetime(b.get("timestamp"), errors="coerce") >= arena_start]
    nifty_ret_pct = 0.0
    if len(nifty_bars) >= 2 and float(nifty_bars[0]["close"]) > 0:
        nifty_ret_pct = round(
            (float(nifty_bars[-1]["close"]) - float(nifty_bars[0]["close"])) / float(nifty_bars[0]["close"]) * 100.0,
            2,
        )

    # Warm persistent OnlineLearner strictly from causal OOS experience BEFORE Track B
    warmed_summary = None
    adapted_learner = adaptive_res.pop("_learner_instance", None)
    static_res.pop("_learner_instance", None)
    if warm_online_learner and adapted_learner is not None and "PYTEST_CURRENT_TEST" not in os.environ:
        src_sum = adapted_learner.get_summary()
        with online_learner._lock:
            st = online_learner._state
            st["adaptive_weights"] = dict(src_sum.get("adaptive_weights") or st["adaptive_weights"])
            st["model_ewma_sq_err"] = dict(src_sum.get("model_ewma_sq_err") or st["model_ewma_sq_err"])
            st["regime_stats"] = dict(src_sum.get("regime_stats") or st["regime_stats"])
            st["sector_stats"] = dict(src_sum.get("sector_stats") or st["sector_stats"])
            st["linear_residual_weights"] = list(adapted_learner._state.get("linear_residual_weights") or st["linear_residual_weights"])
            st["linear_residual_bias"] = float(adapted_learner._state.get("linear_residual_bias", 0.0))
            st["total_recorded_outcomes"] = int(src_sum.get("total_recorded_outcomes", 0))
            st["clean_outcomes_count"] = int(src_sum.get("clean_outcomes_count", 0))
            st["recent_mistakes"] = list(src_sum.get("recent_mistakes") or [])[-20:]
            online_learner._save()
        for lsn in adaptive_res.get("llm_lessons_generated") or []:
            online_learner.append_llm_lesson(lsn)
        warmed_summary = online_learner.get_summary()

    adapt_profit = float(adaptive_res["stats"]["net_profit_inr"])
    static_profit = float(static_res["stats"]["net_profit_inr"])
    report: dict[str, Any] = {
        "status": "ok",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.monotonic() - t0, 2),
        "arena_window": {
            "start": str(arena_dates[0])[:10],
            "end": str(arena_dates[-1])[:10],
            "sessions": len(arena_dates),
            "nifty50_benchmark_return_pct": nifty_ret_pct,
            "zero_leakage_purge_sessions": SWING_PURGE_SESSIONS,
        },
        "swing_paper_arena": {
            "static_baseline": static_res["stats"],
            "adaptive_ai": adaptive_res["stats"],
            "online_learning_improvement_inr": round(adapt_profit - static_profit, 2),
            "vs_nifty50_alpha_pct": round(float(adaptive_res["stats"]["return_pct"]) - nifty_ret_pct, 2),
            "vetoed_by_learner": adaptive_res["vetoed_by_learner"],
            "vetoed_by_conformal": adaptive_res["vetoed_by_conformal"],
            "learned_ensemble_weights": (adaptive_res.get("final_learner_summary") or {}).get("adaptive_weights"),
            "llm_lessons_generated": adaptive_res["llm_lessons_generated"],
            "top_winners": adaptive_res["top_winners"],
            "worst_losers": adaptive_res["worst_losers"],
        },
        "intraday_unseen_arena": {"status": "running", "reason": "track_b_pending"},
        "online_learner_warmed": bool(warmed_summary is not None),
    }

    if save_report and "PYTEST_CURRENT_TEST" not in os.environ:
        _write_arena_report(report)

    # Track B: Intraday 30m unseen replay when 30m data is available
    logger.info("Track A Swing Paper Arena completed; starting Track B Intraday 30m Arena")
    intraday_res: dict[str, Any] = {"status": "skipped", "reason": "no_intraday_cache"}
    intra_path = DATA_DIR / "historical_candles_90d.json"
    if intraday_data is not None:
        intraday_res = await asyncio.to_thread(
            _run_intraday_unseen_arena,
            intraday_data=intraday_data,
            initial_capital=initial_capital,
            ml_mode=ml_mode,
        )
    elif intra_path.is_file() and "PYTEST_CURRENT_TEST" not in os.environ:
        intraday_res = await _run_intraday_arena_subprocess(
            initial_capital=initial_capital,
            ml_mode=ml_mode,
        )

    report["intraday_unseen_arena"] = intraday_res
    report["duration_seconds"] = round(time.monotonic() - t0, 2)

    if save_report and "PYTEST_CURRENT_TEST" not in os.environ:
        _write_arena_report(report)

    return report
