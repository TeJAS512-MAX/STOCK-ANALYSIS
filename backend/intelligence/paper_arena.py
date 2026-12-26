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
    has_eternal = "ETERNAL" in historical_data
    for sym, bars in historical_data.items():
        sym_u = str(sym).upper()
        if sym_u == "NIFTY50" or (sym_u == "ZOMATO" and has_eternal):
            continue
        for b in bars:
            raw_ts = pd.to_datetime(b.get("timestamp"), utc=True, errors="coerce")
            if pd.isna(raw_ts):
                continue
            dt_val = raw_ts.tz_convert("Asia/Kolkata").normalize()
            lookup[(sym_u, dt_val)] = {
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
    """Run one causal daily PaperBroker replay (next-day OPEN, CNC+DP rupee fees, intraday-low DD, 20% STCG)."""
    from core.config import get_settings
    from intelligence.online_learner import OnlineLearner
    from intelligence.swing_alpha import (
        SWING_ENTRY_MAX_GAP_PCT,
        SWING_HORIZON_SESSIONS,
        SWING_MAX_ADDV_PARTICIPATION,
        SWING_MAX_PER_SECTOR,
        SWING_MAX_POSITION_PCT,
        SWING_MAX_POSITIONS,
        SWING_MIN_ADDV_INR,
        SWING_MIN_EDGE_BUFFER_PCT,
        SWING_REBALANCE_STEP,
        SWING_SLIPPAGE_BPS,
        SWING_TOTAL_ALLOCATION_PCT,
        _regime_allocation_pct,
        compute_swing_trade_cost_inr,
    )
    slip_frac = max(0.0, float(SWING_SLIPPAGE_BPS)) / 10_000.0

    stcg_rate = float(getattr(get_settings(), "stcg_tax_rate_pct", 20.0)) / 100.0
    broker = PaperBroker(initial_capital=initial_capital, market_mode="stocks", state_path=None)
    learner = OnlineLearner(persist=False, enabled=True) if adaptive else None
    if learner is not None:
        learner.reset(keep_llm_lessons=False)

    by_dt: dict[pd.Timestamp, pd.DataFrame] = {
        dt_val: grp.copy() for dt_val, grp in panel_arena.groupby("dt", sort=True)
    }

    med_addv = float(panel_arena["addv_20_inr"].median()) if "addv_20_inr" in panel_arena.columns else 0.0
    min_addv_req = SWING_MIN_ADDV_INR if med_addv >= 1e8 else 0.0

    open_meta: dict[str, dict[str, Any]] = {}
    pending_orders: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    equity_curve: list[float] = [float(initial_capital)]
    equity_low_curve: list[float] = [float(initial_capital)]
    vetoed_by_learner = 0
    vetoed_by_conformal = 0
    llm_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []

    rebalance_dates = set(arena_dates[::SWING_REBALANCE_STEP])
    n_tranches = max(1, SWING_HORIZON_SESSIONS // SWING_REBALANCE_STEP)
    slots_per_tranche = max(1, (SWING_MAX_POSITIONS + n_tranches - 1) // n_tranches)

    for session_idx, dt_val in enumerate(arena_dates):
        # 0. Fill prior session's pending rebalance signals at today's OPEN
        if pending_orders:
            acct_now = await broker.get_account()
            cash = float(acct_now.get("cash") or 0.0)
            eq_now = float(acct_now.get("total_equity") or initial_capital)
            for cand in pending_orders:
                sym = cand["symbol"]
                if sym in open_meta:
                    continue
                bar = ohlc_lookup.get((sym, dt_val))
                if bar is None or bar["open"] <= 0:
                    continue
                open_px = bar["open"]
                sig_close = float(cand["close"])
                if sig_close > 0 and abs(open_px / sig_close - 1.0) * 100.0 > SWING_ENTRY_MAX_GAP_PCT:
                    continue
                buy_px = open_px * (1.0 + slip_frac)
                eff_budget = min(cand["target_inr"], eq_now * (SWING_MAX_POSITION_PCT / 100.0))
                if min_addv_req > 0 and cand.get("addv", 0.0) > 0:
                    eff_budget = min(eff_budget, cand["addv"] * SWING_MAX_ADDV_PARTICIPATION)
                qty = int(eff_budget // buy_px) if buy_px > 0 else 0
                if qty <= 0 or qty * buy_px > cash * 0.96:
                    continue
                buy_res = await broker.place_order(
                    ticker=sym,
                    direction="BUY",
                    quantity=qty,
                    order_type="MARKET",
                    price=buy_px,
                    product="D",
                    tag="paper_arena_swing_entry",
                )
                if buy_res.get("status") == "FILLED":
                    fill_px = float(buy_res.get("fill_price") or open_px)
                    open_meta[sym] = {
                        "entry_idx": session_idx,
                        "entry_date": str(dt_val)[:10],
                        "entry_price": fill_px,
                        "peak_price": max(fill_px, bar["high"]),
                        "trailing_active": False,
                        "trailing_stop": 0.0,
                        "qty": qty,
                        "sector": cand["sector"],
                        "regime": cand["regime"],
                        "pred_swing": cand["pred_sw"],
                        "pred_deep": cand["pred_dp"],
                        "features": cand["feats"],
                    }
                    cash = float((await broker.get_account()).get("cash") or 0.0)
            pending_orders = []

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
            if peak_gain_pct >= TRAILING_ACTIVATE_PCT:
                meta["trailing_active"] = True
                meta["trailing_stop"] = max(meta["trailing_stop"], entry_px * (1.0 + TRAILING_LOCK_PCT / 100.0))

            held = session_idx - meta["entry_idx"] + 1
            exit_px: float | None = None
            reason: str | None = None

            hard_px = entry_px * (1.0 + PROTECTIVE_STOP_PCT / 100.0)
            if bar["open"] <= hard_px:
                exit_px, reason = bar["open"], f"GAP_HARD_STOP ({PROTECTIVE_STOP_PCT:.1f}%)"
            elif meta["trailing_active"] and bar["open"] <= meta["trailing_stop"]:
                exit_px, reason = bar["open"], f"GAP_TRAILING_LOCK (+{TRAILING_LOCK_PCT:.1f}%)"
            elif bar["low"] <= hard_px:
                exit_px, reason = hard_px, f"STOP_LOSS ({PROTECTIVE_STOP_PCT:.1f}%)"
            elif meta["trailing_active"] and bar["low"] <= meta["trailing_stop"]:
                exit_px, reason = meta["trailing_stop"], f"TRAILING_PROFIT_LOCK (+{TRAILING_LOCK_PCT:.1f}%)"
            elif held >= SWING_HORIZON_SESSIONS:
                exit_px, reason = bar["close"], f"HORIZON_{SWING_HORIZON_SESSIONS}D"

            if exit_px is not None and reason is not None:
                sell_px = max(0.01, float(exit_px) * (1.0 - slip_frac))
                sell_res = await broker.place_order(
                    ticker=sym,
                    direction="SELL",
                    quantity=meta["qty"],
                    order_type="MARKET",
                    price=sell_px,
                    product="D",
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

        # 2. Entry scan on staggered 5-session rebalance days (executes at next session OPEN)
        if dt_val in rebalance_dates and dt_val in by_dt and session_idx + 1 < len(arena_dates) and len(open_meta) < SWING_MAX_POSITIONS:
            day_df = by_dt[dt_val].copy()
            if "ETERNAL" in set(day_df["symbol"].str.upper()):
                day_df = day_df[day_df["symbol"].str.upper() != "ZOMATO"].copy()

            w_swing, w_deep = learner.get_ensemble_weights() if learner is not None else (1.0, 0.0)
            mkt_up = float(day_df["mkt_above_sma200"].iloc[0]) >= 0.5
            mkt_vol = float(day_df["mkt_vol_20"].iloc[0])
            deployed_pct = _regime_allocation_pct(1.0 if mkt_up else 0.0, mkt_vol)
            regime = "high_volatility" if mkt_vol >= 20.0 else ("trending" if mkt_up else "ranging")

            acct = await broker.get_account()
            equity = float(acct.get("total_equity") or initial_capital)
            slot_budget = equity * ((deployed_pct / SWING_MAX_POSITIONS) / 100.0)
            hurdle_pct = float(compute_swing_trade_cost_inr(slot_budget)["total_cost_pct"]) + SWING_MIN_EDGE_BUFFER_PCT
            if deployed_pct <= 0.0:
                slot_budget = 0.0
                hurdle_pct = 999.0

            scored_candidates: list[dict[str, Any]] = []
            for _, row in day_df.iterrows():
                sym = str(row["symbol"]).upper()
                if sym in open_meta:
                    continue
                close_px = float(row["close"])
                if close_px <= 0:
                    continue
                addv_val = float(row.get("addv_20_inr", 0.0) or 0.0)
                if min_addv_req > 0 and addv_val < min_addv_req:
                    continue
                pred_sw = float(row["base_pred_15d"])
                dp = deep_pred_map.get((sym, dt_val))
                pred_dp = float(dp["deep_pred_15d_pct"]) if dp else None

                blended = (w_swing * pred_sw + w_deep * pred_dp) if (adaptive and pred_dp is not None) else pred_sw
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

                if eff_pred >= hurdle_pct:
                    scored_candidates.append({
                        "symbol": sym,
                        "sector": str(row["sector"]),
                        "close": close_px,
                        "addv": addv_val,
                        "eff_pred": eff_pred,
                        "pred_sw": pred_sw,
                        "pred_dp": pred_dp,
                        "size_mult": size_mult,
                        "vol_20": max(float(row["vol_20"]), 0.5),
                        "regime": regime,
                        "feats": feats,
                    })

            scored_candidates.sort(key=lambda x: x["eff_pred"], reverse=True)
            open_slots = max(0, SWING_MAX_POSITIONS - len(open_meta))
            sec_counts: dict[str, int] = {}
            picked: list[dict[str, Any]] = []
            for cand in scored_candidates:
                if len(picked) >= min(slots_per_tranche, open_slots):
                    break
                sec = cand["sector"]
                if sec_counts.get(sec, 0) >= SWING_MAX_PER_SECTOR:
                    continue
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
                picked.append(cand)
            if picked and deployed_pct > 0.0:
                inv_v = np.array([1.0 / max(c["vol_20"], 0.5) for c in picked], dtype=float)
                weights = inv_v / inv_v.sum()
                tranche_budget = equity * (deployed_pct / 100.0) / n_tranches * (len(picked) / max(slots_per_tranche, 1))
                for w, cand in zip(weights, picked):
                    pending_orders.append({**cand, "target_inr": tranche_budget * float(w) * cand["size_mult"]})

        acct_eod = await broker.get_account()
        eod_close_eq = float(acct_eod.get("total_equity") or initial_capital)
        cash_eod = float(acct_eod.get("cash") or 0.0)
        low_mv = 0.0
        for sym_m, m_info in open_meta.items():
            bar_m = ohlc_lookup.get((sym_m, dt_val))
            low_px_m = bar_m["low"] if (bar_m and bar_m["low"] > 0) else m_info["entry_price"]
            low_mv += m_info["qty"] * low_px_m
        equity_curve.append(eod_close_eq)
        equity_low_curve.append(cash_eod + low_mv)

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
            product="D",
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
            open_meta.pop(sym, None)

    final_acct = await broker.get_account()
    pretax_final_eq = float(final_acct.get("total_equity") or initial_capital)
    pretax_net = pretax_final_eq - float(initial_capital)
    stcg_tax_inr = round(max(0.0, pretax_net) * stcg_rate, 2)
    after_tax_final_eq = pretax_final_eq - stcg_tax_inr

    equity_curve.append(after_tax_final_eq)
    equity_low_curve.append(after_tax_final_eq)

    llm_lessons_generated: list[dict[str, Any]] = []
    if adaptive and learner is not None and run_llm_post_mortem and llm_candidates and "PYTEST_CURRENT_TEST" not in os.environ:
        worst_mistakes = sorted(llm_candidates, key=lambda x: float(x[0].get("realized_pnl", 0.0)))[:4]
        for out_rec, feats in worst_mistakes:
            try:
                lesson = await asyncio.wait_for(learner.run_llm_post_mortem(out_rec, feats), timeout=20.0)
                if lesson:
                    llm_lessons_generated.append(lesson)
            except Exception:
                pass

    stats = _summarize_trades(closed_trades, initial_capital, after_tax_final_eq, equity_low_curve)
    stats["pretax_net_profit_inr"] = round(pretax_net, 2)
    stats["stcg_tax_inr"] = stcg_tax_inr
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


def _write_arena_report(report: dict[str, Any]) -> None:
    """Atomically persist the paper-arena summary report to disk."""
    ARENA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ARENA_REPORT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    tmp.replace(ARENA_REPORT_PATH)


async def run_paper_arena_simulation(
    *,
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    intraday_data: dict[str, list[dict[str, Any]]] | None = None,
    initial_capital: float = 50_000.0,
    arena_sessions: int = 120,
    deep_epochs: int = 8,
    run_llm_post_mortem: bool = False,
    warm_online_learner: bool = False,
    save_report: bool = True,
    ml_mode: str = "standard",
    holdout_start_date: str | None = "2026-01-01",
) -> dict[str, Any]:
    """Run causal PaperBroker replay on PIT NSE sessions and reconcile directly against chronological backtest."""
    from backtesting.historical_constituents import (
        NIFTY50_CONSTITUENT_WINDOWS,
        fetch_missing_pit_constituents,
        is_pit_constituent,
    )
    from core.config import get_settings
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
        SWING_MIN_EDGE_BUFFER_PCT,
        SWING_PURGE_SESSIONS,
        SWING_RIDGE_ALPHA,
        SWING_TOTAL_ALLOCATION_PCT,
        _fit_swing_model,
        _simulate_swing_portfolio_chronological,
        build_swing_panel,
    )

    t0 = time.monotonic()
    stcg_rate_pct = float(getattr(get_settings(), "stcg_tax_rate_pct", 20.0))
    if historical_data is None:
        if not DAILY_CACHE_PATH.is_file():
            return {"status": "error", "error": f"Daily cache missing at {DAILY_CACHE_PATH}"}
        historical_data = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))

    if "ETERNAL" in historical_data and "ZOMATO" in historical_data:
        historical_data = {k: v for k, v in historical_data.items() if k != "ZOMATO"}

    eval_syms = {s.upper() for s in historical_data if s.upper() != "NIFTY50"}
    apply_pit = len(eval_syms & set(NIFTY50_CONSTITUENT_WINDOWS)) >= 15
    if apply_pit:
        historical_data, _ = fetch_missing_pit_constituents(historical_data, allow_network=False)

    panel_labeled = build_swing_panel(historical_data, include_targets=True, pit_filter=apply_pit)
    if apply_pit and not panel_labeled.empty:
        panel_labeled = panel_labeled.loc[
            [is_pit_constituent(s, d, strict=True) for s, d in zip(panel_labeled["symbol"], panel_labeled["dt"])]
        ].copy()

    all_dates = sorted(panel_labeled["dt"].unique())
    use_cal_lock = False
    if holdout_start_date and all_dates:
        lock_ts = pd.Timestamp(holdout_start_date)
        sample_tz = getattr(pd.Timestamp(all_dates[0]), "tzinfo", None)
        if sample_tz is not None and lock_ts.tzinfo is None:
            lock_ts = lock_ts.tz_localize(sample_tz)
        elif sample_tz is None and lock_ts.tzinfo is not None:
            lock_ts = lock_ts.tz_localize(None)
        if sum(1 for d in all_dates if d >= lock_ts) >= 40 and sum(1 for d in all_dates if d < lock_ts) >= 100:
            use_cal_lock = True

    if use_cal_lock:
        pre_dates = [d for d in all_dates if d < lock_ts]
        arena_start = [d for d in all_dates if d >= lock_ts][0]
        train_cutoff = pre_dates[-min(len(pre_dates), SWING_PURGE_SESSIONS)]
    else:
        if len(all_dates) < arena_sessions + SWING_PURGE_SESSIONS + 60:
            return {"status": "error", "error": f"Insufficient history ({len(all_dates)} sessions) for arena={arena_sessions}."}
        arena_start = all_dates[-arena_sessions]
        train_cutoff = all_dates[-arena_sessions - SWING_PURGE_SESSIONS]

    clean_tr = panel_labeled.dropna(subset=[*SWING_FEATURE_COLUMNS, "fwd_15d"]).copy()
    clean_tr = clean_tr[(clean_tr["dt"] <= train_cutoff) & (clean_tr["label_end"] < arena_start)].copy()
    ridge_alpha = 400.0 if ml_mode == "aggressive" else SWING_RIDGE_ALPHA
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
        fit_mask = ((meta["dt"] <= fit_cutoff) & (meta["label_end"] < cal_start)).to_numpy()
        cal_mask = ((meta["dt"] >= cal_start) & (meta["dt"] <= train_cutoff) & (meta["label_end"] < arena_start)).to_numpy()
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

    panel_full = build_swing_panel(historical_data, include_targets=False, pit_filter=apply_pit)
    if apply_pit and not panel_full.empty:
        panel_full = panel_full.loc[
            [is_pit_constituent(s, d, strict=True) for s, d in zip(panel_full["symbol"], panel_full["dt"])]
        ].copy()
    panel_arena = panel_full[panel_full["dt"] >= arena_start].dropna(subset=SWING_FEATURE_COLUMNS).copy()
    panel_arena["base_pred_15d"] = causal_swing.predict(panel_arena[SWING_FEATURE_COLUMNS])
    panel_arena["pred_15d"] = panel_arena["base_pred_15d"]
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

    # Direct apples-to-apples backtest reconciliation over the exact same arena dates & panel
    bt_recon = _simulate_swing_portfolio_chronological(
        panel_arena,
        initial_capital=initial_capital,
        target_column="fwd_15d",
        entry_buffer_pct=SWING_MIN_EDGE_BUFFER_PCT,
        regime_throttling=True,
        inverse_volatility=True,
        sizing_mode="inverse_vol",
        total_allocation_pct=SWING_TOTAL_ALLOCATION_PCT,
        rebalance_offset=0,
        stcg_tax_rate_pct=stcg_rate_pct,
    )

    nifty_bars = [b for b in historical_data.get("NIFTY50", []) if pd.to_datetime(b.get("timestamp"), utc=True, errors="coerce") >= pd.Timestamp(arena_start).tz_convert("UTC")]
    nifty_ret_pct = 0.0
    if len(nifty_bars) >= 2 and float(nifty_bars[0]["close"]) > 0:
        nifty_ret_pct = round(
            (float(nifty_bars[-1]["close"]) - float(nifty_bars[0]["close"])) / float(nifty_bars[0]["close"]) * 100.0,
            2,
        )

    adapted_learner = adaptive_res.pop("_learner_instance", None)
    static_res.pop("_learner_instance", None)
    adapt_profit = float(adaptive_res["stats"]["net_profit_inr"])
    static_profit = float(static_res["stats"]["net_profit_inr"])
    bt_profit = float(bt_recon.get("net_profit") or 0.0)

    report: dict[str, Any] = {
        "status": "ok",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.monotonic() - t0, 2),
        "primary_mode": "static_zero_leakage",
        "pit_constituents_enabled": apply_pit,
        "arena_window": {
            "start": str(arena_dates[0])[:10],
            "end": str(arena_dates[-1])[:10],
            "sessions": len(arena_dates),
            "nifty50_benchmark_return_pct": nifty_ret_pct,
            "zero_leakage_purge_sessions": SWING_PURGE_SESSIONS,
        },
        "swing_paper_arena": {
            "static_baseline": static_res["stats"],
            "adaptive_ai_experimental": adaptive_res["stats"],
            "adaptive_ai": adaptive_res["stats"],
            "online_learning_improvement_inr": round(adapt_profit - static_profit, 2),
            "vs_nifty50_alpha_pct": round(float(static_res["stats"]["return_pct"]) - nifty_ret_pct, 2),
            "vetoed_by_learner": adaptive_res["vetoed_by_learner"],
            "vetoed_by_conformal": adaptive_res["vetoed_by_conformal"],
            "top_winners": static_res["top_winners"],
            "worst_losers": static_res["worst_losers"],
        },
        "backtest_reconciliation": {
            "arena_static_net_profit_inr": static_profit,
            "chronological_backtest_net_profit_inr": bt_profit,
            "profit_difference_inr": round(static_profit - bt_profit, 2),
            "arena_max_dd_pct": float(static_res["stats"]["max_drawdown_pct"]),
            "backtest_max_dd_pct": float(bt_recon.get("max_drawdown_pct") or 0.0),
            "arena_trades": int(static_res["stats"]["total_trades"]),
            "backtest_trades": int(bt_recon.get("trades") or 0),
        },
        "online_learner_warmed": False,
    }
    report["duration_seconds"] = round(time.monotonic() - t0, 2)

    if save_report and "PYTEST_CURRENT_TEST" not in os.environ:
        _write_arena_report(report)

    return report
