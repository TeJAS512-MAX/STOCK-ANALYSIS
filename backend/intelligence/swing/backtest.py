"""Chronological daily-MTM swing simulator, benchmark, and offset-sensitivity runner."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core.experiment_config import SwingExperimentConfig, is_swing_entry_gap_acceptable, swing_batch_limits
from intelligence.swing.features import normalize_daily_candles as _normalize_daily_candles
from intelligence.swing.simulator import compute_hrp_weights

_CFG = SwingExperimentConfig()
SWING_HORIZON_SESSIONS = _CFG.horizon_sessions
SWING_REBALANCE_STEP = _CFG.rebalance_step
SWING_MAX_POSITIONS = _CFG.max_positions
SWING_MAX_PER_SECTOR = _CFG.max_per_sector
SWING_TOTAL_ALLOCATION_PCT = _CFG.total_allocation_pct
SWING_MIN_EDGE_BUFFER_PCT = _CFG.entry_edge_buffer_pct
SWING_TURNOVER_HYSTERESIS_PCT = _CFG.turnover_hysteresis_pct
SWING_MAX_POSITION_PCT = _CFG.max_position_pct
SWING_HARD_STOP_PCT = _CFG.hard_stop_pct
SWING_TRAILING_ARM_PCT = _CFG.trail_arm_pct
SWING_TRAILING_LOCK_PCT = _CFG.trail_lock_pct
SWING_ENTRY_MIN_GAP_PCT = _CFG.entry_min_gap_pct
SWING_ENTRY_MAX_GAP_PCT = _CFG.entry_max_gap_pct
SWING_TARGET_ANN_VOL_PCT = _CFG.target_ann_vol_pct
SWING_EXTREME_VOL_THRESHOLD_PCT = _CFG.extreme_vol_threshold_pct
SWING_DRAWDOWN_HALF_PCT = _CFG.drawdown_half_pct
SWING_DRAWDOWN_HALT_PCT = _CFG.drawdown_halt_pct
SWING_SLIPPAGE_BPS = 5.0
SWING_MIN_ADDV_INR = 50_000_000.0
SWING_MAX_ADDV_PARTICIPATION = 0.01


def _regime_allocation_pct(
    mkt_above_sma200: float,
    mkt_vol_20: float,
    *,
    max_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    target_ann_vol_pct: float = _CFG.target_ann_vol_pct,
    max_vol_pct: float = _CFG.extreme_vol_threshold_pct,
) -> float:
    from intelligence.swing_alpha import _regime_allocation_pct as _fn
    return _fn(
        mkt_above_sma200,
        mkt_vol_20,
        max_allocation_pct=max_allocation_pct,
        target_ann_vol_pct=target_ann_vol_pct,
        max_vol_pct=max_vol_pct,
    )


def compute_swing_trade_cost_inr(*args: Any, **kwargs: Any) -> dict[str, float]:
    from intelligence.swing_alpha import compute_swing_trade_cost_inr as _fn
    return _fn(*args, **kwargs)


def block_bootstrap_mean_ci(*args: Any, **kwargs: Any):
    from intelligence.swing_alpha import block_bootstrap_mean_ci as _fn
    return _fn(*args, **kwargs)


def _compute_nifty50_benchmark(
    historical_data: dict[str, list[dict[str, Any]]] | None,
    start_dt: Any,
    end_dt: Any,
    *,
    initial_capital: float = 50_000.0,
    slippage_bps: float = SWING_SLIPPAGE_BPS,
    stcg_tax_rate_pct: float = 20.0,
) -> dict[str, Any]:
    """Compute Nifty 50 buy-and-hold net profit, return %, max DD (using intraday lows), and Sharpe."""
    from backtesting.metrics import max_drawdown_pct, sharpe_ratio

    candles = (historical_data or {}).get("NIFTY50") or []
    df = _normalize_daily_candles(candles)
    if df.empty or start_dt is None or end_dt is None:
        return {
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "stcg_tax_inr": 0.0,
        }
    sub = df[(df["dt"] >= pd.Timestamp(start_dt)) & (df["dt"] <= pd.Timestamp(end_dt))].reset_index(drop=True)
    if len(sub) < 2:
        return {
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "stcg_tax_inr": 0.0,
        }

    entry_open = float(sub.iloc[0]["open"]) * (1.0 + slippage_bps / 10_000.0)
    exit_close = float(sub.iloc[-1]["close"]) * (1.0 - slippage_bps / 10_000.0)
    if entry_open <= 0 or exit_close <= 0:
        return {
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "stcg_tax_inr": 0.0,
        }

    from trading.paper_broker import compute_cnc_delivery_charges

    buy_charges = float(compute_cnc_delivery_charges("BUY", initial_capital, dp_applicable=False)["total_charges"])
    investable = max(0.0, float(initial_capital) - buy_charges)
    units = investable / entry_open

    close_curve = [float(initial_capital)]
    low_curve = [float(initial_capital)]
    peak = float(initial_capital)
    max_dd = 0.0
    for row in sub.itertuples(index=False):
        c_eq = units * float(row.close)
        l_eq = units * float(row.low)
        close_curve.append(c_eq)
        low_curve.append(l_eq)
        peak = max(peak, c_eq)
        if peak > 0:
            max_dd = max(max_dd, (peak - l_eq) / peak * 100.0)

    gross_exit = units * exit_close
    sell_charges = float(compute_cnc_delivery_charges("SELL", gross_exit, dp_applicable=True)["total_charges"])
    pretax_net = gross_exit - sell_charges - float(initial_capital)
    stcg_tax = max(0.0, pretax_net) * (max(0.0, float(stcg_tax_rate_pct)) / 100.0)
    after_tax_net = pretax_net - stcg_tax
    return {
        "net_profit": round(after_tax_net, 2),
        "pretax_net_profit": round(pretax_net, 2),
        "return_pct": round(after_tax_net / max(float(initial_capital), 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max(max_dd, max_drawdown_pct(close_curve)), 2),
        "sharpe_ratio": sharpe_ratio(close_curve, periods_per_year=252.0),
        "stcg_tax_inr": round(stcg_tax, 2),
    }


def _simulate_swing_portfolio_chronological(
    scored_df: pd.DataFrame,
    *,
    initial_capital: float = 50_000.0,
    equal_weight_benchmark: bool = False,
    target_column: str = "fwd_15d",
    entry_buffer_pct: float = SWING_MIN_EDGE_BUFFER_PCT,
    horizon_sessions: int = SWING_HORIZON_SESSIONS,
    rebalance_step: int = SWING_REBALANCE_STEP,
    rebalance_offset: int = 0,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    sizing_mode: str = "inverse_vol",
    turnover_hysteresis_pct: float = SWING_TURNOVER_HYSTERESIS_PCT,
    meta_label_min_prob: float = 0.50,
    conformal_abstain_width_pct: float = 22.0,
    fallback_mode: str = "cash",
    nifty_closes_by_dt: dict[pd.Timestamp, float] | None = None,
    max_entry_rsi: float | None = None,
    max_sma20_dist_pct: float | None = None,
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    max_positions: int = SWING_MAX_POSITIONS,
    max_per_sector: int = SWING_MAX_PER_SECTOR,
    max_position_pct: float = SWING_MAX_POSITION_PCT,
    hard_stop_pct: float = SWING_HARD_STOP_PCT,
    trail_arm_pct: float = SWING_TRAILING_ARM_PCT,
    trail_lock_pct: float = SWING_TRAILING_LOCK_PCT,
    target_ann_vol_pct: float = SWING_TARGET_ANN_VOL_PCT,
    drawdown_half_pct: float = SWING_DRAWDOWN_HALF_PCT,
    drawdown_halt_pct: float = SWING_DRAWDOWN_HALT_PCT,
    extreme_vol_pct: float = SWING_EXTREME_VOL_THRESHOLD_PCT,
    slippage_bps: float = SWING_SLIPPAGE_BPS,
    min_entry_gap_pct: float = SWING_ENTRY_MIN_GAP_PCT,
    max_entry_gap_pct: float = SWING_ENTRY_MAX_GAP_PCT,
    stcg_tax_rate_pct: float = 20.0,
    enforce_rupee_cost_hurdle: bool = True,
) -> dict[str, Any]:
    """Simulate chronological equity curve with daily MTM, stops, next-open fills, HRP, turnover hysteresis, meta/conformal gating, ETF fallback, rupee DP fees & 20% STCG."""
    import math
    from backtesting.metrics import calmar_ratio, sharpe_ratio, sortino_ratio
    from intelligence.swing.simulator import compute_hrp_weights
    from trading.paper_broker import compute_cnc_delivery_charges

    if scored_df.empty:
        return {
            "start": None,
            "end": None,
            "scored_sessions": 0,
            "net_profit": 0.0,
            "pretax_net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_inr": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "trades": 0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "total_charges_inr": 0.0,
            "total_stcg_tax_inr": 0.0,
            "skipped_unaffordable": 0,
            "skipped_cost_hurdle": 0,
            "skipped_liquidity": 0,
            "skipped_gap": 0,
            "skipped_meta_conformal": 0,
            "rolled_positions_count": 0,
            "daily_returns": [],
            "period_pnls": [],
            "excess_alpha_pct": [],
            "trade_pnls": [],
            "stop_exit_counts": {},
        }

    pred_col = "pred_15d" if "pred_15d" in scored_df.columns else (
        f"pred_{horizon_sessions}d" if f"pred_{horizon_sessions}d" in scored_df.columns else "pred_15d"
    )
    has_ohl = {"open", "high", "low"}.issubset(scored_df.columns)
    has_addv = "addv_20_inr" in scored_df.columns
    has_meta_prob = "meta_prob" in scored_df.columns
    has_conf_w = "conf_width_90" in scored_df.columns
    # Fixed ex-ante liquidity threshold; never infer it from future observations.
    effective_min_addv = SWING_MIN_ADDV_INR if has_addv else 0.0

    pivot_ret = None
    if sizing_mode == "hrp" and not equal_weight_benchmark and "ret_1" in scored_df.columns:
        try:
            pivot_ret = scored_df.pivot_table(index="dt", columns="symbol", values="ret_1", aggfunc="last")
        except Exception:
            pivot_ret = None

    # Pre-index OHLCV bars and cross-sectional rankings once per date
    ohlcv_by_dt: dict[pd.Timestamp, dict[str, tuple[float, float, float, float, float]]] = {}
    regimes = {}
    scored_by_dt: dict[pd.Timestamp, tuple[np.ndarray, ...]] = {}
    for raw_dt, grp in scored_df.groupby("dt", sort=True):
        dt_val = pd.Timestamp(raw_dt)
        ordered = grp.sort_values(pred_col, ascending=False)
        if "entry_regime" in ordered:
            regimes[dt_val] = dict(zip(ordered.symbol, ordered.entry_regime))
        syms_arr = ordered["symbol"].astype(str).str.upper().to_numpy()
        closes_arr = ordered["close"].to_numpy(float)
        opens_arr = ordered["open"].to_numpy(float) if has_ohl else closes_arr
        highs_arr = ordered["high"].to_numpy(float) if has_ohl else closes_arr
        lows_arr = ordered["low"].to_numpy(float) if has_ohl else closes_arr
        addv_arr = ordered["addv_20_inr"].to_numpy(float) if has_addv else np.full(len(ordered), 1e10)
        preds_arr = ordered[pred_col].to_numpy(float)
        if not equal_weight_benchmark and "trend_entry_allowed" in ordered:
            # The entry loop skips nonfinite scores. Do not drop OHLC bars for held stocks.
            preds_arr = np.where(ordered["trend_entry_allowed"].fillna(False), preds_arr, np.nan)
        secs_arr = ordered["sector"].astype(str).to_numpy()
        vols_arr = ordered["vol_20"].to_numpy(float)
        rsi_arr = ordered["rsi14"].to_numpy(float) if "rsi14" in ordered.columns else np.full(len(ordered), 50.0)
        sma20_arr = ordered["sma20_dist"].to_numpy(float) if "sma20_dist" in ordered.columns else np.zeros(len(ordered))
        meta_arr = ordered["meta_prob"].to_numpy(float) if has_meta_prob else np.ones(len(ordered))
        cw_arr = ordered["conf_width_90"].to_numpy(float) if has_conf_w else np.zeros(len(ordered))
        fwd_col = target_column if target_column in ordered.columns else "fwd_15d"
        fwds_arr = ordered[fwd_col].to_numpy(float) if fwd_col in ordered.columns else np.zeros(len(ordered))
        univ_mean = float(np.nanmean(fwds_arr)) if len(fwds_arr) else 0.0
        mkt_up = float(ordered["mkt_above_sma200"].iloc[0])
        mkt_v = float(ordered["mkt_vol_20"].iloc[0])

        day_bars: dict[str, tuple[float, float, float, float, float]] = {}
        for s_u, o_p, h_p, l_p, c_p, a_v in zip(syms_arr, opens_arr, highs_arr, lows_arr, closes_arr, addv_arr):
            day_bars[str(s_u)] = (float(o_p), float(h_p), float(l_p), float(c_p), float(a_v))
        ohlcv_by_dt[dt_val] = day_bars
        scored_by_dt[dt_val] = (
            syms_arr, preds_arr, secs_arr, vols_arr, rsi_arr, sma20_arr,
            closes_arr, addv_arr, fwds_arr, meta_arr, cw_arr, univ_mean, mkt_up, mkt_v,
        )

    dates = sorted(ohlcv_by_dt.keys())
    if not dates:
        return {"start": None, "end": None, "scored_sessions": 0, "net_profit": 0.0}

    n_tranches, slots_per_tranche = swing_batch_limits(max_positions, horizon_sessions, rebalance_step)
    if equal_weight_benchmark:
        slots_per_tranche = len(scored_df["symbol"].unique())
    stcg_rate = max(0.0, float(stcg_tax_rate_pct)) / 100.0
    slip_frac = max(0.0, float(slippage_bps)) / 10_000.0
    apply_stops = not equal_weight_benchmark

    cash = float(initial_capital)
    cum_realized_pretax = 0.0
    tax_reserve = 0.0
    total_charges_inr = 0.0
    positions: list[dict[str, Any]] = []
    pending_orders: list[dict[str, Any]] = []
    last_marks: dict[str, float] = {}
    etf_units = 0.0
    etf_basis = 0.0
    last_etf_px = 0.0

    peak_eq = float(initial_capital)
    max_dd_inr = 0.0
    max_dd_pct = 0.0
    cur_dd_pct = 0.0
    daily_close_curve: list[float] = [float(initial_capital)]
    period_pnls: list[float] = []
    period_equity_start = float(initial_capital)
    excess_alphas: list[float] = []
    trade_pnls: list[float] = []
    by_regime = {}
    stop_counts: dict[str, int] = {}
    skipped_unaffordable = 0
    skipped_cost_hurdle = 0
    skipped_liquidity = 0
    skipped_gap = 0
    skipped_meta_conformal = 0
    rolled_positions_count = 0

    def _sell_etf(units_to_sell: float, px: float) -> None:
        nonlocal cash, etf_units, etf_basis, cum_realized_pretax, tax_reserve, total_charges_inr
        if units_to_sell <= 0 or etf_units <= 0 or px <= 0:
            return
        u = min(units_to_sell, etf_units)
        frac = u / etf_units
        exec_px = px * (1.0 - slip_frac)
        notional = u * exec_px
        chg = float(compute_cnc_delivery_charges("SELL", notional, dp_applicable=True)["total_charges"])
        total_charges_inr += chg
        basis_slice = etf_basis * frac
        etf_basis -= basis_slice
        etf_units -= u
        pretax = (notional - chg) - basis_slice
        cum_realized_pretax += pretax
        new_tax = max(0.0, cum_realized_pretax) * stcg_rate
        tax_delta = new_tax - tax_reserve
        tax_reserve = new_tax
        cash += (notional - chg) - tax_delta

    def _close_position(pos: dict[str, Any], raw_exit_px: float, reason: str, dt_exit: pd.Timestamp) -> float:
        nonlocal cash, cum_realized_pretax, tax_reserve, total_charges_inr
        exec_exit = max(0.01, float(raw_exit_px) * (1.0 - slip_frac))
        sell_notional = float(pos["qty"]) * exec_exit
        sell_charges = (
            round(sell_notional * 0.0011, 2)
            if equal_weight_benchmark
            else float(compute_cnc_delivery_charges("SELL", sell_notional, dp_applicable=True)["total_charges"])
        )
        total_charges_inr += sell_charges
        net_proceeds = sell_notional - sell_charges
        trade_pretax = net_proceeds - (pos["entry_notional"] + pos["buy_charges"])
        cum_realized_pretax += trade_pretax
        new_tax_reserve = max(0.0, cum_realized_pretax) * stcg_rate
        tax_delta = new_tax_reserve - tax_reserve
        tax_reserve = new_tax_reserve
        cash += net_proceeds - tax_delta
        trade_after_tax = trade_pretax - tax_delta
        trade_pnls.append(round(trade_after_tax, 2))
        if pos.get("entry_regime"):
            by_regime.setdefault(pos["entry_regime"], []).append(round(trade_after_tax, 2))
        stop_counts[reason] = stop_counts.get(reason, 0) + 1
        return trade_after_tax

    # Close-only ETF data cannot support executable next-open orders.
    # Disable this experimental strategy until timestamped ETF execution data exists.
    use_etf_fallback = False
    if fallback_mode != "cash":
        raise ValueError("Only cash fallback is supported until ETF execution timing is validated")

    for idx, dt_val in enumerate(dates):
        bars = ohlcv_by_dt[dt_val]
        for sym_k, bar_v in bars.items():
            last_marks[sym_k] = bar_v[3]
        if use_etf_fallback and nifty_closes_by_dt:
            last_etf_px = float(nifty_closes_by_dt.get(dt_val) or last_etf_px)

        # 1. Execute scheduled next-day OPEN entries (liquidate idle Nifty ETF if needed)
        if pending_orders:
            # Do not fund opening stock orders with an ETF sale at today's close.
            # Only already-settled simulated cash is available for opening entries.
            for order in pending_orders:
                sym = order["symbol"]
                bar = bars.get(sym)
                if bar is None:
                    continue
                open_px, _, _, _, _ = bar
                addv_val = float(order["signal_addv"])
                if open_px <= 0:
                    continue
                sig_close = float(order["sig_close"])
                if not equal_weight_benchmark and sig_close > 0:
                    if not is_swing_entry_gap_acceptable(
                        open_px,
                        sig_close,
                        min_gap_pct=min_entry_gap_pct,
                        max_gap_pct=max_entry_gap_pct,
                    ):
                        skipped_gap += 1
                        continue
                exec_buy = open_px * (1.0 + slip_frac)
                alloc = min(float(order["target_inr"]), cash * 0.98)
                if alloc <= 0:
                    continue
                if not equal_weight_benchmark and addv_val > 0 and alloc > addv_val * SWING_MAX_ADDV_PARTICIPATION:
                    alloc = addv_val * SWING_MAX_ADDV_PARTICIPATION
                if equal_weight_benchmark:
                    qty_f = alloc / exec_buy
                    if qty_f <= 0:
                        continue
                    qty: float = qty_f
                else:
                    qty_i = int(alloc // exec_buy)
                    if target_column == "exit_net" and qty_i:
                        from trading.paper_coordinator import affordable_quantity
                        qty_i = affordable_quantity(open_px, alloc, qty_i)
                    if qty_i < 1:
                        skipped_unaffordable += 1
                        continue
                    qty = float(qty_i)
                buy_notional = qty * exec_buy
                buy_charges = (
                    round(buy_notional * 0.0011, 2)
                    if equal_weight_benchmark
                    else float(compute_cnc_delivery_charges("BUY", buy_notional, dp_applicable=False)["total_charges"])
                )
                if buy_notional + buy_charges > cash:
                    if not equal_weight_benchmark:
                        qty_i = int(max(0.0, (cash - buy_charges)) // exec_buy)
                        if qty_i < 1:
                            skipped_unaffordable += 1
                            continue
                        qty = float(qty_i)
                        buy_notional = qty * exec_buy
                        buy_charges = float(compute_cnc_delivery_charges("BUY", buy_notional, dp_applicable=False)["total_charges"])
                    else:
                        buy_notional = max(0.0, cash / 1.0011)
                        buy_charges = round(buy_notional * 0.0011, 2)
                        qty = buy_notional / exec_buy if exec_buy > 0 else 0.0
                if qty <= 0 or buy_notional + buy_charges > cash:
                    continue
                if not equal_weight_benchmark and enforce_rupee_cost_hurdle:
                    cost = compute_swing_trade_cost_inr(buy_notional, slippage_bps=slippage_bps)
                    if order["forecast"] <= cost["total_cost_pct"] + float(entry_buffer_pct):
                        skipped_cost_hurdle += 1
                        continue
                cash -= (buy_notional + buy_charges)
                total_charges_inr += buy_charges
                positions.append({
                    "symbol": sym,
                    "sector": order["sector"],
                    "entry_regime": order.get("entry_regime"),
                    "qty": qty,
                    "entry_px": exec_buy,
                    "entry_notional": buy_notional,
                    "buy_charges": buy_charges,
                    "entry_idx": idx,
                    "peak_high": max(open_px, exec_buy),
                    "trail_active": False,
                })
            pending_orders = []

        # A scheduled close exit may only use scores already known before this bar.
        today_score_map: dict[str, float] = {}
        top_today_score = -999.0
        if turnover_hysteresis_pct > 0 and idx > 0 and dates[idx - 1] in scored_by_dt:
            s_tuple = scored_by_dt[dates[idx - 1]]
            today_score_map = {str(s): float(p) for s, p in zip(s_tuple[0], s_tuple[1])}
            top_today_score = float(s_tuple[1][0]) if len(s_tuple[1]) else -999.0

        # 2. Daily intraday & gap stop / trailing-lock / horizon exit checks (+ turnover control)
        surviving: list[dict[str, Any]] = []
        is_final_day = idx == len(dates) - 1
        for pos in positions:
            sym = pos["symbol"]
            bar = bars.get(sym)
            if bar is None:
                if is_final_day:
                    _close_position(pos, last_marks.get(sym, pos["entry_px"]), "FINAL_CLOSE", dt_val)
                else:
                    surviving.append(pos)
                continue
            o_px, h_px, l_px, c_px, _ = bar
            held_sessions = idx - int(pos["entry_idx"]) + 1
            exit_px: float | None = None
            exit_reason = ""

            if pos.pop("exit_on_open", False):
                exit_px, exit_reason = o_px, "NEXT_OPEN_TRAILING_STOP"
            elif apply_stops:
                hard_px = pos["entry_px"] * (1.0 - hard_stop_pct / 100.0)
                lock_px = pos["entry_px"] * (1.0 + trail_lock_pct / 100.0)
                if o_px <= hard_px:
                    exit_px, exit_reason = o_px, "GAP_HARD_STOP"
                elif pos["trail_active"] and o_px <= lock_px:
                    exit_px, exit_reason = o_px, "GAP_TRAILING_STOP"
                elif l_px <= hard_px:
                    exit_px, exit_reason = hard_px, "INTRADAY_HARD_STOP"
                elif pos["trail_active"] and l_px <= lock_px:
                    exit_px, exit_reason = lock_px, "INTRADAY_TRAILING_STOP"
                else:
                    pos["peak_high"] = max(pos["peak_high"], h_px)
                    if (pos["peak_high"] / pos["entry_px"] - 1.0) * 100.0 >= trail_arm_pct:
                        pos["trail_active"] = True
                        if c_px <= lock_px:
                            pos["exit_on_open"] = True

            if exit_px is None and not is_final_day and held_sessions >= horizon_sessions:
                if not pos.get("exit_on_open") and turnover_hysteresis_pct > 0 and sym in today_score_map:
                    inc_sc = today_score_map[sym]
                    if inc_sc > 0.5 and inc_sc >= (top_today_score - turnover_hysteresis_pct):
                        pos["entry_idx"] = idx
                        rolled_positions_count += 1
                        surviving.append(pos)
                        continue
                exit_px, exit_reason = c_px, "HORIZON_EXIT"
            elif exit_px is None and is_final_day:
                exit_px, exit_reason = c_px, "FINAL_CLOSE"

            if exit_px is not None:
                _close_position(pos, exit_px, exit_reason, dt_val)
            else:
                surviving.append(pos)
        positions = surviving

        if is_final_day and use_etf_fallback and etf_units > 0 and last_etf_px > 0:
            _sell_etf(etf_units, last_etf_px)

        # 3. Daily Mark-to-Market (close AND intraday low equity)
        mv_close = etf_units * last_etf_px if (use_etf_fallback and etf_units > 0 and last_etf_px > 0) else 0.0
        mv_low = mv_close
        for pos in positions:
            bar = bars.get(pos["symbol"])
            mark_c = bar[3] if bar is not None else last_marks.get(pos["symbol"], pos["entry_px"])
            mark_l = bar[2] if bar is not None else mark_c
            mv_close += pos["qty"] * mark_c
            mv_low += pos["qty"] * mark_l
        eq_close = cash + mv_close
        eq_low = cash + mv_low
        daily_close_curve.append(eq_close)
        peak_eq = max(peak_eq, eq_close)
        dd_low = max(0.0, peak_eq - eq_low)
        max_dd_inr = max(max_dd_inr, dd_low)
        if peak_eq > 0:
            cur_dd_pct = max(0.0, (peak_eq - eq_close) / peak_eq * 100.0)
            max_dd_pct = max(max_dd_pct, (dd_low / peak_eq) * 100.0)

        if idx > 0 and (idx % rebalance_step == rebalance_offset or is_final_day):
            period_pnls.append(round(eq_close - period_equity_start, 2))
            period_equity_start = eq_close

        # 4. Queue next-day OPEN entries on scheduled rebalance dates
        if (
            not is_final_day
            and (idx % rebalance_step == rebalance_offset)
            and dt_val in scored_by_dt
            and len(positions) < (len(scored_df["symbol"].unique()) * 2 if equal_weight_benchmark else max_positions)
        ):
            (
                syms_arr, preds_arr, secs_arr, vols_arr, rsi_arr, sma20_arr,
                closes_arr, addv_arr, fwds_arr, meta_arr, cw_arr, univ_mean, mkt_up, mkt_v,
            ) = scored_by_dt[dt_val]

            deployed_pct = (
                _regime_allocation_pct(
                    mkt_up,
                    mkt_v,
                    max_allocation_pct=float(total_allocation_pct),
                    target_ann_vol_pct=float(target_ann_vol_pct),
                    max_vol_pct=float(extreme_vol_pct),
                )
                if regime_throttling
                else float(total_allocation_pct)
            )
            if not equal_weight_benchmark:
                if cur_dd_pct >= float(drawdown_halt_pct):
                    deployed_pct = 0.0
                elif cur_dd_pct >= float(drawdown_half_pct):
                    deployed_pct *= 0.5
                elif not regime_throttling and (inverse_volatility or sizing_mode == "hrp") and mkt_v > 0:
                    vol_scale = min(1.0, float(target_ann_vol_pct) / max(mkt_v, 1.0))
                    deployed_pct *= max(0.5, vol_scale)

            held_syms = {p["symbol"] for p in positions}
            open_slots_left = max(0, max_positions - len(positions)) if not equal_weight_benchmark else len(syms_arr)
            n_pick_cap = min(slots_per_tranche, open_slots_left) if not equal_weight_benchmark else len(syms_arr)

            if deployed_pct > 0 and n_pick_cap > 0:
                nominal_slot_inr = eq_close * (deployed_pct / 100.0) / max(1, n_tranches * slots_per_tranche if not equal_weight_benchmark else len(syms_arr))
                cost_info = compute_swing_trade_cost_inr(nominal_slot_inr, slippage_bps=slippage_bps)
                min_hurdle_pct = (cost_info["total_cost_pct"] + float(entry_buffer_pct)) if enforce_rupee_cost_hurdle else float(entry_buffer_pct)

                sec_counts: dict[str, int] = {}
                for position in positions:
                    sector = position["sector"]
                    sec_counts[sector] = sec_counts.get(sector, 0) + 1
                picked_indices: list[int] = []
                for c_i in range(len(syms_arr)):
                    sym_u = str(syms_arr[c_i])
                    if not equal_weight_benchmark and sym_u in held_syms:
                        continue
                    if not equal_weight_benchmark:
                        if effective_min_addv > 0 and float(addv_arr[c_i]) < effective_min_addv:
                            skipped_liquidity += 1
                            continue
                        if max_entry_rsi is not None and float(rsi_arr[c_i]) > max_entry_rsi:
                            continue
                        if max_sma20_dist_pct is not None and float(sma20_arr[c_i]) > max_sma20_dist_pct:
                            continue
                        if has_meta_prob and float(meta_arr[c_i]) < meta_label_min_prob:
                            skipped_meta_conformal += 1
                            continue
                        if has_conf_w and float(cw_arr[c_i]) > conformal_abstain_width_pct:
                            skipped_meta_conformal += 1
                            continue
                        if not np.isfinite(preds_arr[c_i]):
                            continue
                        if float(preds_arr[c_i]) < min_hurdle_pct:
                            skipped_cost_hurdle += 1
                            break
                        sec = str(secs_arr[c_i])
                        if sec_counts.get(sec, 0) >= max_per_sector:
                            continue
                        sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    picked_indices.append(c_i)
                    if len(picked_indices) >= n_pick_cap:
                        break

                if picked_indices:
                    tranche_budget = eq_close * (deployed_pct / 100.0) / n_tranches * (len(picked_indices) / max(slots_per_tranche, 1))
                    tranche_budget = min(tranche_budget, max(0.0, cash * 0.96 + etf_units * last_etf_px * 0.85))
                    picked_syms = [str(syms_arr[k]) for k in picked_indices]
                    picked_vols = np.array([max(float(vols_arr[k]), 0.5) for k in picked_indices], dtype=float)
                    if sizing_mode == "hrp" and not equal_weight_benchmark and pivot_ret is not None:
                        ret_win = pivot_ret.loc[:dt_val].tail(60)
                        weights = compute_hrp_weights(ret_win, picked_syms, picked_vols)
                    elif inverse_volatility and not equal_weight_benchmark:
                        inv_v = 1.0 / picked_vols
                        weights = inv_v / inv_v.sum()
                    else:
                        weights = np.full(len(picked_indices), 1.0 / len(picked_indices))

                    if not equal_weight_benchmark and (has_meta_prob or has_conf_w):
                        g_scales = np.array([
                            (0.5 + float(meta_arr[k])) * (max(0.5, min(1.2, 1.2 - float(cw_arr[k]) / 45.0)) if has_conf_w else 1.0)
                            for k in picked_indices
                        ], dtype=float)
                        weights = weights * g_scales
                        weights /= max(float(weights.sum()), 1e-12)

                    for w, c_i in zip(weights, picked_indices):
                        target_inr = tranche_budget * float(w)
                        if not equal_weight_benchmark:
                            target_inr = min(target_inr, eq_close * (max_position_pct / 100.0))
                        pending_orders.append({
                            "symbol": str(syms_arr[c_i]),
                            "sector": str(secs_arr[c_i]),
                            "target_inr": target_inr,
                            "sig_close": float(closes_arr[c_i]),
                            "signal_addv": float(addv_arr[c_i]),
                            "forecast": float(preds_arr[c_i]),
                            "entry_regime": regimes.get(dt_val, {}).get(str(syms_arr[c_i])),
                        })
                    excess_alphas.append(float(np.mean([fwds_arr[k] for k in picked_indices])) - univ_mean)

            # Deploy remaining excess idle cash into Nifty 50 Index ETF when in uptrend & fallback_mode=='nifty_etf'
            if use_etf_fallback and last_etf_px > 0:
                pending_sum = sum(float(o["target_inr"]) for o in pending_orders)
                if mkt_up >= 0.5:
                    excess_cash = max(0.0, cash - pending_sum - eq_close * 0.15)
                    if excess_cash > max(2_000.0, eq_close * 0.10):
                        buy_etf_px = last_etf_px * (1.0 + slip_frac)
                        etf_chg = float(compute_cnc_delivery_charges("BUY", excess_cash, dp_applicable=False)["total_charges"])
                        invest_etf = max(0.0, excess_cash - etf_chg)
                        if invest_etf > 0:
                            cash -= (invest_etf + etf_chg)
                            total_charges_inr += etf_chg
                            etf_units += invest_etf / buy_etf_px
                            etf_basis += invest_etf + etf_chg
                elif etf_units > 0:
                    _sell_etf(etf_units, last_etf_px)

    final_eq = daily_close_curve[-1]
    net_profit = final_eq - float(initial_capital)
    pretax_profit = net_profit + tax_reserve
    gw = sum(x for x in trade_pnls if x > 0)
    gl = abs(sum(x for x in trade_pnls if x <= 0))
    pf = round(gw / gl, 2) if gl > 0 else None
    wr = round((sum(1 for x in trade_pnls if x > 0) / len(trade_pnls)) * 100.0, 2) if trade_pnls else 0.0
    eq_arr = np.asarray(daily_close_curve, dtype=float)
    d_rets = (np.diff(eq_arr) / np.maximum(eq_arr[:-1], 1.0)).tolist() if len(eq_arr) >= 2 else []

    return {
        "start": dates[0].isoformat(),
        "end": dates[-1].isoformat(),
        "scored_sessions": len(dates),
        "net_profit": round(net_profit, 2),
        "pretax_net_profit": round(pretax_profit, 2),
        "return_pct": round(net_profit / max(float(initial_capital), 1.0) * 100.0, 2),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "win_rate_pct": wr,
        "profit_factor": pf,
        "trades": len(trade_pnls),
        "sharpe_ratio": sharpe_ratio(daily_close_curve, periods_per_year=252.0),
        "sortino_ratio": sortino_ratio(daily_close_curve, periods_per_year=252.0),
        "calmar_ratio": calmar_ratio(daily_close_curve, periods_per_year=252.0),
        "total_charges_inr": round(total_charges_inr, 2),
        "total_stcg_tax_inr": round(tax_reserve, 2),
        "skipped_unaffordable": skipped_unaffordable,
        "skipped_cost_hurdle": skipped_cost_hurdle,
        "skipped_liquidity": skipped_liquidity,
        "skipped_gap": skipped_gap,
        "skipped_meta_conformal": skipped_meta_conformal,
        "rolled_positions_count": rolled_positions_count,
        "stop_exit_counts": stop_counts,
        "daily_returns": d_rets,
        "period_pnls": period_pnls,
        "excess_alpha_pct": excess_alphas,
        "trade_pnls": trade_pnls,
        "by_regime": {k: {"trades": len(v), "net_inr": round(sum(v), 2)} for k, v in by_regime.items()},
    }


def _simulate_swing_partition_all_offsets(
    scored_df: pd.DataFrame,
    initial_capital: float = 50_000.0,
    equal_weight_benchmark: bool = False,
    target_column: str = "fwd_15d",
    entry_threshold: float = SWING_MIN_EDGE_BUFFER_PCT,
    regime_throttling: bool = False,
    inverse_volatility: bool = False,
    sizing_mode: str = "inverse_vol",
    turnover_hysteresis_pct: float = SWING_TURNOVER_HYSTERESIS_PCT,
    fallback_mode: str = "cash",
    nifty_closes_by_dt: dict[pd.Timestamp, float] | None = None,
    max_entry_rsi: float | None = None,
    max_sma20_dist_pct: float | None = None,
    total_allocation_pct: float = SWING_TOTAL_ALLOCATION_PCT,
    horizon_sessions: int = SWING_HORIZON_SESSIONS,
    rebalance_step: int = SWING_REBALANCE_STEP,
    max_positions: int = SWING_MAX_POSITIONS,
    max_per_sector: int = SWING_MAX_PER_SECTOR,
    max_position_pct: float = SWING_MAX_POSITION_PCT,
    target_ann_vol_pct: float = SWING_TARGET_ANN_VOL_PCT,
    drawdown_half_pct: float = SWING_DRAWDOWN_HALF_PCT,
    drawdown_halt_pct: float = SWING_DRAWDOWN_HALT_PCT,
    extreme_vol_pct: float = SWING_EXTREME_VOL_THRESHOLD_PCT,
    stcg_tax_rate_pct: float = 20.0,
    hard_stop_pct: float = SWING_HARD_STOP_PCT,
    trail_arm_pct: float = SWING_TRAILING_ARM_PCT,
    trail_lock_pct: float = SWING_TRAILING_LOCK_PCT,
) -> dict[str, Any]:
    """Run primary chronological Offset-0 daily-MTM sim + separate non-pooled weekday offset sensitivity."""
    pred_col = "pred_15d" if "pred_15d" in scored_df.columns else f"pred_{horizon_sessions}d"
    daily_ics: list[float] = []
    if pred_col in scored_df.columns and target_column in scored_df.columns:
        for _, grp in scored_df.groupby("dt"):
            if grp[pred_col].nunique() < 2 or grp[target_column].nunique() < 2:
                continue
            ic = grp[pred_col].rank().corr(grp[target_column].rank())
            if pd.notna(ic):
                daily_ics.append(float(ic))

    common_kw = dict(
        initial_capital=initial_capital,
        equal_weight_benchmark=equal_weight_benchmark,
        target_column=target_column,
        entry_buffer_pct=entry_threshold,
        horizon_sessions=horizon_sessions,
        rebalance_step=rebalance_step,
        regime_throttling=regime_throttling,
        inverse_volatility=inverse_volatility,
        sizing_mode=sizing_mode,
        turnover_hysteresis_pct=turnover_hysteresis_pct,
        fallback_mode=fallback_mode,
        nifty_closes_by_dt=nifty_closes_by_dt,
        max_entry_rsi=max_entry_rsi,
        max_sma20_dist_pct=max_sma20_dist_pct,
        total_allocation_pct=total_allocation_pct,
        max_positions=max_positions,
        max_per_sector=max_per_sector,
        max_position_pct=max_position_pct,
        target_ann_vol_pct=target_ann_vol_pct,
        drawdown_half_pct=drawdown_half_pct,
        drawdown_halt_pct=drawdown_halt_pct,
        extreme_vol_pct=extreme_vol_pct,
        stcg_tax_rate_pct=stcg_tax_rate_pct,
        hard_stop_pct=hard_stop_pct,
        trail_arm_pct=trail_arm_pct,
        trail_lock_pct=trail_lock_pct,
    )
    primary = _simulate_swing_portfolio_chronological(scored_df, rebalance_offset=0, **common_kw)
    step_n = max(1, rebalance_step)
    stride = max(1, step_n // 5)
    off_runs = [primary] + [
        _simulate_swing_portfolio_chronological(scored_df, rebalance_offset=off, **common_kw)
        for off in range(stride, step_n, stride)
    ][:4]
    off_pnls = [r["net_profit"] for r in off_runs]
    off_dd_pcts = [r["max_drawdown_pct"] for r in off_runs]
    off_dd_inrs = [r["max_drawdown_inr"] for r in off_runs]

    # Bootstrap CI strictly from single chronological Offset-0 period sequence (never pooling offsets)
    block_sz = max(1, horizon_sessions // max(1, rebalance_step))
    return {
        "start": primary["start"],
        "end": primary["end"],
        "scored_sessions": primary["scored_sessions"],
        "mean_daily_spearman_ic": round(float(np.mean(daily_ics)), 4) if daily_ics else 0.0,
        "mean_net_profit": round(float(primary["net_profit"]), 2),
        "pretax_net_profit": round(float(primary["pretax_net_profit"]), 2),
        "return_pct": float(primary["return_pct"]),
        "median_offset_net_profit": round(float(np.median(off_pnls)), 2) if off_pnls else 0.0,
        "min_offset_net_profit": round(float(np.min(off_pnls)), 2) if off_pnls else 0.0,
        "max_offset_net_profit": round(float(np.max(off_pnls)), 2) if off_pnls else 0.0,
        "mean_win_rate_pct": float(primary["win_rate_pct"]),
        "mean_profit_factor": primary["profit_factor"],
        "sharpe_ratio": float(primary["sharpe_ratio"]),
        "sortino_ratio": float(primary["sortino_ratio"]),
        "calmar_ratio": float(primary["calmar_ratio"]),
        "worst_offset_max_drawdown": round(float(np.max(off_dd_inrs)), 2) if off_dd_inrs else 0.0,
        "worst_offset_max_drawdown_pct": round(float(np.max(off_dd_pcts)), 2) if off_dd_pcts else 0.0,
        "daily_mtm_max_drawdown_pct": float(primary["max_drawdown_pct"]),
        "mean_trades_per_offset": float(primary["trades"]),
        "entry_regimes": primary.get("by_regime", {}),
        "offset_net_inr": off_pnls,
        "total_charges_inr": float(primary["total_charges_inr"]),
        "total_stcg_tax_inr": float(primary["total_stcg_tax_inr"]),
        "skipped_unaffordable": int(primary["skipped_unaffordable"]),
        "skipped_cost_hurdle": int(primary["skipped_cost_hurdle"]),
        "skipped_liquidity": int(primary["skipped_liquidity"]),
        "skipped_gap": int(primary["skipped_gap"]),
        "skipped_meta_conformal": int(primary.get("skipped_meta_conformal", 0)),
        "rolled_positions_count": int(primary.get("rolled_positions_count", 0)),
        "stop_exit_counts": primary["stop_exit_counts"],
        "mean_excess_alpha_pct": round(float(np.mean(primary["excess_alpha_pct"])), 3) if primary["excess_alpha_pct"] else 0.0,
        "excess_alpha_95pct_ci_pct": block_bootstrap_mean_ci(primary["excess_alpha_pct"], block_size=block_sz, decimals=3),
        "period_pnl_95pct_ci": block_bootstrap_mean_ci(primary["period_pnls"], block_size=block_sz, decimals=2),
        "_daily_returns": primary["daily_returns"],
        "_period_pnls": primary["period_pnls"],
        "_excess_alpha": primary["excess_alpha_pct"],
        "_trade_pnls": primary["trade_pnls"],
    }


