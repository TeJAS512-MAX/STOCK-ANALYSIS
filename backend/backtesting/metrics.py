"""
backtesting/metrics.py — Institutional Backtest Performance Analytics & HTML Tear-Sheet.

Computes Sharpe ratio, Sortino ratio, max drawdown (% and INR), win rate,
profit factor, and Calmar ratio from equity curves & closed trade logs, and
renders a clean self-contained `backtest_report.html` summary.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BACKTEST_HTML_PATH = DATA_DIR / "backtest_report.html"


def _equity_returns(equity_curve: Sequence[float]) -> np.ndarray:
    arr = np.asarray([float(x) for x in equity_curve if x is not None and math.isfinite(float(x))], dtype=float)
    if len(arr) < 2:
        return np.empty(0, dtype=float)
    prev = arr[:-1]
    valid = prev > 0
    if not valid.any():
        return np.empty(0, dtype=float)
    return np.diff(arr)[valid] / prev[valid]


def sharpe_ratio(equity_curve: Sequence[float], *, periods_per_year: float = 252.0, risk_free_annual: float = 0.065) -> float:
    """Annualized Sharpe ratio (net of Indian risk-free T-bill rate ~6.5%)."""
    rets = _equity_returns(equity_curve)
    if len(rets) < 2:
        return 0.0
    sd = float(np.std(rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    rf_per_period = risk_free_annual / max(1.0, periods_per_year)
    excess = rets - rf_per_period
    return round(float((np.mean(excess) / sd) * math.sqrt(periods_per_year)), 3)


def sortino_ratio(equity_curve: Sequence[float], *, periods_per_year: float = 252.0, risk_free_annual: float = 0.065) -> float:
    """Annualized Sortino ratio penalizing downside volatility below risk-free hurdle."""
    rets = _equity_returns(equity_curve)
    if len(rets) < 2:
        return 0.0
    rf_per_period = risk_free_annual / max(1.0, periods_per_year)
    excess = rets - rf_per_period
    downside = np.minimum(0.0, excess)
    down_dev = float(np.sqrt(np.mean(downside ** 2)))
    if down_dev <= 1e-12:
        return round(float(np.mean(excess) * math.sqrt(periods_per_year) * 10.0), 3) if float(np.mean(excess)) > 0 else 0.0
    return round(float((np.mean(excess) / down_dev) * math.sqrt(periods_per_year)), 3)


def max_drawdown_pct(equity_curve: Sequence[float]) -> float:
    """Maximum peak-to-trough percentage drawdown in [0, 100]."""
    arr = np.asarray([float(x) for x in equity_curve if x is not None and math.isfinite(float(x))], dtype=float)
    if len(arr) == 0:
        return 0.0
    peaks = np.maximum.accumulate(arr)
    valid = peaks > 0
    dds = np.where(valid, ((peaks - arr) / np.where(valid, peaks, 1.0)) * 100.0, 0.0)
    return round(float(np.max(dds)), 2)


def calmar_ratio(equity_curve: Sequence[float], *, periods_per_year: float = 252.0) -> float:
    """Annualized CAGR divided by maximum drawdown percentage."""
    arr = np.asarray([float(x) for x in equity_curve if x is not None and math.isfinite(float(x))], dtype=float)
    if len(arr) < 2 or arr[0] <= 0 or arr[-1] <= 0:
        return 0.0
    total_mult = arr[-1] / arr[0]
    years = max(1.0 / periods_per_year, (len(arr) - 1) / max(1.0, periods_per_year))
    cagr_pct = (total_mult ** (1.0 / years) - 1.0) * 100.0
    mdd = max_drawdown_pct(arr)
    if mdd <= 1e-6:
        return round(float(cagr_pct), 3) if cagr_pct > 0 else 0.0
    return round(float(cagr_pct / mdd), 3)


def win_rate_pct(trades: Sequence[dict[str, Any] | float]) -> float:
    if not trades:
        return 0.0
    pnls = [float(t["net_pnl"] if isinstance(t, dict) else t) for t in trades]
    wins = sum(1 for p in pnls if p > 0)
    return round(wins / len(pnls) * 100.0, 2)


def profit_factor_val(trades: Sequence[dict[str, Any] | float]) -> float:
    if not trades:
        return 0.0
    pnls = [float(t["net_pnl"] if isinstance(t, dict) else t) for t in trades]
    gross_w = sum(p for p in pnls if p > 0)
    gross_l = abs(sum(p for p in pnls if p <= 0))
    if gross_l <= 1e-9:
        return round(gross_w, 2) if gross_w > 0 else 0.0
    return round(gross_w / gross_l, 2)


def summarize_performance(
    equity_curve: Sequence[float],
    trades: Sequence[dict[str, Any] | float],
    *,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    return {
        "sharpe_ratio": sharpe_ratio(equity_curve, periods_per_year=periods_per_year),
        "sortino_ratio": sortino_ratio(equity_curve, periods_per_year=periods_per_year),
        "max_drawdown_pct": max_drawdown_pct(equity_curve),
        "calmar_ratio": calmar_ratio(equity_curve, periods_per_year=periods_per_year),
        "win_rate_pct": win_rate_pct(trades),
        "profit_factor": profit_factor_val(trades),
        "trades_count": len(trades),
    }


def generate_backtest_html_report(
    *,
    swing_report: dict[str, Any] | None = None,
    stress_report: dict[str, Any] | None = None,
    micro_report: dict[str, Any] | None = None,
    readiness_report: dict[str, Any] | None = None,
    save_path: Path | None = BACKTEST_HTML_PATH,
) -> str:
    """Render a self-contained HTML performance tear-sheet from latest validated artifacts."""
    def _load(fname: str) -> dict[str, Any]:
        p = DATA_DIR / fname
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    sw = swing_report if swing_report is not None else _load("swing_15d_report.json")
    st = stress_report if stress_report is not None else _load("monte_carlo_stress_report.json")
    mc = micro_report if micro_report is not None else _load("microstructure_report.json")
    rd = readiness_report if readiness_report is not None else _load("system_readiness_report.json")

    sw_sum = sw.get("summary") or {}
    sw_ho = sw.get("blind_holdout") or {}
    ho_stress = st.get("blind_holdout_1y_stress") or {}
    mc_val = mc.get("validation_metrics") or {}
    mc_te = mc.get("holdout_test_metrics") or {}
    wf = rd.get("walk_forward_oos") or {}

    gen_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Apex Alpha — Multi-Agent NSE Backtest &amp; Validation Tear-Sheet</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 960px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
  .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: #64748b; }}
  .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .pos {{ color: #059669; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; margin-bottom: 20px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #f1f5f9; font-size: 13px; }}
  th {{ background: #f1f5f9; font-size: 12px; color: #334155; }}
</style>
</head>
<body>
  <h1>Apex Alpha — Multi-Agent Validation &amp; Stress Tear-Sheet</h1>
  <div class="sub">Generated {escape(gen_at)} · Primary Production Strategy: {escape(str(rd.get("recommended_strategy") or "swing_15d_cnc_delivery"))}</div>

  <div class="grid">
    <div class="card"><div class="k">6-Fold OOS Net Profit</div><div class="v pos">₹{float(sw_sum.get("combined_net_profit") or 0):,.2f}</div></div>
    <div class="card"><div class="k">1Y Blind Holdout Profit</div><div class="v pos">₹{float(sw_ho.get("mean_net_profit") or 0):,.2f}</div></div>
    <div class="card"><div class="k">Holdout Profit Factor / Max DD</div><div class="v">{float(sw_ho.get("mean_profit_factor") or 0):.2f} / {float(sw_ho.get("worst_offset_max_drawdown_pct") or 0):.2f}%</div></div>
    <div class="card"><div class="k">10k Monte Carlo P(&gt;20% DD)</div><div class="v pos">{float(ho_stress.get("fail_rate_pct") or 0):.2f}%</div></div>
  </div>

  <table>
    <thead><tr><th>Model / Gate</th><th>Split / Scope</th><th>Key Performance Metrics</th><th>Status</th></tr></thead>
    <tbody>
      <tr>
        <td><b>Swing 15d CNC Ensemble</b></td>
        <td>6 Walk-Forward Folds + 250d Blind Holdout</td>
        <td>6-Fold PF {float(sw_sum.get("combined_profit_factor") or 0):.2f} · Holdout Win Rate {float(sw_ho.get("mean_win_rate_pct") or 0):.2f}% · Mean IC {float(sw_ho.get("mean_daily_spearman_ic") or 0):.4f}</td>
        <td>{"PASSED (8/8)" if sw.get("swing_oos_ready") else "PENDING"}</td>
      </tr>
      <tr>
        <td><b>Microstructure 30m (LGBM+XGB+LSTM)</b></td>
        <td>{int(mc.get("total_samples") or 0):,} samples (29 causal features)</td>
        <td>Val Acc {mc_val.get("accuracy", "--")} (AUC {mc_val.get("roc_auc_ovr", "--")}, Dir WR {mc_val.get("confident_dir_win_rate_pct", "--")}%) · Holdout AUC {mc_te.get("roc_auc_ovr", "--")}</td>
        <td>{"TRAINED" if mc.get("trained") else "UNLOADED"}</td>
      </tr>
      <tr>
        <td><b>Intraday 30m Tribunal</b></td>
        <td>3 Expanding Walk-Forward Folds</td>
        <td>Combined PF {wf.get("combined_profit_factor", "--")} · Net PnL ₹{wf.get("combined_net_profit", "--")} · Capital Preserved vs Baseline ₹{wf.get("capital_preserved_vs_phase1", "--")}</td>
        <td>{"READY" if rd.get("intraday_oos_ready") else "GATED"}</td>
      </tr>
      <tr>
        <td><b>10,000-Path Block Monte Carlo</b></td>
        <td>250-Session Blind Holdout Bootstrap</td>
        <td>Median Return {ho_stress.get("median_terminal_return_pct", "--")}% · p95 DD {ho_stress.get("p95_max_drawdown_pct", "--")}% · Fail Rate {ho_stress.get("fail_rate_pct", "--")}%</td>
        <td>{"APPROVED" if st.get("stress_gate_passed") else "REJECTED"}</td>
      </tr>
    </tbody>
  </table>
</body>
</html>
"""
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(html, encoding="utf-8")
    return html
