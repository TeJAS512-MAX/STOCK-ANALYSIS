"""Persistent 15-day swing tranche ledger (extracted cleanly from swing_alpha.py)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


def load_ledger(ledger_path: Path) -> dict[str, Any]:
    """Load the persistent swing paper ledger from disk."""
    if ledger_path.exists():
        try:
            return json.loads(ledger_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"schema_version": 1, "tranches": []}


def save_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    """Atomically write the ledger to disk."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
    tmp.write_text(json.dumps(ledger, indent=2, default=str), encoding="utf-8")
    tmp.replace(ledger_path)


def record_swing_paper_tranche_to(
    ledger_path: Path,
    recommendations: list[dict[str, Any]],
    as_of: str,
    capital: float,
    *,
    max_positions: int = 10,
) -> dict[str, Any]:
    """Record a new swing tranche into the persistent paper ledger."""
    ledger = load_ledger(ledger_path)
    tranche: dict[str, Any] = {
        "tranche_id": f"swing_{as_of.replace('-', '')[:8]}_{len(ledger['tranches']):04d}",
        "entry_date": as_of,
        "capital_at_entry": float(capital),
        "status": "open",
        "positions": [],
        "summary": None,
    }
    for rec in recommendations[:max_positions]:
        tranche["positions"].append({
            "symbol": rec["symbol"],
            "sector": rec.get("sector", "UNKNOWN"),
            "entry_close": rec.get("last_close", 0.0),
            "predicted_15d_pct": rec.get("predicted_15d_net_pct", 0.0),
            "suggested_qty": rec.get("suggested_qty", 0),
            "suggested_budget_inr": rec.get("suggested_budget_inr", 0.0),
            "exit_close": None,
            "realized_pct": None,
            "realized_pnl_inr": None,
            "result": None,
        })
    ledger["tranches"].append(tranche)
    save_ledger(ledger_path, ledger)
    logger.info("Recorded swing paper tranche %s (%d positions).", tranche["tranche_id"], len(tranche["positions"]))
    return tranche


def resolve_swing_paper_tranche_in(
    ledger_path: Path,
    tranche_id: str,
    exit_prices: dict[str, float],
    *,
    cost_fn: Callable[[float, float], dict[str, float]],
    realized_pnls: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Mark positions in a tranche as resolved using actual or rupee-costed net P&Ls."""
    ledger = load_ledger(ledger_path)
    tranche = next((t for t in ledger["tranches"] if t["tranche_id"] == tranche_id), None)
    if tranche is None:
        raise ValueError(f"Tranche '{tranche_id}' not found in ledger.")

    wins, gross_win, gross_loss = 0, 0.0, 0.0
    for pos in tranche["positions"]:
        sym = pos["symbol"]
        ep_val = exit_prices[sym] if sym in exit_prices else pos.get("exit_close")
        if ep_val is None:
            continue
        ep = float(ep_val)
        entry = float(pos["entry_close"]) if pos["entry_close"] else 0.0
        qty = int(pos["suggested_qty"] or 0)
        budget = float(pos["suggested_budget_inr"] or 0.0)
        if budget <= 0 and entry > 0 and qty > 0:
            budget = round(entry * qty, 2)
        if entry <= 0 or qty <= 0:
            pos["result"] = "skip"
            continue
        if realized_pnls is not None and sym in realized_pnls:
            pnl = float(realized_pnls[sym])
            net_pct = pnl / max(1.0, budget) * 100.0
        else:
            cost_info = cost_fn(budget, ep * qty)
            pnl = (ep - entry) * qty - float(cost_info["total_cost_inr"])
            net_pct = pnl / max(1.0, budget) * 100.0
        pos["exit_close"] = round(ep, 4)
        pos["realized_pct"] = round(net_pct, 4)
        pos["realized_pnl_inr"] = round(pnl, 2)
        if net_pct > 0:
            wins += 1
            gross_win += pnl
            pos["result"] = "win"
        elif net_pct < 0:
            gross_loss += abs(pnl)
            pos["result"] = "loss"
        else:
            pos["result"] = "breakeven"

    total_resolved = sum(1 for p in tranche["positions"] if p.get("result") not in (None, "skip"))
    all_closed = all(p.get("result") is not None for p in tranche["positions"])
    pf = gross_win / gross_loss if gross_loss > 0 else 0.0
    wr = wins / total_resolved * 100.0 if total_resolved > 0 else 0.0
    net_pnl = gross_win - gross_loss

    tranche["status"] = "resolved" if all_closed else "open"
    tranche["summary"] = {
        "positions_resolved": total_resolved,
        "wins": wins,
        "win_rate_pct": round(wr, 2),
        "gross_win_inr": round(gross_win, 2),
        "gross_loss_inr": round(gross_loss, 2),
        "net_pnl_inr": round(net_pnl, 2),
        "profit_factor": round(pf, 3),
    }
    save_ledger(ledger_path, ledger)
    logger.info("Resolved tranche %s: WR=%.1f%% PF=%.2f Net=%.2f", tranche_id, wr, pf, net_pnl)
    return tranche


def get_swing_paper_ledger_stats_from(ledger_path: Path) -> dict[str, Any]:
    """Aggregate lifetime stats across all resolved tranches: WR, PF, net PnL."""
    ledger = load_ledger(ledger_path)
    total_trades, wins = 0, 0
    gross_win, gross_loss = 0.0, 0.0
    resolved_tranches = 0

    for t in ledger["tranches"]:
        s = t.get("summary")
        if not s:
            continue
        resolved_tranches += 1
        total_trades += s.get("positions_resolved", 0)
        wins += s.get("wins", 0)
        gross_win += s.get("gross_win_inr", 0.0)
        gross_loss += s.get("gross_loss_inr", 0.0)

    pf = gross_win / gross_loss if gross_loss > 0 else 0.0
    wr = wins / total_trades * 100.0 if total_trades > 0 else 0.0
    net = gross_win - gross_loss

    return {
        "ledger": ledger,
        "aggregate": {
            "open_tranches": sum(1 for t in ledger["tranches"] if t["status"] == "open"),
            "resolved_tranches": resolved_tranches,
            "total_positions_resolved": total_trades,
            "win_rate_pct": round(wr, 2),
            "profit_factor": round(pf, 3),
            "net_pnl_inr": round(net, 2),
            "gross_win_inr": round(gross_win, 2),
            "gross_loss_inr": round(gross_loss, 2),
        },
    }
