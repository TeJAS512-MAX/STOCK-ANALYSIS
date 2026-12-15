"""Prospective Forward Paper Trading Ledger with Pre-Outcome Cryptographic Hashing.

Every forward trade recommendation is stamped with both UTC and IST timestamps
and a chained SHA-256 commitment BEFORE the outcome occurs, making post-hoc
cherry-picking or retroactive edits cryptographically detectable.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FORWARD_LEDGER_PATH = DATA_DIR / "forward_paper_ledger.json"
IST_ZONE = ZoneInfo("Asia/Kolkata")
GENESIS_HASH = "0" * 64
_LEDGER_LOCK = threading.Lock()


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_raw_ledger(path: Path | None = None) -> dict[str, Any]:
    target = FORWARD_LEDGER_PATH if path is None else path
    if target.is_file():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {"schema_version": 1, "entries": []}


def _save_raw_ledger(ledger: dict[str, Any], path: Path | None = None) -> None:
    target = FORWARD_LEDGER_PATH if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ledger, indent=2, default=str), encoding="utf-8")
    tmp.replace(target)


def record_pre_outcome_entry(
    *,
    symbol: str,
    sector: str,
    signal_close_inr: float,
    predicted_gross_pct: float,
    estimated_cost_pct: float,
    qty: int,
    horizon_sessions: int = 15,
    strategy: str = "swing_cnc",
    model_version: str = "v5",
    notes: str = "",
    recorded_at_utc: str | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Record a forward paper signal BEFORE market execution/resolution with SHA-256 proof."""
    with _LEDGER_LOCK:
        ledger = _load_raw_ledger(ledger_path)
        entries: list[dict[str, Any]] = ledger["entries"]
        prev_chain = entries[-1]["chain_sha256"] if entries else GENESIS_HASH

        now_utc = (
            datetime.fromisoformat(recorded_at_utc.replace("Z", "+00:00"))
            if recorded_at_utc
            else datetime.now(timezone.utc)
        )
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        utc_iso = now_utc.astimezone(timezone.utc).isoformat()
        ist_iso = now_utc.astimezone(IST_ZONE).isoformat()

        entry_id = f"fwd_{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        commitment = {
            "entry_id": entry_id,
            "recorded_at_utc": utc_iso,
            "symbol": str(symbol).strip().upper(),
            "sector": str(sector),
            "side": "BUY",
            "product": "D",
            "qty": int(qty),
            "signal_close_inr": round(float(signal_close_inr), 4),
            "predicted_gross_pct": round(float(predicted_gross_pct), 4),
            "estimated_cost_pct": round(float(estimated_cost_pct), 4),
            "horizon_sessions": int(horizon_sessions),
            "strategy": str(strategy),
            "model_version": str(model_version),
        }
        pre_hash = _sha256_hex(_canonical_json(commitment))
        chain_hash = _sha256_hex(f"{prev_chain}:{pre_hash}")

        record: dict[str, Any] = {
            **commitment,
            "recorded_at_ist": ist_iso,
            "pre_outcome_sha256": pre_hash,
            "chain_prev_sha256": prev_chain,
            "chain_sha256": chain_hash,
            "notes": notes,
            "status": "open",
            "fill_entry_price_inr": None,
            "exit_price_inr": None,
            "resolved_at_utc": None,
            "realized_pretax_pnl_inr": None,
            "realized_after_tax_pnl_inr": None,
            "realized_return_pct": None,
            "charges_inr": None,
            "stcg_tax_inr": None,
            "exit_reason": None,
        }
        entries.append(record)
        if ledger_path is not None or "PYTEST_CURRENT_TEST" not in os.environ:
            _save_raw_ledger(ledger, ledger_path)
        return record


def resolve_forward_entry(
    entry_id: str,
    *,
    exit_price_inr: float,
    fill_entry_price_inr: float | None = None,
    realized_pretax_pnl_inr: float | None = None,
    charges_inr: float | None = None,
    exit_reason: str = "HORIZON_EXIT",
    attribution: dict[str, float] | None = None,
    resolved_at_utc: str | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve an open pre-outcome entry after market exit while preserving pre-outcome hash."""
    from core.config import get_settings
    from intelligence.swing_alpha import compute_swing_trade_cost_inr

    with _LEDGER_LOCK:
        ledger = _load_raw_ledger(ledger_path)
        entry = next((e for e in ledger["entries"] if e.get("entry_id") == entry_id), None)
        if entry is None:
            raise ValueError(f"Forward entry '{entry_id}' not found.")

        rec_dt = datetime.fromisoformat(str(entry["recorded_at_utc"]).replace("Z", "+00:00"))
        res_dt = (
            datetime.fromisoformat(resolved_at_utc.replace("Z", "+00:00"))
            if resolved_at_utc
            else datetime.now(timezone.utc)
        )
        if res_dt.tzinfo is None:
            res_dt = res_dt.replace(tzinfo=timezone.utc)
        if res_dt < rec_dt:
            raise ValueError("Resolution timestamp cannot precede pre-outcome recorded_at_utc.")

        qty = int(entry["qty"])
        in_px = float(fill_entry_price_inr or entry["signal_close_inr"])
        out_px = float(exit_price_inr)
        buy_notional = qty * in_px
        sell_notional = qty * out_px

        if charges_inr is None:
            cost_info = compute_swing_trade_cost_inr(buy_notional, sell_notional)
            total_charges = float(cost_info["total_cost_inr"])
        else:
            total_charges = float(charges_inr)

        if realized_pretax_pnl_inr is None:
            pretax_pnl = (sell_notional - buy_notional) - total_charges
        else:
            pretax_pnl = float(realized_pretax_pnl_inr)

        stcg_rate = float(getattr(get_settings(), "stcg_tax_rate_pct", 20.0)) / 100.0
        stcg_tax = max(0.0, pretax_pnl) * stcg_rate
        after_tax_pnl = pretax_pnl - stcg_tax
        ret_pct = (after_tax_pnl / max(1.0, buy_notional)) * 100.0

        entry.update({
            "status": "resolved",
            "fill_entry_price_inr": round(in_px, 4),
            "exit_price_inr": round(out_px, 4),
            "resolved_at_utc": res_dt.astimezone(timezone.utc).isoformat(),
            "charges_inr": round(total_charges, 2),
            "stcg_tax_inr": round(stcg_tax, 2),
            "realized_pretax_pnl_inr": round(pretax_pnl, 2),
            "realized_after_tax_pnl_inr": round(after_tax_pnl, 2),
            "realized_return_pct": round(ret_pct, 3),
            "exit_reason": str(exit_reason),
            "attribution": attribution,
        })
        if ledger_path is not None or "PYTEST_CURRENT_TEST" not in os.environ:
            _save_raw_ledger(ledger, ledger_path)
        return entry


def verify_ledger_integrity(ledger_path: Path | None = None) -> dict[str, Any]:
    """Recompute every SHA-256 pre-outcome digest, hash chain, and timestamp invariant."""
    ledger = _load_raw_ledger(ledger_path)
    entries: list[dict[str, Any]] = ledger.get("entries", [])
    prev_chain = GENESIS_HASH
    tampered_ids: list[str] = []
    time_violations: list[str] = []

    commit_fields = (
        "entry_id", "recorded_at_utc", "symbol", "sector", "side", "product",
        "qty", "signal_close_inr", "predicted_gross_pct", "estimated_cost_pct",
        "horizon_sessions", "strategy", "model_version",
    )
    for row in entries:
        commitment = {k: row.get(k) for k in commit_fields}
        expected_pre = _sha256_hex(_canonical_json(commitment))
        expected_chain = _sha256_hex(f"{prev_chain}:{expected_pre}")
        if (
            row.get("pre_outcome_sha256") != expected_pre
            or row.get("chain_prev_sha256") != prev_chain
            or row.get("chain_sha256") != expected_chain
        ):
            tampered_ids.append(str(row.get("entry_id")))
        prev_chain = str(row.get("chain_sha256") or expected_chain)

        if row.get("resolved_at_utc"):
            try:
                rec_dt = datetime.fromisoformat(str(row["recorded_at_utc"]).replace("Z", "+00:00"))
                res_dt = datetime.fromisoformat(str(row["resolved_at_utc"]).replace("Z", "+00:00"))
                if res_dt < rec_dt:
                    time_violations.append(str(row.get("entry_id")))
            except Exception:
                time_violations.append(str(row.get("entry_id")))

    return {
        "valid": len(tampered_ids) == 0 and len(time_violations) == 0,
        "total_entries": len(entries),
        "open_entries": sum(1 for e in entries if e.get("status") == "open"),
        "resolved_entries": sum(1 for e in entries if e.get("status") == "resolved"),
        "tampered_entry_ids": tampered_ids,
        "timestamp_violations": time_violations,
    }


def get_forward_ledger_summary(ledger_path: Path | None = None) -> dict[str, Any]:
    """Return full cryptographically verified forward paper ledger + aggregate metrics."""
    ledger = _load_raw_ledger(ledger_path)
    entries: list[dict[str, Any]] = ledger.get("entries", [])
    resolved = [e for e in entries if e.get("status") == "resolved"]
    pnls = [float(e.get("realized_after_tax_pnl_inr") or 0.0) for e in resolved]
    wins = sum(1 for p in pnls if p > 0)
    gw = sum(p for p in pnls if p > 0)
    gl = abs(sum(p for p in pnls if p <= 0))
    pf = round(gw / gl, 3) if gl > 0 else (round(gw, 3) if gw > 0 else 0.0)
    wr = round((wins / len(pnls)) * 100.0, 2) if pnls else 0.0

    days_tracked = 0
    if entries:
        try:
            first_dt = datetime.fromisoformat(str(entries[0]["recorded_at_utc"]).replace("Z", "+00:00"))
            days_tracked = max(0, (datetime.now(timezone.utc) - first_dt).days)
        except Exception:
            days_tracked = 0

    return {
        "integrity": verify_ledger_integrity(ledger_path),
        "aggregate": {
            "total_entries": len(entries),
            "open_positions": sum(1 for e in entries if e.get("status") == "open"),
            "resolved_trades": len(resolved),
            "wins": wins,
            "win_rate_pct": wr,
            "profit_factor": pf,
            "net_after_tax_pnl_inr": round(sum(pnls), 2),
            "total_charges_inr": round(sum(float(e.get("charges_inr") or 0.0) for e in resolved), 2),
            "total_stcg_tax_inr": round(sum(float(e.get("stcg_tax_inr") or 0.0) for e in resolved), 2),
            "days_tracked": days_tracked,
            "target_forward_window_days": 90,
        },
        "entries": entries[-100:],
    }
