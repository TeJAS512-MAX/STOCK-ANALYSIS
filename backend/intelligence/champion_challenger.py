"""Champion / Challenger Shadow Deployment & Prospective Promotion Registry.

A newly retrained model becomes a Challenger running in shadow mode and ONLY
replaces the live Champion after outperforming it in prospective forward paper
trading (>=20 resolved shadow trades or >=90 calendar days, positive after-cost+tax
spread, and non-negative Deflated Sharpe Ratio).
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHAMPION_MODEL_PATH = DATA_DIR / "swing_champion.joblib"
CHALLENGER_MODEL_PATH = DATA_DIR / "swing_challenger.joblib"
CC_STATE_PATH = DATA_DIR / "champion_challenger_state.json"

_CC_LOCK = threading.Lock()


def _default_state() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "champion": None,
        "challenger": None,
        "shadow_observations": [],
        "promotion_history": [],
    }


def _load_state(path: Path | None = None) -> dict[str, Any]:
    target = CC_STATE_PATH if path is None else path
    if target.is_file():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return _default_state()


def _save_state(state: dict[str, Any], path: Path | None = None) -> None:
    target = CC_STATE_PATH if path is None else path
    if path is None and "PYTEST_CURRENT_TEST" in os.environ:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    tmp.replace(target)


def register_candidate_model(
    *,
    version_tag: str,
    model_path: Path | None = None,
    holdout_metrics: dict[str, Any] | None = None,
    state_path: Path | None = None,
    champion_path: Path | None = None,
    challenger_path: Path | None = None,
) -> dict[str, Any]:
    """Register a validated model as initial Champion (if none exists) or shadow Challenger."""
    with _CC_LOCK:
        st = _load_state(state_path)
        now_iso = datetime.now(timezone.utc).isoformat()
        info = {
            "version_tag": str(version_tag),
            "registered_at": now_iso,
            "holdout_metrics": dict(holdout_metrics or {}),
            "deflated_sharpe_ratio": float((holdout_metrics or {}).get("deflated_sharpe_ratio") or 0.0),
        }
        champ_dst = CHAMPION_MODEL_PATH if champion_path is None else champion_path
        chal_dst = CHALLENGER_MODEL_PATH if challenger_path is None else challenger_path

        if st.get("champion") is None:
            st["champion"] = info
            if model_path and model_path.is_file() and (state_path is not None or "PYTEST_CURRENT_TEST" not in os.environ):
                champ_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(model_path, champ_dst)
            role = "champion"
        else:
            st["challenger"] = info
            st["shadow_observations"] = []
            if model_path and model_path.is_file() and (state_path is not None or "PYTEST_CURRENT_TEST" not in os.environ):
                chal_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(model_path, chal_dst)
            role = "challenger_shadow"

        _save_state(st, state_path)
        return {"assigned_role": role, "state": st}


def record_shadow_comparison(
    *,
    symbol: str,
    champion_pnl_inr: float,
    challenger_pnl_inr: float,
    recorded_at: str | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Log one resolved prospective shadow outcome comparing Champion vs Challenger."""
    with _CC_LOCK:
        st = _load_state(state_path)
        obs = {
            "symbol": str(symbol).upper(),
            "recorded_at": recorded_at or datetime.now(timezone.utc).isoformat(),
            "champion_pnl_inr": round(float(champion_pnl_inr), 2),
            "challenger_pnl_inr": round(float(challenger_pnl_inr), 2),
        }
        st.setdefault("shadow_observations", []).append(obs)
        _save_state(st, state_path)
        return obs


def evaluate_challenger_promotion(
    *,
    min_shadow_trades: int = 20,
    min_shadow_days: int = 90,
    auto_promote: bool = False,
    state_path: Path | None = None,
    champion_path: Path | None = None,
    challenger_path: Path | None = None,
) -> dict[str, Any]:
    """Check whether Challenger strictly beats Champion in prospective forward paper trading."""
    with _CC_LOCK:
        st = _load_state(state_path)
        champ = st.get("champion")
        chal = st.get("challenger")
        obs: list[dict[str, Any]] = st.get("shadow_observations") or []

        if not champ or not chal:
            return {
                "eligible": False,
                "promoted": False,
                "reason": "champion_or_challenger_missing",
                "champion": champ,
                "challenger": chal,
                "shadow_trades": len(obs),
            }

        champ_total = sum(float(o.get("champion_pnl_inr") or 0.0) for o in obs)
        chal_total = sum(float(o.get("challenger_pnl_inr") or 0.0) for o in obs)
        spread = round(chal_total - champ_total, 2)

        days_elapsed = 0
        try:
            reg_dt = datetime.fromisoformat(str(chal["registered_at"]).replace("Z", "+00:00"))
            days_elapsed = max(0, (datetime.now(timezone.utc) - reg_dt).days)
        except Exception:
            days_elapsed = 0

        enough_evidence = len(obs) >= int(min_shadow_trades) or (days_elapsed >= int(min_shadow_days) and len(obs) >= 5)
        chal_dsr = float(chal.get("deflated_sharpe_ratio") or 0.0)
        champ_dsr = float(champ.get("deflated_sharpe_ratio") or 0.0)
        dsr_ok = chal_dsr >= max(0.0, champ_dsr)
        eligible = bool(enough_evidence and spread > 0.0 and dsr_ok)

        promoted = False
        if eligible and auto_promote:
            prev_champ = champ
            st["champion"] = {**chal, "promoted_at": datetime.now(timezone.utc).isoformat()}
            st["challenger"] = None
            st["shadow_observations"] = []
            st.setdefault("promotion_history", []).append({
                "promoted_version": chal["version_tag"],
                "replaced_version": prev_champ["version_tag"],
                "shadow_spread_inr": spread,
                "shadow_trades": len(obs),
                "promoted_at": datetime.now(timezone.utc).isoformat(),
            })
            champ_dst = CHAMPION_MODEL_PATH if champion_path is None else champion_path
            chal_src = CHALLENGER_MODEL_PATH if challenger_path is None else challenger_path
            if chal_src.is_file() and (state_path is not None or "PYTEST_CURRENT_TEST" not in os.environ):
                champ_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(chal_src, champ_dst)
            promoted = True
            _save_state(st, state_path)

        return {
            "eligible": eligible,
            "promoted": promoted,
            "shadow_trades": len(obs),
            "min_shadow_trades": int(min_shadow_trades),
            "days_elapsed": days_elapsed,
            "min_shadow_days": int(min_shadow_days),
            "champion_shadow_pnl_inr": round(champ_total, 2),
            "challenger_shadow_pnl_inr": round(chal_total, 2),
            "shadow_spread_inr": spread,
            "challenger_dsr": chal_dsr,
            "champion_dsr": champ_dsr,
            "champion": st.get("champion"),
            "challenger": st.get("challenger"),
            "promotion_history": st.get("promotion_history", []),
        }


def get_champion_challenger_status(state_path: Path | None = None) -> dict[str, Any]:
    """Return non-mutating Champion/Challenger shadow summary."""
    return evaluate_challenger_promotion(auto_promote=False, state_path=state_path)


def score_challenger_symbol(
    symbol: str,
    *,
    historical_data: dict[str, list[dict[str, Any]]] | None = None,
    challenger_path: Path | None = None,
) -> float | None:
    """Run real inference using the shadow Challenger artifact on `symbol` (returns None if unavailable)."""
    target = CHALLENGER_MODEL_PATH if challenger_path is None else challenger_path
    if not target.is_file():
        return None
    try:
        import joblib
        from intelligence.swing.features import build_swing_feature_panel
        from services.parquet_store import load_validated_daily_universe
        from intelligence.swing_alpha import DAILY_CACHE_PATH

        bundle = joblib.load(target)
        if not isinstance(bundle, dict) or "model" not in bundle or "feature_cols" not in bundle:
            return None
        model = bundle["model"]
        feat_cols = list(bundle["feature_cols"])
        data = historical_data
        if data is None:
            data, _ = load_validated_daily_universe(json_fallback_path=DAILY_CACHE_PATH, interval="daily")
        if not data or symbol.upper() not in {k.upper() for k in data}:
            return None
        panel = build_swing_feature_panel(data, include_targets=False)
        sym_rows = panel[panel["symbol"].str.upper() == symbol.upper()].dropna(subset=feat_cols)
        if sym_rows.empty:
            return None
        latest = sym_rows.sort_values("dt").tail(1)
        return round(float(model.predict(latest[feat_cols])[0]), 3)
    except Exception:
        return None
