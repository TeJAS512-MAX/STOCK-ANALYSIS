"""Fast Online Mistake-Learning Engine, Dynamic Model Re-Weighting & LLM Post-Mortems."""
from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"
LEARNING_MEMORY_PATH = DATA_DIR / "ai_learning_memory.json"

ONLINE_FEATURE_NAMES = (
    "rsi_norm",
    "trend_strength",
    "ret_20_norm",
    "vol_ratio_norm",
    "volatility_norm",
    "bb_pct_b_norm",
    "macd_hist_norm",
    "conformal_width_norm",
)


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


def _default_state() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "updated_at": None,
        "total_recorded_outcomes": 0,
        "clean_outcomes_count": 0,
        "split_artifacts_quarantined": 0,
        "adaptive_weights": {
            "swing_ensemble": 0.72,
            "deep_pytorch": 0.28,
        },
        "model_ewma_sq_err": {
            "swing_ensemble": 4.0,
            "deep_pytorch": 4.0,
        },
        "regime_stats": {},
        "sector_stats": {},
        "symbol_memory": {},
        "linear_residual_weights": [0.0] * len(ONLINE_FEATURE_NAMES),
        "linear_residual_bias": 0.0,
        "recent_mistakes": [],
        "llm_lessons": [],
        "outcomes": [],
    }


def _extract_feature_vector(features: dict[str, Any] | None) -> np.ndarray:
    f = features or {}
    rsi = float(f.get("rsi", f.get("rsi14", 50.0)) or 50.0)
    trend = float(f.get("trend_strength", f.get("sma20_dist", 0.0)) or 0.0)
    ret20 = float(f.get("ret_20", f.get("return_20", 0.0)) or 0.0)
    vol_r = float(f.get("vol_ratio", 1.0) or 1.0)
    vol = float(f.get("volatility", f.get("vol_20", 1.5)) or 1.5)
    bb_b = float(f.get("bb_pct_b", 0.5) or 0.5)
    macd_h = float(f.get("macd_hist", 0.0) or 0.0)
    ltp = float(f.get("ltp", f.get("close", 100.0)) or 100.0)
    conf_w = float(f.get("conformal_width_90_pct", 15.0) or 15.0)
    return np.array(
        [
            _clamp((rsi - 50.0) / 25.0, -2.0, 2.0),
            _clamp(trend / 3.0, -2.0, 2.0),
            _clamp(ret20 / 10.0, -2.5, 2.5),
            _clamp((vol_r - 1.0) / 1.0, -1.0, 3.0),
            _clamp((vol - 1.8) / 1.5, -1.5, 2.5),
            _clamp((bb_b - 0.5) * 2.0, -2.0, 2.0),
            _clamp((macd_h / max(1.0, ltp * 0.01)), -2.0, 2.0),
            _clamp((conf_w - 15.0) / 10.0, -1.5, 2.5),
        ],
        dtype=float,
    )


def _classify_mistake(
    *,
    realized_pct: float,
    predicted_pct: float | None,
    reason: str,
    features: dict[str, Any] | None,
) -> tuple[str, bool]:
    r_up = str(reason or "").upper()
    if realized_pct <= -35.0 and "SPLIT" not in r_up:
        # Unadjusted split/bonus anomaly unless genuine multi-month collapse
        return "split_or_data_anomaly", True
    if realized_pct > 0.15:
        return "clean_win", False
    if abs(realized_pct) <= 0.15:
        return "flat_breakeven", False
    f = features or {}
    rsi = float(f.get("rsi", f.get("rsi14", 50.0)) or 50.0)
    conf_w = float(f.get("conformal_width_90_pct", 0.0) or 0.0)
    if "STOP_LOSS" in r_up or "HARD_STOP" in r_up or "ATR_STOP" in r_up:
        if rsi >= 66.0:
            return "chased_overbought_stopout", False
        if conf_w >= 20.0:
            return "high_conformal_uncertainty_stopout", False
        return "stop_loss_adverse_move", False
    if "TRAILING" in r_up:
        return "trailing_profit_lock", False
    if "TIME_STOP" in r_up or "MATURED" in r_up:
        return "horizon_alpha_miss", False
    if predicted_pct is not None and predicted_pct > 1.5 and realized_pct < -1.0:
        return "overconfident_forecast_miss", False
    return "adverse_market_reversal", False


class OnlineLearner:
    """Thread-safe persistent online calibrator that adapts quickly after every trade outcome."""

    def __init__(self, state_path: Path | None = None, *, persist: bool = True) -> None:
        self._lock = threading.RLock()
        self._explicit_path = state_path
        self._persist = persist
        self._state = _default_state()
        self._load()

    def _active_path(self) -> Path | None:
        if not getattr(self, "_persist", True):
            return None
        if self._explicit_path is not None:
            return self._explicit_path
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return None
        return LEARNING_MEMORY_PATH

    def _load(self) -> None:
        p = self._active_path()
        if p is None or not p.is_file():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = _default_state()
                merged.update(raw)
                self._state = merged
        except (OSError, json.JSONDecodeError):
            pass

    def _save(self) -> None:
        p = self._active_path()
        if p is None:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._state, indent=2, default=str), encoding="utf-8")
            tmp.replace(p)
        except OSError:
            pass

    def reset(self, *, keep_llm_lessons: bool = True) -> dict[str, Any]:
        with self._lock:
            lessons = list(self._state.get("llm_lessons", [])) if keep_llm_lessons else []
            self._state = _default_state()
            self._state["llm_lessons"] = lessons
            self._state["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._save()
        return self.get_summary()

    def record_outcome(
        self,
        *,
        symbol: str,
        strategy: str = "swing_cnc",
        sector: str = "OTHER",
        regime: str = "trending",
        direction: str = "LONG",
        entry_price: float = 0.0,
        exit_price: float = 0.0,
        realized_pnl: float = 0.0,
        realized_pct: float = 0.0,
        predicted_swing_pct: float | None = None,
        predicted_deep_pct: float | None = None,
        ml_probability: float | None = None,
        reason: str = "",
        entry_features: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest one closed trade and immediately update fast error/weight/symbol beliefs."""
        sym_u = str(symbol or "").strip().upper()
        reg_k = str(regime or "trending").strip().lower()
        sec_k = str(sector or "OTHER").strip().upper()
        mistake_type, is_anomaly = _classify_mistake(
            realized_pct=realized_pct,
            predicted_pct=predicted_swing_pct,
            reason=reason,
            features=entry_features,
        )

        with self._lock:
            st = self._state
            st["total_recorded_outcomes"] = int(st.get("total_recorded_outcomes", 0)) + 1
            st["updated_at"] = datetime.now(timezone.utc).isoformat()

            record = {
                "timestamp": st["updated_at"],
                "symbol": sym_u,
                "strategy": strategy,
                "sector": sec_k,
                "regime": reg_k,
                "direction": direction,
                "entry_price": round(float(entry_price), 4),
                "exit_price": round(float(exit_price), 4),
                "realized_pnl": round(float(realized_pnl), 2),
                "realized_pct": round(float(realized_pct), 4),
                "predicted_swing_pct": round(float(predicted_swing_pct), 4) if predicted_swing_pct is not None else None,
                "predicted_deep_pct": round(float(predicted_deep_pct), 4) if predicted_deep_pct is not None else None,
                "ml_probability": round(float(ml_probability), 4) if ml_probability is not None else None,
                "reason": reason,
                "mistake_type": mistake_type,
                "quarantined_anomaly": is_anomaly,
            }
            outcomes = list(st.get("outcomes", []))
            outcomes.append(record)
            st["outcomes"] = outcomes[-250:]

            if is_anomaly:
                st["split_artifacts_quarantined"] = int(st.get("split_artifacts_quarantined", 0)) + 1
                mistakes = list(st.get("recent_mistakes", []))
                mistakes.append({
                    **record,
                    "note": "Quarantined extreme price discontinuity (possible corporate split/bonus).",
                })
                st["recent_mistakes"] = mistakes[-40:]
                self._save()
                return record

            st["clean_outcomes_count"] = int(st.get("clean_outcomes_count", 0)) + 1

            # 1. Fast EWMA regime & sector update (decay=0.72 so recent mistakes weigh strongly)
            alpha_fast = 0.28
            for bucket_name, key in (("regime_stats", reg_k), ("sector_stats", sec_k)):
                bmap = st.setdefault(bucket_name, {})
                b = bmap.setdefault(
                    key,
                    {"trades": 0, "wins": 0, "ewma_ret_pct": 0.0, "ewma_win_rate": 0.5, "total_pnl": 0.0},
                )
                b["trades"] += 1
                if realized_pnl > 0:
                    b["wins"] += 1
                b["total_pnl"] = round(float(b["total_pnl"]) + float(realized_pnl), 2)
                b["ewma_ret_pct"] = round(
                    (1.0 - alpha_fast) * float(b["ewma_ret_pct"]) + alpha_fast * float(realized_pct),
                    4,
                )
                b["ewma_win_rate"] = round(
                    (1.0 - alpha_fast) * float(b["ewma_win_rate"]) + alpha_fast * (1.0 if realized_pnl > 0 else 0.0),
                    4,
                )

            # 2. Fast per-symbol mistake penalty & consecutive-loss circuit breaker
            sym_map = st.setdefault("symbol_memory", {})
            sm = sym_map.setdefault(
                sym_u,
                {
                    "trades": 0,
                    "wins": 0,
                    "consecutive_losses": 0,
                    "bias_penalty_pct": 0.0,
                    "ewma_return_pct": 0.0,
                    "last_mistake": None,
                    "last_trade_at": None,
                },
            )
            sm["trades"] += 1
            sm["last_trade_at"] = st["updated_at"]
            sm["ewma_return_pct"] = round(
                0.65 * float(sm["ewma_return_pct"]) + 0.35 * float(realized_pct), 4
            )
            if realized_pnl > 0:
                sm["wins"] += 1
                sm["consecutive_losses"] = 0
                sm["bias_penalty_pct"] = round(max(-0.2, float(sm["bias_penalty_pct"]) * 0.45 + 0.08), 4)
            else:
                sm["consecutive_losses"] = int(sm["consecutive_losses"]) + 1
                loss_mag = _clamp(abs(realized_pct) * 0.12, 0.15, 0.75)
                sm["bias_penalty_pct"] = round(
                    _clamp(float(sm["bias_penalty_pct"]) - loss_mag, -2.0, 0.3), 4
                )
                sm["last_mistake"] = mistake_type
                mistakes = list(st.get("recent_mistakes", []))
                mistakes.append(record)
                st["recent_mistakes"] = mistakes[-40:]

            # 3. Dynamic ensemble re-weighting (compare swing_ensemble vs deep_pytorch squared errors)
            err_map = st.setdefault("model_ewma_sq_err", {"swing_ensemble": 4.0, "deep_pytorch": 4.0})
            if predicted_swing_pct is not None and predicted_deep_pct is not None:
                e_sw = (float(realized_pct) - float(predicted_swing_pct)) ** 2
                e_dp = (float(realized_pct) - float(predicted_deep_pct)) ** 2
                err_map["swing_ensemble"] = round(0.75 * float(err_map["swing_ensemble"]) + 0.25 * min(64.0, e_sw), 4)
                err_map["deep_pytorch"] = round(0.75 * float(err_map["deep_pytorch"]) + 0.25 * min(64.0, e_dp), 4)
                inv_sw = 1.0 / max(0.25, float(err_map["swing_ensemble"]))
                inv_dp = 1.0 / max(0.25, float(err_map["deep_pytorch"]))
                raw_w_sw = _clamp(inv_sw / (inv_sw + inv_dp), 0.35, 0.85)
                st["adaptive_weights"] = {
                    "swing_ensemble": round(raw_w_sw, 3),
                    "deep_pytorch": round(1.0 - raw_w_sw, 3),
                }

            # 4. Fast L2-regularized online residual SGD step on entry features
            base_pred = predicted_swing_pct
            if base_pred is not None and entry_features:
                residual = _clamp(float(realized_pct) - float(base_pred), -8.0, 8.0)
                x = _extract_feature_vector(entry_features)
                w = np.asarray(st.get("linear_residual_weights") or [0.0] * len(ONLINE_FEATURE_NAMES), dtype=float)
                b_val = float(st.get("linear_residual_bias", 0.0))
                pred_res = float(np.dot(w, x) + b_val)
                err = residual - pred_res
                lr = 0.03
                l2_reg = 0.05
                w = np.clip((1.0 - lr * l2_reg) * w + lr * err * x, -0.65, 0.65)
                b_val = _clamp((1.0 - lr * l2_reg) * b_val + lr * err * 0.5, -0.60, 0.60)
                st["linear_residual_weights"] = [round(float(v), 5) for v in w]
                st["linear_residual_bias"] = round(float(b_val), 5)

            self._save()
            return record

    def append_llm_lesson(self, lesson: dict[str, Any]) -> None:
        with self._lock:
            lessons = list(self._state.get("llm_lessons", []))
            lessons.append(lesson)
            self._state["llm_lessons"] = lessons[-15:]
            self._state["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._save()

    async def run_llm_post_mortem(self, outcome_record: dict[str, Any], features: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Ask the live LLM agent to extract a reusable mistake lesson right after a closed trade."""
        if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("ALLOW_LIVE_LLM_IN_TESTS") != "1":
            return None
        from intelligence.ai_debate import ai_debate_engine

        sym = outcome_record.get("symbol", "UNKNOWN")
        pnl_pct = float(outcome_record.get("realized_pct", 0.0))
        prompt = (
            "You are a Quantitative Portfolio Post-Mortem AI. Inspect this closed trade and return STRICT JSON "
            "with keys: mistake_category, root_cause, actionable_rule (max 22 words), block_reentry (bool).\n"
            f"Trade: symbol={sym}, sector={outcome_record.get('sector')}, regime={outcome_record.get('regime')}, "
            f"entry={outcome_record.get('entry_price')}, exit={outcome_record.get('exit_price')}, "
            f"realized_pct={pnl_pct:.2f}%, realized_pnl_inr={outcome_record.get('realized_pnl')}, "
            f"pred_swing_pct={outcome_record.get('predicted_swing_pct')}, pred_deep_pct={outcome_record.get('predicted_deep_pct')}, "
            f"exit_reason={outcome_record.get('reason')}, mistake_type={outcome_record.get('mistake_type')}.\n"
            f"Entry context: {json.dumps(features or {}, default=str)[:500]}"
        )
        import asyncio
        text = await asyncio.to_thread(ai_debate_engine.generate_text, prompt, temperature=0.1, max_output_tokens=220)
        if not text:
            return None
        clean = text.strip()
        if clean.startswith("```"):
            clean = clean.strip("`").removeprefix("json").strip()
        try:
            parsed = json.loads(clean)
            if not isinstance(parsed, dict) or not parsed.get("actionable_rule"):
                return None
            lesson = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "symbol": sym,
                "realized_pct": pnl_pct,
                "mistake_category": str(parsed.get("mistake_category", outcome_record.get("mistake_type", "lesson"))),
                "root_cause": str(parsed.get("root_cause", ""))[:220],
                "actionable_rule": str(parsed.get("actionable_rule", ""))[:220],
                "block_reentry": bool(parsed.get("block_reentry", False)),
            }
            self.append_llm_lesson(lesson)
            return lesson
        except (ValueError, TypeError):
            return None

    def get_ensemble_weights(self) -> tuple[float, float]:
        with self._lock:
            w = self._state.get("adaptive_weights") or {}
            sw = float(w.get("swing_ensemble", 0.72))
            dp = float(w.get("deep_pytorch", 0.28))
            total = sw + dp
            if total <= 0:
                return 0.72, 0.28
            return round(sw / total, 4), round(dp / total, 4)

    def adjust_prediction(
        self,
        *,
        symbol: str,
        sector: str = "OTHER",
        regime: str = "trending",
        features: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute fast online residual adjustment & mistake cooldown veto for a live candidate."""
        sym_u = str(symbol or "").strip().upper()
        sec_k = str(sector or "OTHER").strip().upper()
        reg_k = str(regime or "trending").strip().lower()
        with self._lock:
            st = self._state
            clean_cnt = int(st.get("clean_outcomes_count", 0))
            if clean_cnt == 0:
                return {
                    "adjustment_pct": 0.0,
                    "size_multiplier": 1.0,
                    "cooldown_veto": False,
                    "veto_reason": None,
                    "symbol_consecutive_losses": 0,
                }

            sym_mem = (st.get("symbol_memory") or {}).get(sym_u, {})
            cons_losses = int(sym_mem.get("consecutive_losses", 0))
            sym_penalty = float(sym_mem.get("bias_penalty_pct", 0.0))

            # Veto immediate re-entry if symbol had >=2 consecutive stopouts/losses recently
            cooldown_veto = False
            veto_reason = None
            if cons_losses >= 2:
                last_at = str(sym_mem.get("last_trade_at") or "")
                days_since = 99
                if last_at:
                    try:
                        dt = datetime.fromisoformat(last_at.replace("Z", "+00:00"))
                        days_since = max(0, (datetime.now(timezone.utc) - dt).days)
                    except ValueError:
                        days_since = 99
                if days_since < 5:
                    cooldown_veto = True
                    veto_reason = (
                        f"Online learner cooldown on {sym_u}: {cons_losses} consecutive losses "
                        f"({sym_mem.get('last_mistake', 'mistake')}) within {days_since}d."
                    )

            reg_b = (st.get("regime_stats") or {}).get(reg_k, {})
            reg_bias = _clamp(float(reg_b.get("ewma_ret_pct", 0.0)) * 0.10, -0.40, 0.40) if reg_b.get("trades", 0) >= 2 else 0.0

            sec_b = (st.get("sector_stats") or {}).get(sec_k, {})
            sec_bias = _clamp(float(sec_b.get("ewma_ret_pct", 0.0)) * 0.08, -0.35, 0.35) if sec_b.get("trades", 0) >= 2 else 0.0

            w = np.asarray(st.get("linear_residual_weights") or [0.0] * len(ONLINE_FEATURE_NAMES), dtype=float)
            b_val = float(st.get("linear_residual_bias", 0.0))
            x = _extract_feature_vector(features)
            feat_res = _clamp(float(np.dot(w, x) + b_val), -0.80, 0.80) if clean_cnt >= 2 else 0.0

            total_adj = round(_clamp(sym_penalty + reg_bias + sec_bias + feat_res, -1.50, 1.25), 3)

            # Fast risk scaling factor from recent regime & global win rate
            recent = [o for o in st.get("outcomes", [])[-8:] if not o.get("quarantined_anomaly")]
            size_mult = 1.0
            if len(recent) >= 4:
                gw = sum(o["realized_pnl"] for o in recent if o["realized_pnl"] > 0)
                gl = abs(sum(o["realized_pnl"] for o in recent if o["realized_pnl"] <= 0))
                pf = (gw / gl) if gl > 0 else (2.0 if gw > 0 else 1.0)
                exp = sum(o["realized_pnl"] for o in recent) / len(recent)
                if exp < 0.0 or pf < 0.90:
                    size_mult = 0.65
                elif pf >= 1.6 and exp > 0:
                    size_mult = 1.15

            return {
                "adjustment_pct": total_adj,
                "size_multiplier": round(size_mult, 2),
                "cooldown_veto": cooldown_veto,
                "veto_reason": veto_reason,
                "symbol_consecutive_losses": cons_losses,
            }

    def recent_lessons_prompt_block(self, limit: int = 5) -> str:
        """Format latest distilled LLM & quantitative mistake lessons to inject into AI prompts."""
        with self._lock:
            lessons = list(self._state.get("llm_lessons", []))[-limit:]
            mistakes = list(self._state.get("recent_mistakes", []))[-3:]
            if not lessons and not mistakes:
                return ""
            parts: list[str] = ["RECENT SELF-LEARNED LESSONS FROM PAST TRADES:"]
            for ls in lessons:
                parts.append(f"- [{ls.get('symbol')} {ls.get('realized_pct', 0):+.2f}%] {ls.get('actionable_rule')}")
            for mk in mistakes:
                if not any(ls.get("symbol") == mk.get("symbol") for ls in lessons):
                    parts.append(
                        f"- [{mk.get('symbol')} {mk.get('realized_pct', 0):+.2f}% | {mk.get('mistake_type')}] {mk.get('reason')}"
                    )
            return "\n".join(parts)

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            st = self._state
            return {
                "updated_at": st.get("updated_at"),
                "total_recorded_outcomes": st.get("total_recorded_outcomes", 0),
                "clean_outcomes_count": st.get("clean_outcomes_count", 0),
                "split_artifacts_quarantined": st.get("split_artifacts_quarantined", 0),
                "adaptive_weights": dict(st.get("adaptive_weights") or {}),
                "model_ewma_sq_err": dict(st.get("model_ewma_sq_err") or {}),
                "regime_stats": dict(st.get("regime_stats") or {}),
                "sector_stats": dict(st.get("sector_stats") or {}),
                "symbol_memory": dict(st.get("symbol_memory") or {}),
                "recent_mistakes": list(st.get("recent_mistakes") or [])[-8:],
                "llm_lessons": list(st.get("llm_lessons") or [])[-8:],
                "linear_residual_bias": st.get("linear_residual_bias", 0.0),
            }


online_learner = OnlineLearner()
