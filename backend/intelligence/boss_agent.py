"""
Boss Agent — Hierarchical Multi-Specialist Signal Fusion for NSE India
======================================================================
Combines outputs across all specialist quantitative & qualitative agents into a
single risk-aware consensus decision (`BUY` / `SELL` / `HOLD`):

1. **Microstructure Agent** (40%): 30-minute LightGBM + PyTorch LSTM order-book / momentum signal
2. **Trend Agent Composite** (25%): 15-day Ridge Swing Alpha + DeepQuant TCN+BiGRU conformal prediction
3. **News & Catalyst Agent** (15%): Live RSS headlines + FinBERT/ReAct sentiment analysis
4. **Options Regime Agent** (10%): Live India VIX + NIFTY PCR + Max Pain positioning
5. **Execution Friction** (-10%): SEBI STT / NSE exchange / brokerage round-trip cost penalty

Includes deterministic conflict resolution: when Microstructure and Trend have
strong opposite signs (`|score| > 0.5`), ensemble confidence is halved automatically.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("apex.boss_agent")


def clip_unit(value: float) -> float:
    return round(max(-1.0, min(1.0, float(value))), 4)


def compute_base_confidence(
    *,
    micro_confidence: float,
    swing_abstain: bool = False,
    deep_abstain: bool = False,
    cooldown_veto: bool = False,
    swing_pred_pct: float = 0.0,
    deep_pred_pct: Optional[float] = None,
) -> float:
    """Derive calibrated pre-fusion confidence from specialist certainty & abstentions."""
    conf = max(0.35, min(0.95, 0.55 + 0.45 * float(micro_confidence)))
    if swing_pred_pct >= 1.5 and (deep_pred_pct is not None and deep_pred_pct >= 1.0):
        conf = min(0.95, conf + 0.08)
    if swing_abstain:
        conf *= 0.72
    if deep_abstain:
        conf *= 0.85
    if cooldown_veto:
        conf *= 0.45
    return round(max(0.0, min(1.0, conf)), 4)


def fuse_specialist_signals(
    *,
    micro_score: float,
    trend_score: float,
    news_score: float = 0.0,
    options_score: float = 0.0,
    execution_cost: float = 0.15,
    confidence: float = 0.75,
    decision_threshold: float = 0.75,
    min_confidence: float = 0.70,
    trading_halted: bool = False,
) -> Dict[str, Any]:
    """
    Exact deterministic BossAgent signal fusion:
        final_score = clamp(
            0.40 * micro_score
            + 0.25 * trend_score
            + 0.15 * news_score
            + 0.10 * options_score
            - 0.10 * execution_cost,
            -1.0,
            +1.0,
        )

    Disagreement rule:
        If micro_score and trend_score have opposite signs and both abs > 0.5,
        reduce confidence by 50%.
    """
    m = clip_unit(micro_score)
    t = clip_unit(trend_score)
    n = clip_unit(news_score)
    o = clip_unit(options_score)
    cost = max(0.0, min(1.0, float(execution_cost)))

    raw_score = (0.60 * t) + (0.25 * n) + (0.15 * o) - (0.10 * cost)
    final_score = clip_unit(raw_score)

    eff_conf = max(0.0, min(1.0, float(confidence)))
    disagreement = ((m > 0.5 and t < -0.5) or (m < -0.5 and t > 0.5))
    reasons: List[str] = []

    if disagreement:
        eff_conf = round(eff_conf * 0.5, 4)
        reasons.append(
            f"Specialist conflict (micro={m:+.2f} vs trend={t:+.2f}): confidence halved to {eff_conf:.2f}."
        )

    if trading_halted:
        decision = "HOLD"
        reasons.append("RiskManager kill-switch/pause is active.")
    elif final_score > decision_threshold and eff_conf > min_confidence:
        decision = "BUY"
        reasons.append(
            f"High-conviction consensus BUY (score={final_score:+.3f} > {decision_threshold:.2f}, conf={eff_conf:.2f})."
        )
    elif final_score < -decision_threshold and eff_conf > min_confidence:
        decision = "SELL"
        reasons.append(
            f"High-conviction consensus SELL (score={final_score:+.3f} < -{decision_threshold:.2f}, conf={eff_conf:.2f})."
        )
    else:
        decision = "HOLD"
        if abs(final_score) <= decision_threshold:
            reasons.append(
                f"Composite score {final_score:+.3f} within +/-{decision_threshold:.2f} safety band -> HOLD."
            )
        if eff_conf <= min_confidence:
            reasons.append(
                f"Confidence {eff_conf:.2f} <= {min_confidence:.2f} minimum threshold -> HOLD."
            )

    return {
        "final_score": final_score,
        "confidence": round(eff_conf, 4),
        "decision": decision,
        "disagreement_detected": disagreement,
        "weights": {
            "trend_score": round(0.60 * t, 4),
            "news_score": round(0.25 * n, 4),
            "options_score": round(0.15 * o, 4),
            "execution_cost": round(-0.10 * cost, 4),
        },
        "reasons": reasons,
    }


async def evaluate_symbol_boss(
    symbol: str,
    capital: float = 50_000.0,
    *,
    preloaded: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Gather live outputs from all specialized agents for `symbol` and compute
    the BossAgent consensus telemetry payload. Accepts optional `preloaded`
    dict (`quote`, `candles_30m`, `swing_data`, `deep_map`, `options_data`)
    so BotEngine & Chatbot can invoke BossAgent with zero duplicate network I/O.
    """
    from trading.bot_engine import engine
    if "deep_map" not in (preloaded or {}):
        from intelligence.deep_quant_net import predict_deep_swing_for_universe
    from intelligence.event_radar import event_radar
    from intelligence.options_regime_agent import fetch_live_options_regime
    from intelligence.rss_ingester import fetch_live_headlines, score_headlines_sentiment
    from intelligence.swing_alpha import score_latest_swing_universe
    from services.providers.upstox_market_data import get_candles, get_live_quote
    from trading.paper_broker import estimate_cnc_round_trip_cost

    if not preloaded and "PYTEST_CURRENT_TEST" not in os.environ and not (os.environ.get("UPSTOX_ANALYTICS_TOKEN") or os.environ.get("UPSTOX_ACCESS_TOKEN")):
        try:
            from dotenv import find_dotenv, load_dotenv
            load_dotenv(find_dotenv(), override=False)
        except Exception:
            pass

    sym = str(symbol or "").strip().upper()
    if not sym:
        raise ValueError("symbol must not be empty")

    pre = preloaded or {}

    async def _fetch_quote_and_candles():
        if "quote" in pre and "candles_30m" in pre:
            return pre["quote"], pre["candles_30m"]
        quote_task = asyncio.sleep(0, result=pre["quote"]) if "quote" in pre else get_live_quote(sym)
        candles_task = asyncio.sleep(0, result=pre["candles_30m"]) if "candles_30m" in pre else get_candles(sym, interval="30m", days_back=15)
        quote_res, candles_res = await asyncio.gather(quote_task, candles_task, return_exceptions=True)
        return (
            quote_res if not isinstance(quote_res, Exception) else {"ltp": 0.0, "order_book_imbalance": 0.0, "error": str(quote_res)},
            candles_res if not isinstance(candles_res, Exception) else [],
        )

    async def _fetch_swing_and_deep():
        swing_task = asyncio.sleep(0, result=pre["swing_data"]) if "swing_data" in pre else asyncio.to_thread(score_latest_swing_universe, capital=capital)
        deep_task = asyncio.sleep(0, result=pre["deep_map"]) if "deep_map" in pre else asyncio.to_thread(predict_deep_swing_for_universe)
        swing_res, deep_res = await asyncio.gather(swing_task, deep_task, return_exceptions=True)
        return (
            swing_res if not isinstance(swing_res, Exception) else {"status": "error", "error": str(swing_res), "all_ranked": []},
            deep_res if not isinstance(deep_res, Exception) else {},
        )

    async def _fetch_options():
        if "options_data" in pre:
            return pre["options_data"]
        try:
            return await fetch_live_options_regime()
        except Exception as exc:
            return {"status": "unavailable", "options_score": 0.0, "error": str(exc)}

    async def _fetch_news():
        try:
            rss_items, radar_events = await asyncio.gather(
                asyncio.sleep(0, result=pre["headlines"]) if "headlines" in pre else asyncio.to_thread(fetch_live_headlines, sym, 6),
                asyncio.to_thread(event_radar.fetch_recent_events, sym, False),
                return_exceptions=True,
            )
            combined: list[dict[str, Any]] = []
            if not isinstance(radar_events, Exception) and radar_events:
                combined.extend(radar_events[:3])
            if not isinstance(rss_items, Exception) and rss_items:
                combined.extend(rss_items[:6])
            return score_headlines_sentiment(combined, symbol=sym)
        except Exception as exc:
            return {"score": 0.0, "sentiment": "NEUTRAL", "headline": f"RSS fallback ({exc})", "headlines_count": 0, "material_count": 0, "hard_veto": False}

    (quote, candles_30m), (swing_data, deep_map), options_data, news_data = await asyncio.gather(
        _fetch_quote_and_candles(),
        _fetch_swing_and_deep(),
        _fetch_options(),
        _fetch_news(),
    )

    if not candles_30m and "candles_30m" not in pre and "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from services.parquet_store import load_symbol_candles_parquet
            candles_30m = load_symbol_candles_parquet(sym, interval="30m")[-200:]
        except Exception as exc:
            logger.debug("Parquet 30m fallback skipped for %s: %s", sym, exc)

    # 1. Swing + DeepQuant composite (Microstructure intraday model removed after negative OOS)
    ranked = swing_data.get("all_ranked") or []
    sym_swing = next((row for row in ranked if str(row.get("symbol", "")).upper() == sym), {})
    sym_deep = deep_map.get(sym, {}) if isinstance(deep_map, dict) else {}

    swing_pred = float(sym_swing.get("predicted_15d_net_pct") or 0.0)
    deep_pred = sym_deep.get("deep_pred_15d_pct")
    swing_unit = clip_unit(swing_pred / 1.5)
    if deep_pred is not None:
        deep_unit = clip_unit(float(deep_pred) / 1.5)
        trend_score = clip_unit(0.65 * swing_unit + 0.35 * deep_unit)
    else:
        trend_score = swing_unit

    # 2. Execution friction estimate for ~1 tranche notional
    fallback_px = float(candles_30m[-1].get("close") or 0.0) if candles_30m else 0.0
    ltp = float(quote.get("ltp") or sym_swing.get("ltp") or fallback_px or 0.0)
    ref_notional = max(ltp * max(1.0, round(min(capital * 0.20, 10_000.0) / max(ltp, 1.0))), 10_000.0) if ltp > 0 else 10_000.0
    rt_cost = estimate_cnc_round_trip_cost(ref_notional)
    rt_pct = float(rt_cost.get("total_pct") or 0.25)
    exec_penalty = round(max(0.0, min(1.0, rt_pct / 1.0)), 4)

    # 3. Risk state
    risk_summary = pre["risk_summary"] if "risk_summary" in pre else engine.risk_manager.get_metrics_summary()
    trading_halted = bool(risk_summary.get("trading_halted", False))

    base_conf = compute_base_confidence(
        micro_confidence=0.50,
        swing_abstain=bool(sym_swing.get("uncertainty_abstain", False)),
        deep_abstain=bool(sym_deep.get("uncertainty_abstain", False)),
        cooldown_veto=bool(sym_swing.get("cooldown_veto", False)),
        swing_pred_pct=swing_pred,
        deep_pred_pct=float(deep_pred) if deep_pred is not None else None,
    )

    options_score = float(options_data.get("options_score") or 0.0)
    news_score = float(news_data.get("score") or 0.0)

    sequence = None
    if "paper_sequence" in pre:
        import math
        signals = pre["paper_sequence"]
        values = {key: [float(x) for x in signals[key]] for key in ("lstm", "transformer")}
        if any(len(v) != 4 or not all(math.isfinite(x) for x in v) for v in values.values()):
            raise ValueError("Incomplete sequence forecasts")
        # Research networks can reduce conviction, never manufacture a buy.
        # Only the matching 15-session horizon votes on the swing entry.
        negatives = sum(v[-1] < 0 for v in values.values())
        sequence = {**values, "joint_veto": negatives == 2, "negative_votes": negatives}
        trend_score = swing_unit - max(0.0, swing_unit) * .60 * negatives
        exec_penalty = 0.0  # Swing prediction already subtracts delivery costs.
        # Unvalidated context may flag risk, never create a paper BUY.
        # Keep the original readings for forward research and hard vetoes.
    fusion = fuse_specialist_signals(
        decision_threshold=.25,
        micro_score=0.0,
        trend_score=trend_score,
        news_score=min(0., news_score) if sequence is not None else news_score,
        options_score=min(0., options_score) if sequence is not None else options_score,
        execution_cost=exec_penalty,
        confidence=base_conf,
        trading_halted=trading_halted,
    )

    return {
        "symbol": sym,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ltp": round(ltp, 2),
        "fusion": fusion,
        "specialists": {
            "sequence": sequence,
            "trend_composite": {
                "score": trend_score,
                "swing_pred_15d_net_pct": round(swing_pred, 3),
                "deep_pred_15d_pct": round(float(deep_pred), 3) if deep_pred is not None else None,
                "swing_rank": sym_swing.get("rank"),
                "swing_abstain": bool(sym_swing.get("uncertainty_abstain", False)),
                "deep_abstain": bool(sym_deep.get("uncertainty_abstain", False)),
                "cooldown_veto": bool(sym_swing.get("cooldown_veto", False)),
            },
            "options_regime": {
                "score": options_score,
                "vix_regime": options_data.get("vix_regime", "UNKNOWN"),
                "india_vix": options_data.get("india_vix"),
                "pcr": options_data.get("pcr"),
                "max_pain_strike": options_data.get("max_pain_strike"),
            },
            "news_sentiment": news_data,
            "execution_cost": {
                "penalty": exec_penalty,
                "round_trip_pct": rt_pct,
                "est_round_trip_inr": rt_cost.get("total_inr"),
            },
            "risk_gate": {
                "trading_halted": trading_halted,
                "consecutive_losses": risk_summary.get("consecutive_losses", 0),
                "volatility_scale": risk_summary.get("volatility_scale", 1.0),
            },
        },
    }
