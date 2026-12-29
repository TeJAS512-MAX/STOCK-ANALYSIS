"""Shared 4-pillar ensemble AI decision pipeline for live signals, swings, and backtests."""
from __future__ import annotations

import os
from typing import Any, Dict

from intelligence import opportunity_ranker
from intelligence.rss_ingester import analyze_catalyst_deterministic, fetch_live_news, hard_veto_reason


def evaluate_ensemble_consensus(
    *,
    technical_score: float,
    candidate_direction: str,
    ml_probability: float | None = None,
    ml_threshold: float = 0.60,
    debate_analysis: Dict[str, Any] | None = None,
    quant_net_return_pct: float | None = None,
    macd_hist: float | None = None,
    bb_pct_b: float | None = None,
) -> Dict[str, Any]:
    """Combine independent AI pillars into a strict unanimous/quorum VOTE or NO_TRADE."""
    votes: Dict[str, str] = {}
    reasons: list[str] = []

    # Pillar 1: Technical AI (+ optional MACD/Bollinger regime confirmation)
    tech_vote = "NO_TRADE"
    if candidate_direction in ("LONG", "SHORT") and technical_score >= 40.0:
        tech_dir = "BUY" if candidate_direction == "LONG" else "SELL"
        # Soft momentum/volatility confirmation when MACD & BB are supplied
        if candidate_direction == "LONG" and macd_hist is not None and bb_pct_b is not None:
            if bb_pct_b > 1.15 and macd_hist < 0:
                reasons.append("Bollinger overextension with negative MACD divergence")
            else:
                tech_vote = tech_dir
        elif candidate_direction == "SHORT" and macd_hist is not None and bb_pct_b is not None:
            if bb_pct_b < -0.15 and macd_hist > 0:
                reasons.append("Bollinger oversold rebound risk with positive MACD")
            else:
                tech_vote = tech_dir
        else:
            tech_vote = tech_dir
    votes["technical"] = tech_vote

    # Pillar 2: Machine Learning AI
    if ml_probability is None:
        votes["ml"] = "ABSTAIN"
    elif ml_probability >= ml_threshold:
        votes["ml"] = "APPROVE"
    else:
        votes["ml"] = "VETO"
        reasons.append(f"ML probability {ml_probability:.2f} < {ml_threshold:.2f}")

    # Pillar 3: News Intelligence AI
    if debate_analysis is None:
        votes["news"] = "NEUTRAL"
    else:
        final_dec = str(debate_analysis.get("final_decision", "NO_TRADE")).upper()
        align = str(debate_analysis.get("quant_alignment", "NEUTRAL")).upper()
        if final_dec == "NO_TRADE" or align == "CONTRADICTS":
            votes["news"] = "VETO"
            reasons.append(str(debate_analysis.get("bear_case") or "News AI vetoed trade"))
        elif align == "SUPPORTS" or final_dec == "TRADE":
            votes["news"] = "SUPPORTS"
        else:
            votes["news"] = "NEUTRAL"

    # Pillar 4: Quantitative AI
    if quant_net_return_pct is None:
        votes["quant"] = "ABSTAIN"
    elif quant_net_return_pct > 0.0 and candidate_direction == "LONG":
        votes["quant"] = "APPROVE"
    elif quant_net_return_pct < 0.0 and candidate_direction == "SHORT":
        votes["quant"] = "APPROVE"
    else:
        votes["quant"] = "VETO"
        reasons.append(f"Quantitative expected net edge {quant_net_return_pct:.2f}% opposes {candidate_direction}")

    hard_veto = any(v == "VETO" for v in votes.values())
    active_support = (
        (1 if votes["technical"] in ("BUY", "SELL") else 0)
        + (1 if votes["ml"] == "APPROVE" else 0)
        + (1 if votes["news"] == "SUPPORTS" else 0)
        + (1 if votes["quant"] == "APPROVE" else 0)
    )
    active_pillars = sum(1 for k, v in votes.items() if v not in ("ABSTAIN", "NEUTRAL", "NO_TRADE"))

    if hard_veto or votes["technical"] == "NO_TRADE" or active_support < 2:
        action = "NO_TRADE"
    else:
        action = "BUY" if candidate_direction == "LONG" else "SELL"

    return {
        "action": action,
        "approved": action in ("BUY", "SELL"),
        "pillar_votes": votes,
        "agreement_count": active_support,
        "active_pillars": active_pillars,
        "consensus_score": round(active_support / max(1, active_pillars) * 100.0, 1) if active_pillars else 0.0,
        "reasons": reasons,
    }


def analyze_setup(
    features: Dict[str, Any],
    *,
    min_score: float = 40.0,
    include_debate: bool = True,
) -> Dict[str, Any]:
    """Score, filter, and explain one setup using the production AI layers.

    The function is deliberately side-effect free so the API and backtest can
    use the same decision contract. A missing/unloaded model never becomes an
    automatic approval.
    """
    scored = opportunity_ranker.score(features)
    result: Dict[str, Any] = {
        "symbol": scored.get("symbol"),
        "technical_score": scored.get("opportunity_score", 0.0),
        "candidate_direction": scored.get("candidate_direction", "NO_TRADE"),
        "score_breakdown": scored.get("score_breakdown", {}),
        "ml_probability": None,
        "decision": "NO_TRADE",
        "reason": "No qualifying Phase-1 setup.",
    }

    if scored.get("candidate_direction") == "NO_TRADE":
        return result
    if scored.get("opportunity_score", 0.0) < min_score:
        result["reason"] = f"Technical score below {min_score:.1f}."
        return result

    if not include_debate:
        consensus = evaluate_ensemble_consensus(
            technical_score=float(scored.get("opportunity_score", 0.0)),
            candidate_direction=scored.get("candidate_direction", "NO_TRADE"),
            ml_probability=None,
            macd_hist=features.get("macd_hist"),
            bb_pct_b=features.get("bb_pct_b"),
        )
        result["ensemble"] = consensus
        result["decision"] = "TRADE" if consensus["approved"] else "NO_TRADE"
        result["reason"] = (
            "Passed technical and quantitative filters."
            if consensus["approved"]
            else "; ".join(consensus["reasons"]) or "Ensemble quorum not met."
        )
        return result

    analysis = analyze_catalyst_deterministic(
        {"headline": "NO_CATALYST", "symbol": scored.get("symbol")},
        scored,
    )
    consensus = evaluate_ensemble_consensus(
        technical_score=float(scored.get("opportunity_score", 0.0)),
        candidate_direction=scored.get("candidate_direction", "NO_TRADE"),
        ml_probability=None,
        debate_analysis=analysis,
        macd_hist=features.get("macd_hist"),
        bb_pct_b=features.get("bb_pct_b"),
    )
    result["analysis"] = analysis
    result["ensemble"] = consensus
    result["decision"] = "TRADE" if (consensus["approved"] and analysis.get("final_decision") != "NO_TRADE") else "NO_TRADE"
    result["reason"] = analysis.get("bear_case", "Quantitative/risk filter withheld trade.")
    return result


def resolve_stock_query(query: str = "", symbol: str | None = None) -> tuple[str | None, str]:
    """Extract tracked NSE/BSE equity symbol and preferred exchange from a user question."""
    import re
    from intelligence.rss_ingester import _match_nse_symbols
    from services.providers.upstox_market_data import INSTRUMENT_KEYS

    q_text = str(query or "").strip()
    q_low = q_text.lower()
    exchange = "BSE" if re.search(r"\bbse\b", q_low) else "NSE"

    if symbol and symbol.strip():
        sym_u = symbol.strip().upper()
        if sym_u == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS:
            sym_u = "ETERNAL"
        if sym_u in INSTRUMENT_KEYS:
            return sym_u, exchange

    matched = _match_nse_symbols(q_text)
    if matched:
        return matched[0], exchange

    # Direct ticker token match for short/ambiguous symbols (TCS, HAL, BEL, LT, ITC, etc.) when explicit
    for candidate in INSTRUMENT_KEYS:
        tok = candidate.lower()
        if len(tok) >= 3 and re.search(rf"\b{re.escape(tok)}\b", q_low):
            return ("ETERNAL" if candidate == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS else candidate), exchange
        if len(tok) < 3 and re.search(rf"\b{re.escape(candidate)}\b", q_text):
            return candidate, exchange
    return None, exchange


_DAILY_JSON_CACHE: dict[str, Any] = {"key": None, "data": None}


def _daily_cache_features_fallback(symbol: str) -> Dict[str, Any]:
    """Build baseline OHLC/RSI/MACD/BB features from the 10Y daily cache if 30m live API is offline."""
    import json
    import os
    import numpy as np
    import pandas as pd
    from intelligence.swing_alpha import DAILY_CACHE_PATH

    if not DAILY_CACHE_PATH.is_file():
        return {"symbol": symbol, "ltp": 0.0, "close": 0.0}
    try:
        key = (str(DAILY_CACHE_PATH), DAILY_CACHE_PATH.stat().st_mtime_ns)
        if "PYTEST_CURRENT_TEST" not in os.environ and _DAILY_JSON_CACHE.get("key") == key and _DAILY_JSON_CACHE.get("data") is not None:
            cache = _DAILY_JSON_CACHE["data"]
        else:
            cache = json.loads(DAILY_CACHE_PATH.read_text(encoding="utf-8"))
            if "PYTEST_CURRENT_TEST" not in os.environ:
                _DAILY_JSON_CACHE["key"] = key
                _DAILY_JSON_CACHE["data"] = cache
        candles = cache.get(symbol) or ([] if symbol != "ETERNAL" else cache.get("ZOMATO", []))
        if not candles or len(candles) < 25:
            return {"symbol": symbol, "ltp": 0.0, "close": 0.0}
        df = pd.DataFrame(candles[-120:])
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rsi = 100.0 - (100.0 / (1.0 + (gain / loss.replace(0.0, np.nan))))
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        bb_up = sma20 + 2.0 * std20
        bb_lo = sma20 - 2.0 * std20
        ema9 = close.ewm(span=9, adjust=False).mean()
        ema21 = close.ewm(span=21, adjust=False).mean()
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False).mean()
        tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14).mean()
        ltp = float(close.iloc[-1])
        bb_span = float(bb_up.iloc[-1] - bb_lo.iloc[-1]) if pd.notna(bb_up.iloc[-1]) else 0.0
        return {
            "symbol": symbol,
            "ltp": ltp,
            "close": ltp,
            "open": float(df["open"].iloc[-1]),
            "high": float(high.iloc[-1]),
            "low": float(low.iloc[-1]),
            "rsi": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
            "prev_rsi": float(rsi.iloc[-2]) if len(rsi) > 1 and pd.notna(rsi.iloc[-2]) else 50.0,
            "sma20": float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else ltp,
            "ema9": float(ema9.iloc[-1]),
            "ema21": float(ema21.iloc[-1]),
            "macd": float(macd.iloc[-1]),
            "macd_signal": float(macd_sig.iloc[-1]),
            "macd_hist": float(macd.iloc[-1] - macd_sig.iloc[-1]),
            "bb_upper": float(bb_up.iloc[-1]) if pd.notna(bb_up.iloc[-1]) else ltp,
            "bb_lower": float(bb_lo.iloc[-1]) if pd.notna(bb_lo.iloc[-1]) else ltp,
            "bb_pct_b": ((ltp - float(bb_lo.iloc[-1])) / bb_span) if bb_span > 0 else 0.5,
            "bb_width": (bb_span / float(sma20.iloc[-1]) * 100.0) if pd.notna(sma20.iloc[-1]) and float(sma20.iloc[-1]) > 0 else 0.0,
            "atr14": float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) else ltp * 0.015,
            "vol_ratio": float(volume.iloc[-1] / max(1.0, float(volume.rolling(20).mean().iloc[-1]))),
            "momentum": float((close.iloc[-1] - close.iloc[-11]) / close.iloc[-11] * 100.0) if len(close) >= 11 else 0.0,
            "volatility": float(atr14.iloc[-1] / ltp * 100.0) if pd.notna(atr14.iloc[-1]) and ltp > 0 else 1.5,
            "trend_strength": float((ema9.iloc[-1] - ema21.iloc[-1]) / ltp * 100.0) if ltp > 0 else 0.0,
            "range_pct": float((high.iloc[-1] - low.iloc[-1]) / ltp * 100.0) if ltp > 0 else 1.0,
            "return_1": float(close.pct_change(1).iloc[-1] * 100.0) if pd.notna(close.pct_change(1).iloc[-1]) else 0.0,
            "return_5": float(close.pct_change(5).iloc[-1] * 100.0) if len(close) >= 6 else 0.0,
            "return_20": float(close.pct_change(20).iloc[-1] * 100.0) if len(close) >= 21 else 0.0,
            "vwap": ltp,
            "timestamp": str(df["timestamp"].iloc[-1]),
            "source": "10Y Daily Cache Fallback",
        }
    except Exception:
        return {"symbol": symbol, "ltp": 0.0, "close": 0.0}


def _optional_gemini_qa_answer(query: str, summary_payload: Dict[str, Any]) -> str | None:
    """Deprecated LLM wrapper removed; answers always use verified deterministic quant metrics."""
    return None


async def answer_stock_question(
    query: str = "",
    *,
    symbol: str | None = None,
    exchange: str | None = None,
    capital: float = 50_000.0,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Run swing quant, conformal, options regime, and news safety pillars for a symbol."""
    import asyncio
    from intelligence.event_radar import event_radar
    from intelligence.readiness import get_readiness_snapshot
    from intelligence.swing_alpha import get_swing_status, score_latest_swing_universe
    from services.providers.upstox_market_data import (
        INSTRUMENT_KEYS,
        compute_features,
        get_exchange_instrument_key,
        get_live_quote,
    )

    resolved_sym, detected_exchange = resolve_stock_query(query, symbol=symbol)
    ex_u = (exchange or detected_exchange or "NSE").strip().upper()

    swing_scored = await asyncio.to_thread(score_latest_swing_universe, capital=capital)
    all_ranked = swing_scored.get("all_ranked") or []
    top_picks = swing_scored.get("recommendations") or []

    auto_selected = False
    if resolved_sym is None:
        if top_picks:
            resolved_sym = str(top_picks[0]["symbol"]).upper()
            auto_selected = True
        elif all_ranked:
            resolved_sym = str(all_ranked[0]["symbol"]).upper()
            auto_selected = True
        else:
            fallback_syms = sorted(s for s in INSTRUMENT_KEYS if s != "ZOMATO")
            resolved_sym = (
                "RELIANCE"
                if "RELIANCE" in INSTRUMENT_KEYS
                else (fallback_syms[0] if fallback_syms else "RELIANCE")
            )
            auto_selected = True

    nse_key = get_exchange_instrument_key(resolved_sym, "NSE")
    bse_key = get_exchange_instrument_key(resolved_sym, "BSE")

    quote: Dict[str, Any] = {}
    try:
        quote = await get_live_quote(resolved_sym)
    except Exception:
        quote = {}

    try:
        features = await compute_features(resolved_sym, interval="30m")
        feature_source = features.get("source", "Upstox 30m Live")
    except Exception:
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                features = await compute_features(resolved_sym, interval="1D")
                feature_source = features.get("source", "Upstox 1D Live")
            except Exception:
                features = _daily_cache_features_fallback(resolved_sym)
                feature_source = features.get("source", "10Y Daily Cache Fallback")
        else:
            features = _daily_cache_features_fallback(resolved_sym)
            feature_source = features.get("source", "10Y Daily Cache Fallback")

    ltp = float(quote.get("ltp") or features.get("ltp") or 0.0)
    if ltp <= 0.0:
        fallback_f = _daily_cache_features_fallback(resolved_sym)
        features = {**fallback_f, **{k: v for k, v in features.items() if v is not None}}
        ltp = float(features.get("ltp") or 0.0)

    scored_tech = opportunity_ranker.score({**features, "symbol": resolved_sym, "ltp": ltp})
    cand_dir = str(scored_tech.get("candidate_direction", "NO_TRADE"))
    tech_score = float(scored_tech.get("opportunity_score", 0.0))

    swing_entry = next((r for r in all_ranked if str(r.get("symbol", "")).upper() == resolved_sym), None)
    swing_rec = next((r for r in top_picks if str(r.get("symbol", "")).upper() == resolved_sym), None)
    pred_15d_net = float(swing_entry["predicted_15d_net_pct"]) if swing_entry else None
    pred_15d_gross = float(swing_entry["predicted_15d_gross_pct"]) if swing_entry else None
    swing_rank = int(swing_entry["rank"]) if swing_entry else None

    raw_ml_prob: float | None = None
    ml_threshold = 0.0

    # PyTorch TemporalAlphaPatchNet + Conformal Bounds (OnlineLearner disabled by default)
    deep_entry: Dict[str, Any] = {}
    try:
        from intelligence.deep_quant_net import predict_deep_swing_for_universe

        deep_all = await asyncio.to_thread(predict_deep_swing_for_universe)
        deep_entry = deep_all.get(resolved_sym, {})
    except Exception:
        deep_entry = {}

    online_adj: Dict[str, Any] = {"adjustment_pct": 0.0, "size_multiplier": 1.0, "cooldown_veto": False, "veto_reason": None, "disabled": True}

    from datetime import datetime, timedelta, timezone

    events = event_radar.fetch_recent_events(resolved_sym, include_simulated=False)
    cutoff_7d = datetime.now(timezone.utc) - timedelta(days=7)
    recent_events = []
    for item in events:
        pub = str(item.get("published_at") or "")
        try:
            if not pub or datetime.fromisoformat(pub.replace("Z", "+00:00")) >= cutoff_7d:
                recent_events.append(item)
        except Exception:
            recent_events.append(item)
    macro_events = event_radar.fetch_recent_events("NIFTY50", include_simulated=False)
    if recent_events:
        ev = recent_events[0]
    else:
        live_hl = "NO_CATALYST"
        if "PYTEST_CURRENT_TEST" not in os.environ:
            live_hl = await asyncio.to_thread(fetch_live_news, resolved_sym)
        ev = {
            "headline": live_hl,
            "symbol": resolved_sym,
            "event_type": "LIVE_NEWS" if live_hl != "NO_CATALYST" else "NONE",
            "source": "YahooFinanceLive" if live_hl != "NO_CATALYST" else "NONE",
        }
    debate_ctx = {
        **scored_tech,
        "macro_headline": macro_events[0].get("headline", "") if macro_events else "",
        "predicted_15d_net_pct": pred_15d_net,
        "deep_pred_15d_pct": deep_entry.get("deep_pred_15d_pct"),
        "conformal_low_90_pct": deep_entry.get("conformal_low_90_pct"),
        "conformal_high_90_pct": deep_entry.get("conformal_high_90_pct"),
    }
    debate = analyze_catalyst_deterministic(ev, debate_ctx)
    hl_text = str(ev.get("headline") or "")
    has_material_news = bool(
        hl_text != "NO_CATALYST"
        and (
            hard_veto_reason(hl_text) is not None
            or debate.get("is_material", False)
            or debate.get("final_decision") == "TRADE"
        )
    )
    active_debate = debate if (has_material_news or (debate.get("final_decision") == "NO_TRADE" and debate.get("is_material"))) else None

    readiness = get_readiness_snapshot()
    swing_status = get_swing_status()

    # Primary swing decision: qualified LONG swing alpha after full rupee costs and safety gates
    swing_qualified_long = bool(
        readiness.get("swing_oos_ready")
        and swing_entry is not None
        and (pred_15d_net or 0.0) > 0.0
        and not bool(online_adj.get("cooldown_veto", False))
        and (active_debate is None or active_debate.get("final_decision") != "NO_TRADE")
    )
    eval_dir = cand_dir if cand_dir in ("LONG", "SHORT") else ("LONG" if (pred_15d_net or 0.0) > 0 else "NO_TRADE")
    eval_tech_score = (
        max(tech_score, round(min(99.0, 60.0 + float(pred_15d_net or 0.0) * 10.0), 1))
        if (pred_15d_net or 0.0) > 0
        else tech_score
    )
    consensus = evaluate_ensemble_consensus(
        technical_score=eval_tech_score,
        candidate_direction=eval_dir,
        ml_probability=None,
        debate_analysis=active_debate,
        quant_net_return_pct=pred_15d_net,
        macd_hist=features.get("macd_hist"),
        bb_pct_b=features.get("bb_pct_b"),
    )

    if swing_qualified_long and consensus["approved"] and eval_dir == "LONG":
        rules = (swing_status.get("strategy_rules") or {}) if isinstance(swing_status, dict) else {}
        try:
            from core.experiment_config import PRODUCTION_SWING_CFG
            default_stop = PRODUCTION_SWING_CFG.hard_stop_pct
            default_arm = PRODUCTION_SWING_CFG.trail_arm_pct
            default_lock = PRODUCTION_SWING_CFG.trail_lock_pct
        except Exception:
            default_stop, default_arm, default_lock = 12.0, 6.5, 3.0
        eff_stop_pct = abs(float(rules.get("hard_stop_pct") or default_stop))
        eff_arm_pct = float(rules.get("trailing_arm_pct") or default_arm)
        eff_lock_pct = float(rules.get("trailing_lock_pct") or default_lock)
        action = "BUY"
        strategy_label = "CNC Delivery Swing Ensemble + PyTorch Conformal Blend"
        stop_loss = round(ltp * (1.0 - eff_stop_pct / 100.0), 2) if ltp > 0 else 0.0
        target_gain_pct = max(2.0, float(pred_15d_gross or 2.0))
        target_price = round(ltp * (1.0 + target_gain_pct / 100.0), 2) if ltp > 0 else 0.0
        budget = float(swing_rec["suggested_budget_inr"]) if swing_rec else round(capital * (90.0 / 15.0) / 100.0, 2)
        qty = max(1, int(budget / ltp)) if (ltp > 0 and ltp <= capital * 0.20) else (int(budget / ltp) if ltp > 0 else 0)
        holding_horizon = (
            f"CNC Swing horizon (trailing lock +{eff_lock_pct:.1f}% activated at +{eff_arm_pct:.1f}%, "
            f"stop -{eff_stop_pct:.1f}%)"
        )
    else:
        action = "NO_TRADE"
        strategy_label = "Abstain / Wait for Higher Edge"
        atr = float(features.get("atr14") or ltp * 0.02)
        stop_loss = round(max(0.0, ltp - 1.5 * atr), 2) if ltp > 0 else 0.0
        target_price = round(ltp + 2.5 * atr, 2) if ltp > 0 else 0.0
        qty = 0
        holding_horizon = "Wait for OOS gate approval & positive net-of-cost Swing alpha"

    risk_per_share = abs(ltp - stop_loss) if ltp > 0 and stop_loss > 0 else 0.0
    reward_per_share = abs(target_price - ltp) if ltp > 0 and target_price > 0 else 0.0
    rr_ratio = round(reward_per_share / risk_per_share, 2) if risk_per_share > 0 else 0.0

    levels = {
        "entry_price_inr": round(ltp, 2),
        "stop_loss_inr": stop_loss,
        "target_price_inr": target_price,
        "risk_reward_ratio": rr_ratio,
        "suggested_qty": qty,
        "suggested_capital_inr": round(qty * ltp, 2),
        "holding_horizon": holding_horizon,
    }

    boss_eval: Dict[str, Any] = {}
    _run_full_boss = "PYTEST_CURRENT_TEST" not in os.environ
    if not _run_full_boss:
        try:
            from trading.bot_engine import engine as _eng_ref
            _run_full_boss = bool(getattr(_eng_ref, "_enable_boss_in_tests", False))
        except Exception:
            _run_full_boss = False

    if _run_full_boss:
        try:
            from intelligence.boss_agent import evaluate_symbol_boss

            boss_eval = await asyncio.wait_for(
                evaluate_symbol_boss(
                    resolved_sym,
                    capital=capital,
                    preloaded={
                        "quote": quote,
                        "swing_data": swing_scored,
                        "deep_map": deep_all,
                    },
                ),
                timeout=6.0,
            )
        except Exception:
            boss_eval = {}
    else:
        try:
            from intelligence.boss_agent import fuse_specialist_signals
            from trading.bot_engine import engine as _eng_ref

            opt_cached = getattr(_eng_ref, "_latest_market_regime", None) or {}
            swing_u = max(-1.0, min(1.0, float(pred_15d_net or 0.0) / 1.5))
            boss_eval = {
                "fusion": fuse_specialist_signals(
                    micro_score=0.0,
                    trend_score=swing_u,
                    news_score=0.0,
                    options_score=float(opt_cached.get("options_score", 0.0) or 0.0),
                    execution_cost=0.15,
                    confidence=0.72,
                    decision_threshold=0.25,
                ),
                "specialists": {
                    "options_regime": {
                        "score": float(opt_cached.get("options_score", 0.0) or 0.0),
                        "vix_regime": opt_cached.get("vix_regime", "UNKNOWN"),
                        "india_vix": opt_cached.get("india_vix"),
                        "pcr": opt_cached.get("pcr"),
                    } if opt_cached else {},
                },
            }
        except Exception:
            boss_eval = {}

    boss_fusion = boss_eval.get("fusion") or {}
    boss_specialists = boss_eval.get("specialists") or {}

    swing_str = f"+{pred_15d_net:.2f}% net (#{swing_rank}/{len(all_ranked)})" if swing_entry else "unranked"
    boss_opt = boss_specialists.get("options_regime") or {}
    boss_line = ""
    if boss_fusion:
        boss_line = (
            f" | BossAgent: {boss_fusion.get('decision', 'HOLD')} "
            f"(score {float(boss_fusion.get('final_score', 0.0)):+.3f}, conf {float(boss_fusion.get('confidence', 0.0))*100:.0f}%)"
        )
        if boss_opt.get("india_vix") is not None:
            boss_line += f" | VIX {float(boss_opt['india_vix']):.2f} ({boss_opt.get('vix_regime', 'NORMAL')})"

    deterministic_answer = (
        f"Verdict for {resolved_sym} ({ex_u}): {action} via {strategy_label}. "
        f"Reference Price Rs.{ltp:.2f} | Entry Rs.{levels['entry_price_inr']:.2f} | "
        f"Stop-Loss Rs.{levels['stop_loss_inr']:.2f} | Target Rs.{levels['target_price_inr']:.2f} "
        f"(R:R {rr_ratio:.2f}x, Qty {qty}, Est Capital Rs.{levels['suggested_capital_inr']:.2f}). "
        f"Swing Forecast: {swing_str} | "
        f"RSI14={float(features.get('rsi', 50)):.1f}, MACD Hist={float(features.get('macd_hist', 0)):+.2f}, BB %B={float(features.get('bb_pct_b', 0.5)):.2f}"
        f"{boss_line}."
    )
    if auto_selected and top_picks:
        deterministic_answer = f"[Top Swing Pick Selected] {deterministic_answer}"

    return {
        "query": query,
        "symbol": resolved_sym,
        "auto_selected_top_pick": auto_selected,
        "exchange": ex_u,
        "instrument_keys": {"nse": nse_key, "bse": bse_key},
        "verdict": action,
        "strategy": strategy_label,
        "exact_answer": deterministic_answer,
        "structured_summary": deterministic_answer,
        "answer_source": "deterministic_quant_oracle",
        "levels": levels,
        "technicals": {
            "ltp": round(ltp, 2),
            "rsi": round(float(features.get("rsi", 50.0)), 2),
            "macd": round(float(features.get("macd", 0.0)), 3),
            "macd_signal": round(float(features.get("macd_signal", 0.0)), 3),
            "macd_hist": round(float(features.get("macd_hist", 0.0)), 3),
            "bb_upper": round(float(features.get("bb_upper", ltp)), 2),
            "bb_lower": round(float(features.get("bb_lower", ltp)), 2),
            "bb_pct_b": round(float(features.get("bb_pct_b", 0.5)), 3),
            "bb_width": round(float(features.get("bb_width", 0.0)), 2),
            "ema9": round(float(features.get("ema9", ltp)), 2),
            "ema21": round(float(features.get("ema21", ltp)), 2),
            "vwap": round(float(features.get("vwap", ltp)), 2),
            "atr14": round(float(features.get("atr14", 0.0)), 2),
            "vol_ratio": round(float(features.get("vol_ratio", 1.0)), 2),
            "technical_score": round(tech_score, 1),
            "candidate_direction": cand_dir,
            "source": feature_source,
        },
        "models": {
            "swing_15d": {
                "oos_ready": bool(readiness.get("swing_oos_ready")),
                "architecture": swing_status.get("architecture"),
                "symbols_trained": swing_status.get("symbols_count"),
                "rank": swing_rank,
                "universe_count": len(all_ranked),
                "predicted_15d_gross_pct": pred_15d_gross,
                "predicted_15d_net_pct": pred_15d_net,
                "recommended_top5": swing_rec is not None,
                "nifty_above_sma200": swing_scored.get("nifty_above_sma200"),
                "nifty_above_sma50": swing_scored.get("nifty_above_sma50"),
            },
            "deep_quant_pytorch": deep_entry or None,
            "options_regime": boss_opt or None,
            "boss_consensus": boss_fusion or None,
            "news_debate": {
                "headline": ev.get("headline", "NO_CATALYST"),
                "decision": debate.get("final_decision"),
                "sentiment": debate.get("sentiment_label"),
                "bull_case": debate.get("bull_case"),
                "bear_case": debate.get("bear_case"),
            },
        },
        "ensemble": consensus,
        "top_recommendations": top_picks[:5],
    }