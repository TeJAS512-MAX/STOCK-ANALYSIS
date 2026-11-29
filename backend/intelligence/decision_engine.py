"""Shared 4-pillar ensemble AI decision pipeline for live signals, swings, and backtests."""
from __future__ import annotations

from typing import Any, Dict

from intelligence import opportunity_ranker
from intelligence.ai_debate import ai_debate_engine
from intelligence.ml_filter import ml_filter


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

    probability = float(ml_filter.predict(scored))
    result["ml_probability"] = probability
    threshold = float(getattr(ml_filter, "approval_threshold", 0.6))
    if probability < threshold:
        result["reason"] = f"ML probability below {threshold:.2f}."
        return result

    if not include_debate:
        consensus = evaluate_ensemble_consensus(
            technical_score=float(scored.get("opportunity_score", 0.0)),
            candidate_direction=scored.get("candidate_direction", "NO_TRADE"),
            ml_probability=probability,
            ml_threshold=threshold,
            macd_hist=features.get("macd_hist"),
            bb_pct_b=features.get("bb_pct_b"),
        )
        result["ensemble"] = consensus
        result["decision"] = "TRADE" if consensus["approved"] else "NO_TRADE"
        result["reason"] = (
            "Passed technical and ML filters."
            if consensus["approved"]
            else "; ".join(consensus["reasons"]) or "Ensemble quorum not met."
        )
        return result

    analysis = ai_debate_engine.analyze_event(
        {"headline": "NO_CATALYST", "symbol": scored.get("symbol")},
        scored,
        ml_probability=probability,
    )
    consensus = evaluate_ensemble_consensus(
        technical_score=float(scored.get("opportunity_score", 0.0)),
        candidate_direction=scored.get("candidate_direction", "NO_TRADE"),
        ml_probability=probability,
        ml_threshold=threshold,
        debate_analysis=analysis,
        macd_hist=features.get("macd_hist"),
        bb_pct_b=features.get("bb_pct_b"),
    )
    result["analysis"] = analysis
    result["ensemble"] = consensus
    result["decision"] = analysis.get("final_decision", "NO_TRADE") if consensus["approved"] else "NO_TRADE"
    result["reason"] = analysis.get("bear_case", "AI arbiter rejected the setup.")
    return result