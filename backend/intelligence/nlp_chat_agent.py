"""Multi-Turn Financial NLP Agent with Tool-Calling Orchestration, PyTorch Conformal Uncertainty & Counterfactuals."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List

from intelligence.ai_debate import AIDebateEngine, NEGATIVE_CATALYST_TERMS, POSITIVE_CATALYST_TERMS

_LEXICON_POS = (
    *(t[0] for t in POSITIVE_CATALYST_TERMS),
    "surges", "rallies", "breaks out", "outperforms", "strong demand",
    "expansion", "approval", "profit rises", "upbeat", "bullish",
)
_LEXICON_NEG = (
    *(t[0] for t in NEGATIVE_CATALYST_TERMS),
    "slumps", "falls", "drops", "weakness", "probe", "notice",
    "investigation", "penalty", "loss widens", "bearish", "warning",
)

_CHAT_SESSIONS: Dict[str, Dict[str, Any]] = {}
_MAX_SESSIONS = 64
_MAX_HISTORY_TURNS = 12


def score_financial_text_nlp(headline: str) -> Dict[str, Any]:
    """Deterministic domain financial NLP sentiment & catalyst taxonomy scorer."""
    text = str(headline or "").strip()
    low = text.lower()
    if not text or text == "NO_CATALYST":
        return {"polarity": 0.0, "sentiment": "NEUTRAL", "category": "NONE", "hard_veto": False}

    hard_reason = AIDebateEngine._hard_veto_reason(text)
    pos_hits = sum(1 for term in _LEXICON_POS if term in low)
    neg_hits = sum(1 for term in _LEXICON_NEG if term in low)
    raw = (pos_hits - 1.3 * neg_hits) / max(1.0, pos_hits + neg_hits + 0.5)
    polarity = max(-1.0, min(1.0, round(raw, 3)))
    if hard_reason:
        polarity = min(polarity, -0.85)
    sentiment = "BULLISH" if polarity >= 0.15 else ("BEARISH" if polarity <= -0.15 else "NEUTRAL")

    if any(k in low for k in ("sebi", "rbi", "usfda", "penalty", "ban", "notice", "regulatory")):
        category = "REGULATORY"
    elif any(k in low for k in ("q1", "q2", "q3", "q4", "profit", "revenue", "ebitda", "guidance", "estimates")):
        category = "EARNINGS"
    elif any(k in low for k in ("order win", "deal", "partnership", "expansion", "contract")):
        category = "DEAL_WIN"
    elif any(k in low for k in ("promoter", "cfo", "auditor", "pledge", "block deal", "fraud")):
        category = "GOVERNANCE"
    else:
        category = "MARKET_NEWS"

    return {
        "polarity": polarity,
        "sentiment": sentiment,
        "category": category,
        "hard_veto": hard_reason is not None,
        "hard_veto_reason": hard_reason,
    }


def extract_all_symbols(query: str) -> List[str]:
    """Extract multiple NSE equity symbols cleanly using aliases + word-boundary matching."""
    from intelligence.rss_ingester import AMBIGUOUS_TICKERS, COMPANY_ALIASES
    from services.providers.upstox_market_data import INSTRUMENT_KEYS

    q_text = str(query or "")
    q_low = q_text.lower()
    found: list[tuple[int, str]] = []

    def _norm(sym: str) -> str:
        return "ETERNAL" if sym == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS else sym

    # 1. Company aliases first
    for sym, aliases in COMPANY_ALIASES.items():
        for alias in sorted(aliases, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(alias)}\b", q_low)
            if m:
                found.append((m.start(), _norm(sym)))
                break

    # 2. Direct ticker symbols
    for sym in INSTRUMENT_KEYS:
        tok = sym.lower()
        if sym in AMBIGUOUS_TICKERS and len(tok) < 3:
            m = re.search(rf"\b{re.escape(sym)}\b", q_text)
        else:
            m = re.search(rf"\b{re.escape(tok)}\b", q_low)
        if m:
            found.append((m.start(), _norm(sym)))

    found.sort(key=lambda item: item[0])
    ordered: list[str] = []
    for _, sym in found:
        if sym not in ordered:
            ordered.append(sym)
    return ordered


def parse_financial_nlp(
    query: str,
    *,
    session_ctx: Dict[str, Any] | None = None,
    explicit_symbol: str | None = None,
    explicit_exchange: str | None = None,
) -> Dict[str, Any]:
    """Run Financial NLP intent classification, entity extraction, horizon & capital parsing."""
    from services.providers.upstox_market_data import INSTRUMENT_KEYS

    q_text = str(query or "").strip()
    q_low = q_text.lower()

    symbols = extract_all_symbols(q_text)
    if explicit_symbol and explicit_symbol.strip():
        es = explicit_symbol.strip().upper()
        if es == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS:
            es = "ETERNAL"
        if es in INSTRUMENT_KEYS and es not in symbols:
            symbols.insert(0, es)

    used_context_memory = False
    if not symbols and session_ctx:
        pronoun_follow_up = bool(
            re.search(r"\b(it|its|this|that|same|stock|stop loss|sl|target|why|entry|qty|conformal|range)\b", q_low)
        )
        # Do not attach previous symbol when asking broad portfolio/top-pick/readiness queries
        broad_query = bool(re.search(r"\b(portfolio|holdings|positions|best stocks|top picks|top 5|all stocks|market|readiness|intraday status)\b", q_low))
        if pronoun_follow_up and not broad_query and session_ctx.get("last_symbols"):
            symbols = list(session_ctx["last_symbols"])
            used_context_memory = True

    exchange = (explicit_exchange or ("BSE" if re.search(r"\bbse\b", q_low) else (session_ctx.get("last_exchange") if used_context_memory and session_ctx else "NSE")) or "NSE").upper()

    horizon = "15d_swing"
    if re.search(r"\b(intraday|30m|today|scalp|day trade)\b", q_low):
        horizon = "intraday"
    elif re.search(r"\b(next day|tomorrow|next session)\b", q_low):
        horizon = "next_session"

    # Extract rupee capital ("50k", "2.5 lakh", "₹1,00,000", "25000")
    capital = float((session_ctx or {}).get("last_capital") or 50_000.0)
    cap_match = re.search(r"(?:rs\.?|inr|₹|\bwith\b|\bcapital\b|\binvest\b)?\s*([\d,]+(?:\.\d+)?)\s*(k|thousand|lakh|lakhs|lac|lacs)?\b", q_low)
    if cap_match and cap_match.group(1):
        try:
            raw_num = float(cap_match.group(1).replace(",", ""))
            unit = (cap_match.group(2) or "").lower()
            if unit in ("k", "thousand"):
                raw_num *= 1_000.0
            elif unit in ("lakh", "lakhs", "lac", "lacs"):
                raw_num *= 100_000.0
            if 1_000.0 <= raw_num <= 100_000_000.0 and (
                unit in ("k", "thousand", "lakh", "lakhs", "lac", "lacs")
                or raw_num >= 1000.0 and any(w in q_low for w in ("capital", "invest", "rs", "inr", "₹", "rupees", "budget", "with"))
            ):
                capital = round(raw_num, 2)
        except ValueError:
            pass

    intents: list[str] = []
    if len(symbols) >= 2 or re.search(r"\b(compare|vs|versus|better|between)\b", q_low):
        intents.append("COMPARE_STOCKS")
    if re.search(r"\b(conformal|interval|uncertainty|range|pytorch|neural|deep|quantile|patchnet|worst case)\b", q_low):
        intents.append("CONFORMAL_UNCERTAINTY")
    if re.search(r"\b(why|no_trade|no trade|blocked|flip|what needs|counterfactual|standby)\b", q_low):
        intents.append("COUNTERFACTUAL")
    if re.search(r"\b(portfolio|holdings|positions|pnl|profit factor|sharpe|expectancy|drawdown|performance|win rate|cash|equity)\b", q_low):
        intents.append("PORTFOLIO_AUDIT")
    if re.search(r"\b(news|headline|catalyst|sentiment|event|rbi|sebi|nlp)\b", q_low):
        intents.append("NEWS_SENTIMENT")
    if re.search(r"\b(best|top|pick|picks|rank|screener|recommend|opportunities|leaders)\b", q_low):
        intents.append("TOP_PICKS")
    if re.search(r"\b(ready|readiness|gate|gates|oos|status|accuracy|model)\b", q_low):
        intents.append("READINESS_AUDIT")
    if symbols or re.search(r"\b(buy|sell|target|stop|sl|entry|qty|quantity|hold|swing|trade|analyze|price)\b", q_low):
        if "TRADE_DECISION" not in intents:
            intents.append("TRADE_DECISION")
    if not intents:
        intents = ["TOP_PICKS", "READINESS_AUDIT"]

    return {
        "query": q_text,
        "symbols": symbols,
        "used_context_memory": used_context_memory,
        "exchange": exchange,
        "horizon": horizon,
        "capital": capital,
        "intents": intents,
    }


def _compute_counterfactual(oracle: Dict[str, Any], deep_info: Dict[str, Any] | None) -> Dict[str, Any]:
    """Compute exact blockers and what numerical change flips NO_TRADE -> BUY."""
    verdict = str(oracle.get("verdict", "NO_TRADE"))
    reasons: list[str] = []
    flip_conditions: list[str] = []

    sw = oracle.get("models", {}).get("swing_15d", {})
    ml = oracle.get("models", {}).get("intraday_ml", {})
    news = oracle.get("models", {}).get("news_debate", {})
    ens = oracle.get("ensemble", {})

    net_15d = sw.get("predicted_15d_net_pct")
    if net_15d is not None and float(net_15d) <= 0.0:
        need = round(0.01 - float(net_15d), 2)
        reasons.append(f"15d net forecast is {net_15d:+.2f}% (needs > 0.00% after 0.32% CNC cost)")
        flip_conditions.append(f"15d Swing alpha improves by at least +{need:.2f}%")

    if str(news.get("decision", "")).upper() == "NO_TRADE" and ens.get("pillar_votes", {}).get("news") == "VETO":
        reasons.append(f"News Intelligence vetoed: {news.get('bear_case') or news.get('headline')}")
        flip_conditions.append("Adverse news catalyst clears or material positive filing offsets risk")

    raw_prob = ml.get("raw_probability")
    ml_th = float(ml.get("approval_threshold") or 0.66)
    if raw_prob is not None and float(raw_prob) < ml_th:
        gap = round((ml_th - float(raw_prob)) * 100.0, 1)
        reasons.append(f"Intraday 6-model ML prob {float(raw_prob)*100:.1f}% is below {ml_th*100:.0f}% threshold")
        flip_conditions.append(f"Intraday ML conviction rises +{gap:.1f}pp (plus OOS 95% CI > 0 gate)")

    if deep_info and deep_info.get("uncertainty_abstain"):
        reasons.append(f"PyTorch Conformal 90% interval width {deep_info['conformal_width_90_pct']}% exceeds risk band")
        flip_conditions.append("Conformal uncertainty width tightens below 22.0%")

    if verdict == "BUY":
        reasons = ["All required 4-pillar ensemble and OOS Swing gates currently pass."]
        flip_conditions = [f"Setup breaks to NO_TRADE if stop-loss Rs.{oracle.get('levels', {}).get('stop_loss_inr')} hits or adverse catalyst breaks"]

    return {
        "symbol": oracle.get("symbol"),
        "current_verdict": verdict,
        "blockers": reasons or ["Insufficient multi-pillar quorum evidence."],
        "flip_conditions": flip_conditions or ["Wait for positive Swing rank or confirmed intraday ML breakout."],
    }


def _compose_deterministic_chat_reply(
    parsed: Dict[str, Any],
    tools_run: List[str],
    results: Dict[str, Any],
) -> str:
    lines: list[str] = []
    if "comparison_table" in results and len(results["comparison_table"]) >= 2:
        lines.append("**Multi-Stock Quant & PyTorch Deep Neural Comparison:**")
        for row in results["comparison_table"]:
            conf_str = (
                f"[{row['conformal_low_90_pct']:+.1f}%, {row['conformal_high_90_pct']:+.1f}%]"
                if row.get("conformal_low_90_pct") is not None
                else "N/A"
            )
            sw_str = f"{row['swing_15d_net_pct']:+.2f}%" if row.get("swing_15d_net_pct") is not None else "N/A"
            ml_str = f"{row['ml_prob_pct']:.1f}%" if row.get("ml_prob_pct") is not None else "N/A"
            lines.append(
                f"- **{row['symbol']}** (`{row['verdict']}` | LTP ₹{row['ltp']}): 15d Ridge+GPU={sw_str} (Rank #{row.get('swing_rank') or '--'}), "
                f"PyTorch Deep={row.get('deep_pred_15d_pct')}% Conformal90={conf_str}, ML={ml_str}, SL ₹{row['stop_loss']}, Target ₹{row['target']}"
            )

    if "primary_oracle" in results:
        o = results["primary_oracle"]
        lv = o["levels"]
        dq = results.get("primary_deep_quant") or {}
        if "comparison_table" not in results:
            lines.append(
                f"**{o['symbol']} ({o['exchange']}) — Verdict: `{o['verdict']}`** via *{o['strategy']}*\n"
                f"- **Levels (Capital ₹{parsed['capital']:,.0f}):** Entry **₹{lv['entry_price_inr']}** | Stop-Loss **₹{lv['stop_loss_inr']}** | "
                f"Target **₹{lv['target_price_inr']}** (R:R {lv['risk_reward_ratio']}x, Qty **{lv['suggested_qty']}**, Est Capital ₹{lv['suggested_capital_inr']})"
            )
        if dq:
            lines.append(
                f"- **PyTorch TemporalAlphaPatchNet:** Median 15d forecast `{dq['deep_pred_15d_pct']:+.2f}%` | "
                f"**90% Conformal Band:** `[{dq['conformal_low_90_pct']:+.2f}%, {dq['conformal_high_90_pct']:+.2f}%]` "
                f"(width {dq['conformal_width_90_pct']}%, abstain={dq['uncertainty_abstain']})"
            )

    if "counterfactual" in results:
        cf = results["counterfactual"]
        lines.append(f"- **Counterfactual ({cf['current_verdict']}):** {'; '.join(cf['blockers'])} | **Next trigger:** {'; '.join(cf['flip_conditions'])}")

    if "portfolio" in results:
        p = results["portfolio"]
        pm = p["performance_metrics"]
        lines.append(
            f"**Portfolio & Closed-Loop Performance:** Equity **₹{p['equity']:,.2f}** (Cash ₹{p['cash']:,.2f}, Open Positions: {p['open_positions_count']}) | "
            f"Trades={pm['total_trades']}, PF={pm['profit_factor']}, Expectancy=₹{pm['expectancy_inr']}, Sharpe={pm['sharpe_ratio']}, "
            f"MaxDD={pm['max_drawdown_pct']}%, Adaptive Size={pm['adaptive_size_multiplier']}x"
        )

    if "news_nlp" in results:
        items = results["news_nlp"]
        if items:
            lines.append("**Financial NLP News Scan:**")
            for item in items[:3]:
                lines.append(
                    f"- [{item['symbol']} | {item['nlp']['sentiment']} ({item['nlp']['polarity']:+.2f}) · {item['nlp']['category']}] {item['headline']}"
                )
        else:
            lines.append("- **Financial NLP News Scan:** No recent company catalysts in Event Radar.")

    if "readiness" in results:
        rd = results["readiness"]
        dq_st = results.get("deep_quant_status") or {}
        lines.append(
            f"**System OOS Readiness:** Swing 15d=`{rd.get('swing_oos_ready')}` (recommended `{rd.get('recommended_strategy')}`), "
            f"Intraday 30m=`{rd.get('intraday_oos_ready')}` (blocking: {', '.join(rd.get('blocking_reasons', []))}). "
            f"PyTorch DeepQuant status=`{dq_st.get('state')}`."
        )

    if "top_picks" in results and not results.get("comparison_table"):
        picks = results["top_picks"][:3]
        if picks:
            lines.append("**Top 15-Day Swing Leaders:** " + ", ".join(f"#{r['rank']} {r['symbol']} (+{r['predicted_15d_net_pct']}% @ ₹{r['last_close']})" for r in picks))

    return "\n".join(lines) if lines else "No matching market insight available."


def _optional_gemini_chat_synthesis(
    query: str,
    history: List[Dict[str, Any]],
    tool_payload: Dict[str, Any],
) -> str | None:
    from intelligence.ai_debate import ai_debate_engine

    gemini_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_AI_API_KEY", "").strip()
    )
    if not gemini_key or time.monotonic() < getattr(ai_debate_engine, "_gemini_cooldown_until", 0.0):
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    recent_hist = [{"role": h["role"], "text": h["text"][:220]} for h in history[-4:]]
    prompt = (
        "You are an institutional NSE/BSE Quantitative Trading AI Assistant backed by PyTorch TemporalAlphaPatchNet, "
        "Conformal Prediction Uncertainty Intervals, 6-Model ML Tribunal, and Event Radar NLP.\n"
        "RULES: Use ONLY exact numbers in verified_tools_output below. Never fabricate prices or override NO_TRADE/safety gates. "
        "Be clear, concise, and actionable (<=140 words).\n"
        f"Recent conversation: {json.dumps(recent_hist)}\n"
        f"Current user query: {query}\n"
        f"verified_tools_output: {json.dumps(tool_payload)}"
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 360},
    }).encode("utf-8")
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
    try:
        req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            text = str(parsed["candidates"][0]["content"]["parts"][0]["text"]).strip()
            return text or None
    except Exception:
        return None


class TradingChatAgent:
    """Multi-turn Agentic Financial NLP Chat orchestrating PyTorch, ML, Quant, Portfolio & Risk tools."""

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        return list(_CHAT_SESSIONS.get(session_id, {}).get("history", []))

    async def chat(
        self,
        message: str,
        *,
        session_id: str = "default",
        symbol: str | None = None,
        exchange: str | None = None,
    ) -> Dict[str, Any]:
        from core.config import get_settings
        from intelligence.decision_engine import answer_stock_question
        from intelligence.deep_quant_net import get_deep_quant_status, predict_deep_swing_for_universe
        from intelligence.event_radar import event_radar
        from intelligence.readiness import get_readiness_snapshot
        from intelligence.swing_alpha import score_latest_swing_universe
        from trading.bot_engine import engine as trading_engine

        sess = _CHAT_SESSIONS.get(session_id)
        if sess is None:
            if len(_CHAT_SESSIONS) >= _MAX_SESSIONS:
                oldest = next(iter(_CHAT_SESSIONS))
                _CHAT_SESSIONS.pop(oldest, None)
            sess = {"history": [], "last_symbols": [], "last_exchange": "NSE", "last_capital": 50_000.0}
            _CHAT_SESSIONS[session_id] = sess

        default_cap = round(float(get_settings().paper_trading_initial_capital), 2)
        if not sess.get("last_capital"):
            sess["last_capital"] = default_cap

        parsed = parse_financial_nlp(
            message,
            session_ctx=sess,
            explicit_symbol=symbol,
            explicit_exchange=exchange,
        )
        intents = parsed["intents"]
        symbols = parsed["symbols"]
        capital = parsed["capital"]
        ex_u = parsed["exchange"]

        tools_run: list[str] = []
        results: dict[str, Any] = {}
        cards: dict[str, Any] = {}

        # Load PyTorch deep conformal predictions cleanly in thread if needed
        deep_map: dict[str, dict[str, Any]] = {}
        if any(i in intents for i in ("TRADE_DECISION", "COMPARE_STOCKS", "CONFORMAL_UNCERTAINTY", "TOP_PICKS", "COUNTERFACTUAL")):
            tools_run.append("pytorch_temporal_conformal_net")
            deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
            results["deep_quant_status"] = get_deep_quant_status()

        if "COMPARE_STOCKS" in intents:
            target_syms = symbols[:4]
            if len(target_syms) < 2:
                sw = await asyncio.to_thread(score_latest_swing_universe, capital=capital)
                for r in sw.get("all_ranked", []):
                    s = str(r["symbol"]).upper()
                    if s not in target_syms:
                        target_syms.append(s)
                    if len(target_syms) >= 3:
                        break
            tools_run.append("multi_stock_quant_comparator")
            oracles = await asyncio.gather(*(
                answer_stock_question(f"Analyze {s}", symbol=s, exchange=ex_u, capital=capital, use_llm=False)
                for s in target_syms
            ))
            comp_rows = []
            for o in oracles:
                s = o["symbol"]
                dq = deep_map.get(s, {})
                sw = o["models"]["swing_15d"]
                ml = o["models"]["intraday_ml"]
                comp_rows.append({
                    "symbol": s,
                    "verdict": o["verdict"],
                    "ltp": o["levels"]["entry_price_inr"],
                    "stop_loss": o["levels"]["stop_loss_inr"],
                    "target": o["levels"]["target_price_inr"],
                    "swing_rank": sw.get("rank"),
                    "swing_15d_net_pct": sw.get("predicted_15d_net_pct"),
                    "deep_pred_15d_pct": dq.get("deep_pred_15d_pct"),
                    "conformal_low_90_pct": dq.get("conformal_low_90_pct"),
                    "conformal_high_90_pct": dq.get("conformal_high_90_pct"),
                    "conformal_width_90_pct": dq.get("conformal_width_90_pct"),
                    "ml_prob_pct": round(float(ml["raw_probability"]) * 100.0, 1) if ml.get("raw_probability") is not None else None,
                    "rsi": o["technicals"]["rsi"],
                })
            results["comparison_table"] = comp_rows
            cards["comparison_table"] = comp_rows
            if oracles:
                results["primary_oracle"] = oracles[0]
                results["primary_deep_quant"] = deep_map.get(oracles[0]["symbol"])

        elif any(i in intents for i in ("TRADE_DECISION", "CONFORMAL_UNCERTAINTY", "COUNTERFACTUAL", "TOP_PICKS")):
            primary_sym = symbols[0] if symbols else None
            tools_run.append("unified_quant_oracle")
            oracle = await answer_stock_question(message, symbol=primary_sym, exchange=ex_u, capital=capital, use_llm=False)
            results["primary_oracle"] = oracle
            dq = deep_map.get(oracle["symbol"])
            if dq:
                results["primary_deep_quant"] = dq
                cards["deep_quant_conformal"] = dq
            cards["trade_plan"] = {
                "symbol": oracle["symbol"],
                "exchange": oracle["exchange"],
                "verdict": oracle["verdict"],
                "strategy": oracle["strategy"],
                "levels": oracle["levels"],
                "ensemble": oracle["ensemble"],
                "swing_15d": oracle["models"]["swing_15d"],
                "intraday_ml": oracle["models"]["intraday_ml"],
            }
            if oracle.get("top_recommendations"):
                results["top_picks"] = oracle["top_recommendations"]
                cards["top_picks"] = oracle["top_recommendations"]
            if "COUNTERFACTUAL" in intents or oracle["verdict"] != "BUY":
                tools_run.append("counterfactual_explainer")
                cf = _compute_counterfactual(oracle, dq)
                results["counterfactual"] = cf
                cards["counterfactual"] = cf

        if "PORTFOLIO_AUDIT" in intents:
            tools_run.append("portfolio_and_learning_audit")
            pm = trading_engine.get_performance_metrics()
            eq = capital
            cash = capital
            open_cnt = 0
            try:
                broker = trading_engine.broker
                if broker is not None:
                    acct = await broker.get_account()
                    pos = await broker.get_positions()
                    eq = float(acct.get("total_equity", capital))
                    cash = float(acct.get("cash", capital))
                    open_cnt = len(pos)
            except Exception:
                pass
            port_snap = {
                "equity": round(eq, 2),
                "cash": round(cash, 2),
                "open_positions_count": open_cnt,
                "performance_metrics": pm,
            }
            results["portfolio"] = port_snap
            cards["portfolio"] = port_snap

        if "NEWS_SENTIMENT" in intents:
            tools_run.append("financial_lexicon_nlp_scanner")
            scan_syms = symbols or ([results["primary_oracle"]["symbol"]] if "primary_oracle" in results else ["NIFTY50", "RELIANCE", "TCS"])
            news_rows = []
            for s in scan_syms[:3]:
                for ev in event_radar.fetch_recent_events(s, include_simulated=False)[:2]:
                    hl = str(ev.get("headline") or "")
                    news_rows.append({
                        "symbol": s,
                        "headline": hl,
                        "source": ev.get("source"),
                        "published_at": ev.get("published_at"),
                        "nlp": score_financial_text_nlp(hl),
                    })
            results["news_nlp"] = news_rows
            cards["news_nlp"] = news_rows

        if "READINESS_AUDIT" in intents:
            tools_run.append("oos_readiness_gates")
            rd = get_readiness_snapshot()
            dq_st = results.get("deep_quant_status") or get_deep_quant_status()
            results["readiness"] = rd
            results["deep_quant_status"] = dq_st
            cards["readiness"] = {
                "swing_oos_ready": rd.get("swing_oos_ready"),
                "intraday_oos_ready": rd.get("intraday_oos_ready"),
                "recommended_strategy": rd.get("recommended_strategy"),
                "blocking_reasons": rd.get("blocking_reasons", []),
                "deep_quant_state": dq_st.get("state"),
            }

        det_reply = _compose_deterministic_chat_reply(parsed, tools_run, results)
        # Keep Gemini payload concise
        compact_for_llm = {
            "parsed": parsed,
            "tools_run": tools_run,
            "cards": cards,
            "deterministic_summary": det_reply,
        }
        llm_reply = await asyncio.to_thread(_optional_gemini_chat_synthesis, message, sess["history"], compact_for_llm)
        reply = llm_reply or det_reply

        # Update session memory
        resolved_syms = (
            [r["symbol"] for r in results["comparison_table"]]
            if "comparison_table" in results
            else ([results["primary_oracle"]["symbol"]] if "primary_oracle" in results else symbols)
        )
        if resolved_syms:
            sess["last_symbols"] = resolved_syms
        sess["last_exchange"] = ex_u
        sess["last_capital"] = capital
        now_iso = datetime.now(timezone.utc).isoformat()
        sess["history"].append({"role": "user", "text": message, "timestamp": now_iso, "symbols": resolved_syms, "intents": intents})
        sess["history"].append({"role": "assistant", "text": reply, "timestamp": now_iso, "tools_run": tools_run, "cards": cards})
        sess["history"] = sess["history"][-_MAX_HISTORY_TURNS * 2 :]

        return {
            "session_id": session_id,
            "timestamp": now_iso,
            "nlp": parsed,
            "tools_run": tools_run,
            "reply": reply,
            "structured_reply": det_reply,
            "answer_source": "gemini_agentic_grounded" if llm_reply else "deterministic_nlp_agent",
            "cards": cards,
            "history_length": len(sess["history"]),
        }


trading_chat_agent = TradingChatAgent()
