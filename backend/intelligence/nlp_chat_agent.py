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
    return ai_debate_engine.generate_text(prompt, temperature=0.15, max_output_tokens=360)


_AGENT_TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "get_live_nse_quote",
        "description": "Fetch live real-time Upstox NSE market quote (LTP, open, high, low, volume, circuit limits) for an NSE stock symbol.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "symbol": {"type": "STRING", "description": "NSE equity ticker, e.g. RELIANCE, TCS, INFY, COFORGE, TECHM"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "analyze_nse_stock_setup",
        "description": "Run full 4-pillar ensemble analysis (15d Swing CNC + Intraday 6-model ML Tribunal + Exit Engine + Catalyst Risk) returning exact verdict, entry, stop-loss, target, qty, and counterfactual blockers.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "symbol": {"type": "STRING", "description": "NSE equity ticker, e.g. RELIANCE, COFORGE"},
                "exchange": {"type": "STRING", "description": "NSE or BSE (default NSE)"},
                "capital": {"type": "NUMBER", "description": "Portfolio capital in INR (default 50000)"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_pytorch_conformal_prediction",
        "description": "Run PyTorch TemporalAlphaPatchNet neural network and 90% distribution-free Conformal Uncertainty Intervals for a symbol or top ranked universe.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "symbol": {"type": "STRING", "description": "Optional NSE ticker; omit to inspect top universe signals and model calibration status"},
            },
        },
    },
    {
        "name": "get_top_swing_opportunities",
        "description": "Run the 8/8 OOS-validated 15-day CNC delivery Swing Ensemble ranker across all NIFTY-50 stocks for top ranked BUY picks and market regime.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "capital": {"type": "NUMBER", "description": "Capital in INR for share quantity sizing"},
                "limit": {"type": "INTEGER", "description": "Number of top ranked stocks to return (1-10)"},
            },
        },
    },
    {
        "name": "compare_nse_stocks",
        "description": "Compare 2 to 4 NSE equities side-by-side across 15d Swing CNC forecast, PyTorch Conformal 90% intervals, ML probability, LTP, SL, and Target.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "symbols": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "List of 2 to 4 NSE ticker symbols to compare",
                },
                "capital": {"type": "NUMBER", "description": "Capital in INR"},
            },
            "required": ["symbols"],
        },
    },
    {
        "name": "fetch_live_news_and_sentiment",
        "description": "Fetch live Yahoo Finance headlines and EventRadar catalysts for an NSE stock (or NIFTY50 macro) and score sentiment, category, and hard risk vetoes.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "symbol": {"type": "STRING", "description": "NSE ticker or NIFTY50"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_portfolio_and_performance",
        "description": "Inspect live PaperBroker equity, available cash, open positions, profit factor, Sharpe ratio, expectancy, and drawdown metrics.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "get_system_readiness_and_oos_gates",
        "description": "Inspect live bot readiness, token health, recommended strategy, OOS validation gates, blocking reasons, and PyTorch DeepQuant status.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "train_models_with_live_upstox_data",
        "description": (
            "Refresh split-adjusted live Upstox daily candles (automatically repairing corporate split seams), "
            "retrain the 15-day CNC Swing Ensemble and PyTorch TemporalAlphaPatchNet + Split Conformal calibration, "
            "clear caches, re-evaluate OOS gates, and return out-of-sample + blind-holdout profit metrics."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "days_back": {"type": "INTEGER", "description": "Recent Upstox calendar days to merge into cache (default 45)."},
                "full_refresh": {"type": "BOOLEAN", "description": "If true, re-fetch full 3650d split-adjusted history for all symbols."},
                "include_swing": {"type": "BOOLEAN", "description": "Retrain 15-day CNC Swing ensemble (default true)."},
                "include_pytorch": {"type": "BOOLEAN", "description": "Retrain PyTorch TemporalAlphaPatchNet + Conformal (default true)."},
                "epochs": {"type": "INTEGER", "description": "Training epochs for PyTorch TemporalAlphaPatchNet (default 12)."},
            },
        },
    },
    {
        "name": "execute_live_paper_trading_cycle",
        "description": (
            "Mark open PaperBroker positions to live Upstox LTPs, execute one autonomous AI trading cycle "
            "(swing_cnc/hybrid/intraday), and report real PaperBroker equity, realized/unrealized PnL, and distance to profit target."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "auto_strategy": {
                    "type": "STRING",
                    "description": "Strategy mode: 'swing_cnc' (default), 'hybrid', or 'intraday'.",
                },
                "target_profit_inr": {
                    "type": "NUMBER",
                    "description": "User profit goal in INR to measure honestly against live PaperBroker PnL (default 1000.0).",
                },
            },
        },
    },
]


class TradingChatAgent:
    """Multi-turn Agentic Financial NLP Chat orchestrating ReAct LLM tool-calling + PyTorch/ML/Risk tools."""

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
        from intelligence.ai_debate import ai_debate_engine
        from intelligence.decision_engine import answer_stock_question
        from intelligence.deep_quant_net import get_deep_quant_status, predict_deep_swing_for_universe
        from intelligence.event_radar import event_radar
        from intelligence.readiness import get_readiness_snapshot
        from intelligence.swing_alpha import score_latest_swing_universe
        from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quote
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
        observed_symbols: list[str] = list(symbols)

        def _norm_sym(raw_sym: str) -> str:
            s = str(raw_sym or "").strip().upper()
            return "ETERNAL" if s == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS else s

        async def _execute_agent_tool(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            if tool_name == "get_live_nse_quote":
                sym_u = _norm_sym(args.get("symbol") or (symbols[0] if symbols else "NIFTY50"))
                if "live_quote_feed" not in tools_run:
                    tools_run.append("live_quote_feed")
                if sym_u not in observed_symbols and sym_u in INSTRUMENT_KEYS:
                    observed_symbols.append(sym_u)
                try:
                    return await get_live_quote(sym_u)
                except Exception as exc:
                    return {"symbol": sym_u, "error": str(exc)}

            if tool_name == "analyze_nse_stock_setup":
                sym_u = _norm_sym(args.get("symbol") or (symbols[0] if symbols else "")) or None
                ex_arg = str(args.get("exchange") or ex_u).upper()
                cap_arg = float(args.get("capital") or capital)
                if "unified_quant_oracle" not in tools_run:
                    tools_run.append("unified_quant_oracle")
                if "pytorch_temporal_conformal_net" not in tools_run:
                    tools_run.append("pytorch_temporal_conformal_net")
                oracle = await answer_stock_question(message, symbol=sym_u, exchange=ex_arg, capital=cap_arg, use_llm=False)
                deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
                dq = deep_map.get(oracle["symbol"])
                cf = _compute_counterfactual(oracle, dq)
                results["primary_oracle"] = oracle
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
                cards["counterfactual"] = cf
                results["counterfactual"] = cf
                if oracle["symbol"] not in observed_symbols:
                    observed_symbols.insert(0, oracle["symbol"])
                return {
                    "symbol": oracle["symbol"],
                    "exchange": oracle["exchange"],
                    "verdict": oracle["verdict"],
                    "strategy": oracle["strategy"],
                    "levels": oracle["levels"],
                    "technicals": oracle["technicals"],
                    "swing_15d": oracle["models"]["swing_15d"],
                    "intraday_ml": oracle["models"]["intraday_ml"],
                    "ensemble": oracle["ensemble"],
                    "deep_quant_pytorch": dq,
                    "counterfactual": cf,
                    "news_debate": oracle["models"].get("news_debate"),
                }

            if tool_name == "get_pytorch_conformal_prediction":
                if "pytorch_temporal_conformal_net" not in tools_run:
                    tools_run.append("pytorch_temporal_conformal_net")
                deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
                dq_st = get_deep_quant_status()
                results["deep_quant_status"] = dq_st
                sym_u = _norm_sym(args.get("symbol") or "")
                if sym_u and sym_u in deep_map:
                    dq = deep_map[sym_u]
                    cards["deep_quant_conformal"] = dq
                    results["primary_deep_quant"] = dq
                    if sym_u not in observed_symbols:
                        observed_symbols.append(sym_u)
                    return {"status": dq_st, "prediction": dq}
                top_deep = sorted(deep_map.values(), key=lambda x: x.get("deep_pred_15d_pct", 0.0), reverse=True)[:5]
                return {"status": dq_st, "top_5_predictions": top_deep}

            if tool_name == "get_top_swing_opportunities":
                if "swing_15d_cnc_ranker" not in tools_run:
                    tools_run.append("swing_15d_cnc_ranker")
                cap_arg = float(args.get("capital") or capital)
                lim = max(1, min(int(args.get("limit") or 5), 10))
                sw = await asyncio.to_thread(score_latest_swing_universe, capital=cap_arg)
                picks = (sw.get("recommendations") or [])[:lim]
                results["top_picks"] = picks
                cards["top_picks"] = picks
                return {
                    "as_of": sw.get("as_of"),
                    "stale_days": sw.get("stale_days"),
                    "nifty_above_sma200": sw.get("nifty_above_sma200"),
                    "nifty_above_sma50": sw.get("nifty_above_sma50"),
                    "recommendations": picks,
                }

            if tool_name == "compare_nse_stocks":
                if "multi_stock_quant_comparator" not in tools_run:
                    tools_run.append("multi_stock_quant_comparator")
                if "pytorch_temporal_conformal_net" not in tools_run:
                    tools_run.append("pytorch_temporal_conformal_net")
                cap_arg = float(args.get("capital") or capital)
                raw_syms = args.get("symbols") or symbols or ["RELIANCE", "TCS"]
                target_syms = [_norm_sym(s) for s in raw_syms if _norm_sym(s) in INSTRUMENT_KEYS][:4]
                if len(target_syms) < 2:
                    sw = await asyncio.to_thread(score_latest_swing_universe, capital=cap_arg)
                    for r in sw.get("all_ranked", []):
                        cand_s = str(r["symbol"]).upper()
                        if cand_s not in target_syms:
                            target_syms.append(cand_s)
                        if len(target_syms) >= 3:
                            break
                deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
                oracles = await asyncio.gather(*(
                    answer_stock_question(f"Analyze {s}", symbol=s, exchange=ex_u, capital=cap_arg, use_llm=False)
                    for s in target_syms
                ))
                comp_rows = []
                for o in oracles:
                    s = o["symbol"]
                    if s not in observed_symbols:
                        observed_symbols.append(s)
                    dq = deep_map.get(s, {})
                    sw_m = o["models"]["swing_15d"]
                    ml_m = o["models"]["intraday_ml"]
                    comp_rows.append({
                        "symbol": s,
                        "verdict": o["verdict"],
                        "ltp": o["levels"]["entry_price_inr"],
                        "stop_loss": o["levels"]["stop_loss_inr"],
                        "target": o["levels"]["target_price_inr"],
                        "suggested_qty": o["levels"]["suggested_qty"],
                        "swing_rank": sw_m.get("rank"),
                        "swing_15d_net_pct": sw_m.get("predicted_15d_net_pct"),
                        "deep_pred_15d_pct": dq.get("deep_pred_15d_pct"),
                        "conformal_low_90_pct": dq.get("conformal_low_90_pct"),
                        "conformal_high_90_pct": dq.get("conformal_high_90_pct"),
                        "conformal_width_90_pct": dq.get("conformal_width_90_pct"),
                        "ml_prob_pct": round(float(ml_m["raw_probability"]) * 100.0, 1) if ml_m.get("raw_probability") is not None else None,
                        "rsi": o["technicals"]["rsi"],
                    })
                results["comparison_table"] = comp_rows
                cards["comparison_table"] = comp_rows
                return {"comparison": comp_rows}

            if tool_name == "fetch_live_news_and_sentiment":
                sym_u = _norm_sym(args.get("symbol") or (symbols[0] if symbols else "NIFTY50"))
                if "live_news_sentiment_agent" not in tools_run:
                    tools_run.append("live_news_sentiment_agent")
                live_items = await asyncio.to_thread(ai_debate_engine.fetch_live_headlines, sym_u, 3)
                radar_items = event_radar.fetch_recent_events(sym_u, include_simulated=False)[:2]
                seen_hl: set[str] = set()
                news_rows = []
                for src_item in live_items + radar_items:
                    hl = str(src_item.get("headline") or "").strip()
                    if not hl or hl in seen_hl:
                        continue
                    seen_hl.add(hl)
                    news_rows.append({
                        "symbol": sym_u,
                        "headline": hl,
                        "source": src_item.get("source"),
                        "published_at": src_item.get("published_at"),
                        "nlp": score_financial_text_nlp(hl),
                    })
                results["news_nlp"] = news_rows
                cards["news_nlp"] = news_rows
                return {"symbol": sym_u, "headlines": news_rows}

            if tool_name == "get_portfolio_and_performance":
                if "portfolio_and_learning_audit" not in tools_run:
                    tools_run.append("portfolio_and_learning_audit")
                pm = trading_engine.get_performance_metrics()
                eq = capital
                cash = capital
                positions: list[dict[str, Any]] = []
                try:
                    broker = trading_engine.broker
                    if broker is not None:
                        acct = await broker.get_account()
                        positions = await broker.get_positions()
                        eq = float(acct.get("total_equity", capital))
                        cash = float(acct.get("cash", capital))
                except Exception:
                    pass
                port_snap = {
                    "equity": round(eq, 2),
                    "cash": round(cash, 2),
                    "open_positions_count": len(positions),
                    "positions": positions[:10],
                    "performance_metrics": pm,
                }
                results["portfolio"] = port_snap
                cards["portfolio"] = port_snap
                return port_snap

            if tool_name == "get_system_readiness_and_oos_gates":
                if "oos_readiness_gates" not in tools_run:
                    tools_run.append("oos_readiness_gates")
                rd = get_readiness_snapshot()
                dq_st = get_deep_quant_status()
                results["readiness"] = rd
                results["deep_quant_status"] = dq_st
                cards["readiness"] = {
                    "paper_ready": rd.get("paper_ready"),
                    "swing_oos_ready": rd.get("swing_oos_ready"),
                    "intraday_oos_ready": rd.get("intraday_oos_ready"),
                    "live_capital_ready": rd.get("live_capital_ready"),
                    "recommended_strategy": rd.get("recommended_strategy"),
                    "blocking_reasons": rd.get("blocking_reasons", []),
                    "deep_quant_state": dq_st.get("state"),
                }
                return {
                    **cards["readiness"],
                    "checks": rd.get("checks"),
                    "daily_model": rd.get("daily_model"),
                    "walk_forward_oos_summary": {
                        k: (rd.get("walk_forward_oos") or {}).get(k)
                        for k in ("combined_trades", "combined_net_profit", "combined_profit_factor", "mean_trade_pnl_95pct_ci")
                    },
                    "swing_summary": (rd.get("swing_15d_model") or {}).get("summary"),
                }

            if tool_name == "train_models_with_live_upstox_data":
                if "live_training_pipeline" not in tools_run:
                    tools_run.append("live_training_pipeline")
                from intelligence.training_pipeline import run_live_training_pipeline

                train_res = await run_live_training_pipeline(
                    days_back=max(5, int(args.get("days_back") or 60)),
                    full_refresh=bool(args.get("full_refresh", False)),
                    include_swing=bool(args.get("include_swing", True)),
                    include_pytorch=bool(args.get("include_pytorch", True)),
                    epochs=max(1, min(50, int(args.get("epochs") or 12))),
                )
                results["training_report"] = train_res
                cards["training_report"] = {
                    "status": train_res.get("status"),
                    "duration_seconds": train_res.get("duration_seconds"),
                    "repaired_split_symbols": (train_res.get("cache_refresh") or {}).get("repaired_split_symbols") or [],
                    "swing_model": train_res.get("swing_model"),
                    "pytorch_model": train_res.get("pytorch_model"),
                    "readiness": train_res.get("readiness"),
                    "top_swing_candidates": train_res.get("top_swing_candidates") or [],
                }
                return train_res

            if tool_name == "execute_live_paper_trading_cycle":
                if "live_paper_trading_cycle" not in tools_run:
                    tools_run.append("live_paper_trading_cycle")
                from intelligence.training_pipeline import run_live_paper_trading_step

                strat_raw = str(args.get("auto_strategy") or "swing_cnc").strip().lower()
                strat = strat_raw if strat_raw in ("swing_cnc", "hybrid", "intraday") else "swing_cnc"
                target_inr = float(args.get("target_profit_inr") or 1000.0)
                cycle_res = await run_live_paper_trading_step(
                    auto_strategy=strat,  # type: ignore[arg-type]
                    target_profit_inr=target_inr,
                )
                results["paper_cycle"] = cycle_res
                cards["paper_cycle"] = cycle_res
                return cycle_res

            return {"error": f"Unknown tool: {tool_name}"}

        # 1. Try authentic autonomous multi-step ReAct tool-calling AI Agent first
        system_prompt = (
            "You are an autonomous NSE/BSE Quantitative Trading AI Agent backed by real executable backend tools: "
            "live Upstox quotes, PyTorch TemporalAlphaPatchNet + 90% Conformal Uncertainty Intervals, "
            "an 8/8 OOS-validated 15d CNC Swing Ensemble, a 6-model Intraday ML Tribunal, live Yahoo/EventRadar news, "
            "PaperBroker portfolio state, OOS readiness gates, live Upstox model retraining (train_models_with_live_upstox_data), "
            "and autonomous live paper trading execution (execute_live_paper_trading_cycle).\n"
            f"Session defaults: exchange={ex_u}, capital_inr={capital:.0f}, recent_symbols={sess.get('last_symbols') or []}.\n"
            "INSTRUCTIONS:\n"
            "- Decide on your own which tool(s) to call (and call multiple tools if needed) to gather real evidence before answering.\n"
            "- Use ONLY numbers and headlines actually returned by your tools—never invent prices, metrics, or override NO_TRADE/safety gates.\n"
            "- When asked to train models or pursue a live profit target (e.g., 1000 INR), call train_models_with_live_upstox_data and/or "
            "execute_live_paper_trading_cycle, distinguish blind OOS holdout profit from live PaperBroker equity/realized/unrealized PnL, and NEVER promise future profit.\n"
            "- If the user asks a general question or what-if scenario, inspect relevant readiness/portfolio/news/market tools as needed and reason clearly and naturally."
        )
        react_res = await ai_debate_engine.run_tool_calling_agent(
            system_prompt=system_prompt,
            user_message=message,
            history=sess["history"],
            tool_declarations=_AGENT_TOOL_DECLARATIONS,
            tool_executor=_execute_agent_tool,
            max_steps=4,
            temperature=0.15,
            max_output_tokens=650,
        )
        if react_res and react_res.get("reply"):
            reply = str(react_res["reply"])
            resolved_syms = (
                [r["symbol"] for r in results["comparison_table"]]
                if "comparison_table" in results
                else ([results["primary_oracle"]["symbol"]] if "primary_oracle" in results else observed_symbols)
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
                "tool_calls_trace": react_res.get("tool_calls_trace", []),
                "agent_mode": "autonomous_tool_calling",
                "reply": reply,
                "structured_reply": _compose_deterministic_chat_reply(parsed, tools_run, results) if results else reply,
                "answer_source": react_res.get("provider", "gemini_react_tool_agent"),
                "cards": cards,
                "history_length": len(sess["history"]),
            }

        # 2. Deterministic offline/test fallback when remote LLMs are disabled or unreachable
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
        compact_for_llm = {
            "parsed": parsed,
            "tools_run": tools_run,
            "cards": cards,
            "deterministic_summary": det_reply,
        }
        llm_reply = await asyncio.to_thread(_optional_gemini_chat_synthesis, message, sess["history"], compact_for_llm)
        reply = llm_reply or det_reply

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
            "agent_mode": "gemini_synthesis" if llm_reply else "deterministic_fallback",
            "reply": reply,
            "structured_reply": det_reply,
            "answer_source": "gemini_agentic_grounded" if llm_reply else "deterministic_nlp_agent",
            "cards": cards,
            "history_length": len(sess["history"]),
        }


trading_chat_agent = TradingChatAgent()
