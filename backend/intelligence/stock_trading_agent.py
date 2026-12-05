"""
intelligence/stock_trading_agent.py — Unified Agent 1: Financial Stock & Trading AI Agent.

Consolidates all NSE stock analysis, 15-day Swing CNC ensemble ranking, PyTorch
TemporalAlphaPatchNet + 90% Split Conformal predictions, counterfactual reasoning,
autonomous paper-trading execution (AITradingEngine + PaperBroker with realistic Upstox
CNC brokerage/DP costs), online mistake learning, and live Upstox retraining under
one authoritative agent interface.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Dict, List


class StockTradingAgent:
    """Agent 1: Unified Financial Stock Research & Autonomous Paper-Trading AI Agent."""

    AGENT_ID = "stock_trading_agent"
    AGENT_NAME = "Financial Stock & Trading AI Agent"
    ROLE = (
        "Unified NSE Stock Research, 15d Swing CNC Ensemble (Validated 8/8 OOS Gates), "
        "PyTorch Conformal Uncertainty, Autonomous Paper Trading & Online Mistake Learning"
    )
    CAPABILITIES = [
        "live_nse_quotes",
        "4_pillar_stock_setup",
        "15d_swing_cnc_ranking",
        "pytorch_conformal_90",
        "stock_comparison",
        "news_catalyst_veto",
        "autonomous_swing_paper_trading",
        "live_upstox_retraining",
        "paper_money_arena_oos",
        "online_mistake_learning",
    ]

    @staticmethod
    def norm_symbol(raw_sym: str) -> str:
        from services.providers.upstox_market_data import INSTRUMENT_KEYS

        s = str(raw_sym or "").strip().upper()
        return "ETERNAL" if s == "ZOMATO" and "ETERNAL" in INSTRUMENT_KEYS else s

    @staticmethod
    def compute_counterfactual(
        oracle: Dict[str, Any], deep_info: Dict[str, Any] | None
    ) -> Dict[str, Any]:
        """Compute exact blockers and numerical conditions that flip NO_TRADE -> BUY."""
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
            flip_conditions = [
                f"Setup breaks to NO_TRADE if stop-loss Rs.{oracle.get('levels', {}).get('stop_loss_inr')} hits or adverse catalyst breaks"
            ]

        return {
            "symbol": oracle.get("symbol"),
            "current_verdict": verdict,
            "blockers": reasons or ["Insufficient multi-pillar quorum evidence."],
            "flip_conditions": flip_conditions or ["Wait for positive Swing rank or confirmed intraday ML breakout."],
        }

    async def get_status(self) -> Dict[str, Any]:
        """Return consolidated status, safety gates, strategy mode, portfolio & learning metrics."""
        from datetime import datetime, timezone
        from core.config import get_settings
        from intelligence.online_learner import online_learner
        from intelligence.readiness import get_readiness_snapshot
        from intelligence.swing_alpha import _load_ledger
        from trading import bot_engine

        settings = get_settings()
        eng = bot_engine.engine
        ledger = _load_ledger()
        open_tranches = sum(1 for t in ledger.get("tranches", []) if t.get("status") == "open")
        readiness = get_readiness_snapshot()

        account: Dict[str, Any] = {
            "total_equity": round(float(settings.paper_trading_initial_capital), 2),
            "cash": round(float(settings.paper_trading_initial_capital), 2),
            "total_market_value": 0.0,
            "total_pnl": 0.0,
            "is_paper": True,
        }
        positions_count = 0
        try:
            broker = getattr(eng, "broker", None)
            if broker is None and "PYTEST_CURRENT_TEST" not in os.environ:
                broker = await eng._ensure_broker()
            if broker is not None:
                acct = await broker.get_account()
                positions = await broker.get_positions()
                account = acct
                positions_count = len(positions)
        except Exception:
            pass

        return {
            "agent_id": self.AGENT_ID,
            "agent_name": self.AGENT_NAME,
            "role": self.ROLE,
            "live_trading_enabled": bool(settings.live_trading_enabled),
            "is_running": bool(eng.is_running),
            "market_mode": eng.market_mode,
            "auto_strategy": eng.auto_strategy,
            "recommended_strategy": readiness.get("recommended_strategy") or "swing_15d_cnc_delivery",
            "cycle_count": int(eng.cycle_count),
            "last_cycle_at": eng.last_cycle_at,
            "market_open_ist": bot_engine._is_nse_intraday_open(datetime.now(timezone.utc)),
            "swing_session_open_ist": bot_engine._is_nse_swing_session_open(datetime.now(timezone.utc)),
            "active_swing_tranches": open_tranches,
            "protected_swing_symbols": sorted(eng.get_protected_swing_symbols()),
            "paper_ready": bool(readiness.get("paper_ready", False)),
            "swing_oos_ready": bool(readiness.get("swing_oos_ready", False)),
            "intraday_oos_ready": bool(readiness.get("intraday_oos_ready", False)),
            "deep_quant_ready": bool(readiness.get("deep_quant_ready", False)),
            "live_capital_ready": bool(readiness.get("live_capital_ready", False)),
            "blocking_reasons": list(readiness.get("blocking_reasons") or []),
            "research_blocking_reasons": list(readiness.get("research_blocking_reasons") or []),
            "account": account,
            "positions_count": positions_count,
            "performance_metrics": eng.get_performance_metrics(),
            "online_learning": online_learner.get_summary(),
            "capabilities": list(self.CAPABILITIES),
        }

    async def get_live_quote(self, symbol: str) -> Dict[str, Any]:
        from services.providers.upstox_market_data import get_live_quote as fetch_quote

        sym_u = self.norm_symbol(symbol)
        try:
            return await fetch_quote(sym_u)
        except Exception as exc:
            return {"symbol": sym_u, "error": str(exc)}

    async def analyze_stock_setup(
        self,
        message: str,
        *,
        symbol: str | None = None,
        exchange: str = "NSE",
        capital: float = 50_000.0,
    ) -> Dict[str, Any]:
        from intelligence.decision_engine import answer_stock_question
        from intelligence.deep_quant_net import predict_deep_swing_for_universe

        sym_u = self.norm_symbol(symbol or "") or None
        oracle = await answer_stock_question(
            message,
            symbol=sym_u,
            exchange=str(exchange or "NSE").upper(),
            capital=float(capital),
            use_llm=False,
        )
        deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
        dq = deep_map.get(oracle["symbol"])
        cf = self.compute_counterfactual(oracle, dq)
        models = oracle.get("models") or {}
        return {
            "oracle": oracle,
            "deep_quant_pytorch": dq,
            "microstructure_30m": models.get("microstructure_30m"),
            "options_regime": models.get("options_regime"),
            "boss_consensus": models.get("boss_consensus"),
            "counterfactual": cf,
        }

    async def get_pytorch_conformal(self, symbol: str | None = None) -> Dict[str, Any]:
        from intelligence.deep_quant_net import (
            get_deep_quant_status,
            predict_deep_swing_for_universe,
        )

        deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
        dq_st = get_deep_quant_status()
        sym_u = self.norm_symbol(symbol or "")
        if sym_u and sym_u in deep_map:
            return {"status": dq_st, "prediction": deep_map[sym_u], "symbol": sym_u}
        top_deep = sorted(
            deep_map.values(),
            key=lambda x: x.get("deep_pred_15d_pct", 0.0),
            reverse=True,
        )[:5]
        return {"status": dq_st, "top_5_predictions": top_deep, "symbol": None}

    async def get_top_swing_opportunities(
        self, *, capital: float = 50_000.0, limit: int = 5
    ) -> Dict[str, Any]:
        from intelligence.swing_alpha import score_latest_swing_universe

        lim = max(1, min(int(limit), 10))
        sw = await asyncio.to_thread(score_latest_swing_universe, capital=float(capital))
        picks = (sw.get("recommendations") or [])[:lim]
        return {
            "as_of": sw.get("as_of"),
            "stale_days": sw.get("stale_days"),
            "nifty_above_sma200": sw.get("nifty_above_sma200"),
            "nifty_above_sma50": sw.get("nifty_above_sma50"),
            "recommendations": picks,
        }

    async def compare_stocks(
        self,
        symbols: List[str],
        *,
        exchange: str = "NSE",
        capital: float = 50_000.0,
    ) -> List[Dict[str, Any]]:
        from intelligence.decision_engine import answer_stock_question
        from intelligence.deep_quant_net import predict_deep_swing_for_universe
        from intelligence.swing_alpha import score_latest_swing_universe
        from services.providers.upstox_market_data import INSTRUMENT_KEYS

        target_syms = [
            self.norm_symbol(s) for s in symbols if self.norm_symbol(s) in INSTRUMENT_KEYS
        ][:4]
        if len(target_syms) < 2:
            sw = await asyncio.to_thread(score_latest_swing_universe, capital=float(capital))
            for r in sw.get("all_ranked", []):
                cand_s = str(r["symbol"]).upper()
                if cand_s not in target_syms:
                    target_syms.append(cand_s)
                if len(target_syms) >= 3:
                    break

        deep_map = await asyncio.to_thread(predict_deep_swing_for_universe)
        oracles = await asyncio.gather(
            *(
                answer_stock_question(
                    f"Analyze {s}",
                    symbol=s,
                    exchange=str(exchange or "NSE").upper(),
                    capital=float(capital),
                    use_llm=False,
                )
                for s in target_syms
            )
        )
        comp_rows: List[Dict[str, Any]] = []
        for o in oracles:
            s = o["symbol"]
            dq = deep_map.get(s, {})
            sw_m = o["models"]["swing_15d"]
            ml_m = o["models"]["intraday_ml"]
            comp_rows.append(
                {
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
                    "ml_prob_pct": (
                        round(float(ml_m["raw_probability"]) * 100.0, 1)
                        if ml_m.get("raw_probability") is not None
                        else None
                    ),
                    "rsi": o["technicals"]["rsi"],
                }
            )
        return comp_rows

    async def get_news_and_sentiment(
        self,
        symbol: str = "NIFTY50",
        *,
        scorer: Callable[[str], Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        from intelligence.ai_debate import ai_debate_engine
        from intelligence.event_radar import event_radar

        sym_u = self.norm_symbol(symbol)
        live_items = await asyncio.to_thread(ai_debate_engine.fetch_live_headlines, sym_u, 3)
        radar_items = event_radar.fetch_recent_events(sym_u, include_simulated=False)[:2]
        seen_hl: set[str] = set()
        news_rows: List[Dict[str, Any]] = []
        for src_item in live_items + radar_items:
            hl = str(src_item.get("headline") or "").strip()
            if not hl or hl in seen_hl:
                continue
            seen_hl.add(hl)
            row: Dict[str, Any] = {
                "symbol": sym_u,
                "headline": hl,
                "source": src_item.get("source"),
                "published_at": src_item.get("published_at"),
            }
            if scorer is not None:
                row["nlp"] = scorer(hl)
            news_rows.append(row)
        return {"symbol": sym_u, "headlines": news_rows}

    async def get_portfolio_and_performance(
        self, *, default_capital: float = 50_000.0
    ) -> Dict[str, Any]:
        from trading import bot_engine

        eng = bot_engine.engine
        pm = eng.get_performance_metrics()
        eq = float(default_capital)
        cash = float(default_capital)
        positions: list[dict[str, Any]] = []
        try:
            broker = eng.broker
            if broker is not None:
                acct = await broker.get_account()
                positions = await broker.get_positions()
                eq = float(acct.get("total_equity", default_capital))
                cash = float(acct.get("cash", default_capital))
        except Exception:
            pass
        return {
            "equity": round(eq, 2),
            "cash": round(cash, 2),
            "open_positions_count": len(positions),
            "positions": positions[:10],
            "performance_metrics": pm,
        }

    async def get_readiness_and_gates(self) -> Dict[str, Any]:
        from intelligence.deep_quant_net import get_deep_quant_status
        from intelligence.readiness import get_readiness_snapshot

        rd = get_readiness_snapshot()
        dq_st = get_deep_quant_status()
        return {"readiness": rd, "deep_quant_status": dq_st}

    async def get_learning_summary(self) -> Dict[str, Any]:
        from intelligence.online_learner import online_learner

        return online_learner.get_summary()

    async def get_learning_report(self) -> Dict[str, Any]:
        return {"status": "ok", **(await self.get_learning_summary())}

    async def reset_paper_portfolio(
        self,
        *,
        initial_capital: float = 20_000.0,
        clear_ledger: bool = True,
        reset_learning: bool = False,
    ) -> Dict[str, Any]:
        from trading import bot_engine

        return await bot_engine.engine.reset_paper_account(
            initial_capital=float(initial_capital),
            clear_ledger=bool(clear_ledger),
            reset_learning=bool(reset_learning),
        )

    async def run_paper_arena(
        self,
        *,
        initial_capital: float = 20_000.0,
        arena_sessions: int = 120,
        ml_mode: str = "aggressive",
    ) -> Dict[str, Any]:
        from intelligence.paper_arena import run_paper_arena_simulation

        return await run_paper_arena_simulation(
            initial_capital=float(initial_capital),
            arena_sessions=max(30, min(365, int(arena_sessions))),
            ml_mode="standard" if str(ml_mode).strip().lower() == "standard" else "aggressive",
        )

    async def execute_paper_cycle(
        self, *, auto_strategy: str = "swing_cnc", target_profit_inr: float = 1000.0
    ) -> Dict[str, Any]:
        from intelligence.training_pipeline import run_live_paper_trading_step

        return await run_live_paper_trading_step(
            auto_strategy=auto_strategy,
            target_profit_inr=float(target_profit_inr),
        )

    async def retrain_models(self, **kwargs: Any) -> Dict[str, Any]:
        from intelligence.training_pipeline import run_live_training_pipeline

        return await run_live_training_pipeline(**kwargs)

    async def start_autonomous_trading(
        self, *, market_mode: str = "stocks", auto_strategy: str = "swing_cnc"
    ) -> Dict[str, Any]:
        import inspect
        from trading import bot_engine

        eng = bot_engine.engine
        raw = eng.start(market_mode=market_mode, auto_strategy=auto_strategy)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, dict):
            return raw
        started = bool(raw)
        return {
            "status": "started" if started else ("already_running" if eng.is_running else "unavailable"),
            "is_running": bool(eng.is_running),
            "market_mode": eng.market_mode,
            "auto_strategy": eng.auto_strategy,
        }

    async def stop_autonomous_trading(self) -> Dict[str, Any]:
        import inspect
        from trading import bot_engine

        eng = bot_engine.engine
        raw = eng.stop()
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, dict):
            return raw
        return {
            "status": "stopped",
            "is_running": bool(eng.is_running),
        }


stock_trading_agent = StockTradingAgent()
