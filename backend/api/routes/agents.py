"""
api/routes/agents.py — Clean Dual-Agent Registry & Orchestration Endpoints.

Exposes the platform's two unified AI agents:
  1. `stock_trading_agent` — Financial Stock & Trading AI Agent
  2. `chatbot_agent`       — Financial Chatbot AI Agent (delegates trading/stock tools to Agent 1)
"""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from api.deps import require_api_access
from intelligence.nlp_chat_agent import trading_chat_agent
from intelligence.stock_trading_agent import stock_trading_agent

router = APIRouter()


class StockAgentStartRequest(BaseModel):
    market_mode: Literal["stocks", "crypto"] = "stocks"
    auto_strategy: Literal["swing_cnc", "hybrid", "intraday"] = "swing_cnc"


class StockAgentCycleRequest(BaseModel):
    auto_strategy: Optional[Literal["swing_cnc", "hybrid", "intraday"]] = "swing_cnc"
    target_profit_inr: float = 1000.0


class ChatbotAskRequest(BaseModel):
    message: str
    session_id: str = "default"
    symbol: Optional[str] = None
    exchange: Optional[str] = None


@router.get("", summary="List the two unified platform AI agents and live status", dependencies=[Depends(require_api_access("read:signals"))])
async def get_agents_overview():
    stock_status = await stock_trading_agent.get_status()
    chatbot_status = trading_chat_agent.get_status()
    return {
        "architecture": "dual_agent",
        "agent_count": 2,
        "agents": {
            "stock_trading_agent": stock_status,
            "chatbot_agent": chatbot_status,
        },
    }


@router.get("/stock/status", summary="Agent 1: Financial Stock & Trading AI Agent status", dependencies=[Depends(require_api_access("read:signals"))])
async def get_stock_agent_status():
    return await stock_trading_agent.get_status()


@router.post("/stock/start", summary="Agent 1: Start autonomous paper trading", dependencies=[Depends(require_api_access("paper_trade"))])
async def start_stock_agent(payload: StockAgentStartRequest):
    res = await stock_trading_agent.start_autonomous_trading(
        market_mode=payload.market_mode,
        auto_strategy=payload.auto_strategy,
    )
    return {"agent_id": stock_trading_agent.AGENT_ID, **res}


@router.post("/stock/stop", summary="Agent 1: Stop autonomous paper trading", dependencies=[Depends(require_api_access("paper_trade"))])
async def stop_stock_agent():
    res = await stock_trading_agent.stop_autonomous_trading()
    return {"agent_id": stock_trading_agent.AGENT_ID, **res}


@router.post("/stock/cycle", summary="Agent 1: Run one autonomous paper-trading cycle", dependencies=[Depends(require_api_access("paper_trade"))])
async def run_stock_agent_cycle(payload: StockAgentCycleRequest):
    res = await stock_trading_agent.execute_paper_cycle(
        auto_strategy=payload.auto_strategy or "swing_cnc",
        target_profit_inr=payload.target_profit_inr,
    )
    return {"agent_id": stock_trading_agent.AGENT_ID, **res}


@router.get("/chatbot/status", summary="Agent 2: Financial Chatbot AI Agent status", dependencies=[Depends(require_api_access("read:signals"))])
async def get_chatbot_agent_status():
    return trading_chat_agent.get_status()


@router.post("/chatbot/ask", summary="Agent 2: Conversational financial chatbot (delegates tools to Agent 1)", dependencies=[Depends(require_api_access("read:signals"))])
async def ask_chatbot_agent(payload: ChatbotAskRequest):
    res = await trading_chat_agent.chat(
        payload.message,
        session_id=payload.session_id,
        symbol=payload.symbol,
        exchange=payload.exchange,
    )
    if isinstance(res, dict):
        tools = set(res.get("tools_run") or [])
        res.setdefault("agent_id", trading_chat_agent.AGENT_ID)
        res.setdefault("agent_name", trading_chat_agent.AGENT_NAME)
        if tools:
            res.setdefault("delegated_to_agent", stock_trading_agent.AGENT_ID)
            res.setdefault("delegated_to_agent_name", stock_trading_agent.AGENT_NAME)
        else:
            res.setdefault("delegated_to_agent", None)
    return res


@router.get("/specialists", summary="Unified Specialist Signal, Derivatives Regime, Monte Carlo & Risk Breakdown", dependencies=[Depends(require_api_access("read:signals"))])
async def get_specialists_telemetry():
    """Return combined telemetry across Swing, PyTorch Conformal, Intraday, Options/VIX, Monte Carlo, MetaAgent & RiskManager."""
    from intelligence.meta_agent import evaluate_agent_drift
    from intelligence.monte_carlo_agent import get_cached_stress_report
    from intelligence.options_regime_agent import fetch_live_options_regime
    from trading.bot_engine import engine

    regime = await fetch_live_options_regime()
    return {
        "market_regime": regime,
        "monte_carlo_stress": get_cached_stress_report(),
        "meta_drift": evaluate_agent_drift(),
        "risk_telemetry": engine.risk_manager.get_metrics_summary(),
        "bot_performance": engine.get_performance_metrics(),
    }


@router.get("/boss/{symbol}", summary="Evaluate Hierarchical BossAgent Signal Fusion for a Symbol", dependencies=[Depends(require_api_access("read:signals"))])
async def get_boss_symbol_evaluation(symbol: str):
    """Run live multi-specialist signal fusion (Microstructure + Swing + DeepQuant + Options + News + Cost)."""
    from core.config import get_settings
    from trading.bot_engine import engine
    from intelligence.boss_agent import evaluate_symbol_boss

    cap = float(getattr(get_settings(), "paper_trading_initial_capital", 50_000.0) or 50_000.0)
    if getattr(engine, "broker", None) is not None:
        try:
            acct = await engine.broker.get_account()
            cap = float(acct.get("equity") or acct.get("cash") or cap)
        except Exception:
            pass
    try:
        return await evaluate_symbol_boss(symbol=symbol, capital=cap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

