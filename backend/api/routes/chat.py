"""api/routes/chat.py — Multi-Turn Agentic NLP Financial Chat & PyTorch Deep Quant Inspection."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from api.deps import require_api_access

router = APIRouter()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User financial question or command")
    session_id: str = Field(default="default", description="Conversation session ID for multi-turn memory")
    symbol: str | None = Field(default=None, description="Optional explicit NSE/BSE equity ticker")
    exchange: str | None = Field(default=None, description="Optional exchange preference: NSE or BSE")


@router.post("", summary="Agent 2: Conversational Financial Chatbot (delegates stock & trading tools to Agent 1)", dependencies=[Depends(require_api_access("read:signals"))])
async def post_chat(payload: ChatRequest):
    from intelligence.nlp_chat_agent import trading_chat_agent
    from intelligence.stock_trading_agent import stock_trading_agent

    res = await trading_chat_agent.chat(
        payload.message,
        session_id=payload.session_id,
        symbol=payload.symbol,
        exchange=payload.exchange,
    )
    if isinstance(res, dict):
        delegated = bool(res.get("tools_run"))
        res.setdefault("agent_id", trading_chat_agent.AGENT_ID)
        res.setdefault("agent_name", trading_chat_agent.AGENT_NAME)
        if delegated:
            res.setdefault("delegated_to_agent", stock_trading_agent.AGENT_ID)
            res.setdefault("delegated_to_agent_name", stock_trading_agent.AGENT_NAME)
        else:
            res.setdefault("delegated_to_agent", None)
            res.setdefault("delegated_to_agent_name", None)
    return res


@router.get("/history/{session_id}", summary="Get chat session turns", dependencies=[Depends(require_api_access("read:signals"))])
async def get_chat_history(session_id: str):
    from intelligence.nlp_chat_agent import trading_chat_agent

    return {"session_id": session_id, "history": trading_chat_agent.get_history(session_id)}
