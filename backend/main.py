"""
main.py — FastAPI application entry point.

Startup sequence:
  1. Configure logging
  2. Validate critical safety settings
  3. Initialize DB connection pool
  4. Register all API routers
  5. Register exception handlers
  6. Expose health + metrics endpoints
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from core.config import get_settings
from core.exceptions import (
    MarketIntelligenceError,
    domain_exception_handler,
    generic_exception_handler,
)
from core.logging_config import configure_logging, get_logger
from db.session import MongoDBManager

settings = get_settings()

# ── Logging (must be first) ───────────────────────────────────
configure_logging(
    log_level=settings.log_level,
    log_format=settings.log_format,
)
logger = get_logger("main")


# ── Lifespan ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown logic."""
    import asyncio

    logger.info("🚀 Market Intelligence AI starting")

    # Init MongoDB
    MongoDBManager.get_client()

    warmup_task = None
    live_stream_task = None
    nightly_scheduler_task = None
    sequence_task = None
    if "PYTEST_CURRENT_TEST" not in os.environ:
        async def _warm_quant_caches() -> None:
            try:
                from trading.paper_broker import PaperBroker, default_paper_state_path
                from trading.bot_engine import engine, load_bot_runtime_state
                from trading.execution_agent import execution_agent
                from services.ingestion import live_feed
                from intelligence.swing_alpha import score_latest_swing_universe
                from intelligence.deep_quant_net import predict_deep_swing_for_universe

                live_feed.connect()
                if settings.live_trading_enabled:
                    # A market data warmup must never create or resume an execution account.
                    return
                if engine.broker is None:
                    engine.broker = PaperBroker(
                        initial_capital=settings.paper_trading_initial_capital,
                        state_path=default_paper_state_path(),
                    )
                execution_agent.attach_broker(engine.broker)
                acct = await engine.broker.get_account()
                equity = float(acct.get("total_equity") or settings.paper_trading_initial_capital)
                await asyncio.gather(
                    asyncio.to_thread(score_latest_swing_universe, capital=equity),
                    asyncio.to_thread(predict_deep_swing_for_universe),
                    return_exceptions=True,
                )
                try:
                    from api.routes.signals import list_signals
                    from intelligence.options_regime_agent import fetch_live_options_regime
                    from intelligence.rss_ingester import ingest_public_news

                    _, regime_snap, _ = await asyncio.wait_for(
                        asyncio.gather(
                            list_signals(),
                            fetch_live_options_regime(),
                            ingest_public_news(),
                            return_exceptions=True,
                        ),
                        timeout=14.0,
                    )
                    if isinstance(regime_snap, dict) and regime_snap.get("status"):
                        engine._latest_market_regime = regime_snap
                except Exception:
                    pass
                logger.info("Quant warmup complete (Swing + PyTorch Conformal + Signals caches primed for Rs.%.0f)", equity)

                if not settings.live_trading_enabled:
                    rt_state = load_bot_runtime_state()
                    if rt_state.get("should_run") and not engine.is_running:
                        strat = rt_state.get("auto_strategy") or "swing_cnc"
                        if strat not in {"swing_cnc", "hybrid", "intraday"}:
                            strat = "swing_cnc"
                        engine.start(
                            market_mode=rt_state.get("market_mode") or "stocks",
                            auto_strategy=strat,
                        )
                        logger.info("Resumed paper trading engine automatically (mode=%s)", strat)
            except Exception as exc:
                logger.warning("Background quant warmup skipped: %s", exc)

        async def _nightly_meta_scheduler() -> None:
            """Check every 5m and run MetaAgent post-market drift check once daily after 18:00 IST on weekdays."""
            from datetime import datetime
            import json
            from intelligence.meta_agent import IST_ZONE, META_AUDIT_REPORT_PATH, run_nightly_meta_check

            while True:
                try:
                    now_ist = datetime.now(IST_ZONE)
                    if now_ist.weekday() < 5 and now_ist.hour >= 18:
                        today_tag = now_ist.strftime("%Y-%m-%d")
                        last_date = ""
                        if META_AUDIT_REPORT_PATH.is_file():
                            try:
                                raw = json.loads(META_AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
                                last_date = str(raw.get("checked_at_ist") or "")[:10]
                            except Exception:
                                pass
                        if last_date != today_tag:
                            await run_nightly_meta_check(trigger_retrain_if_needed=False, days_back=30)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Nightly MetaAgent check skipped: %s", exc)
                await asyncio.sleep(300)

        async def _live_market_stream_loop() -> None:
            """Continuously ingest real-time Upstox quotes into LiveFeed & PaperBroker MTM."""
            from datetime import datetime, timezone
            from services.ingestion import sync_live_ticks_once
            from trading.bot_engine import _is_nse_swing_session_open

            await asyncio.sleep(3.0)
            while True:
                in_session = _is_nse_swing_session_open(datetime.now(timezone.utc))
                if not in_session:
                    await asyncio.sleep(25)
                    continue
                try:
                    await sync_live_ticks_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Live tick poll cycle skipped: %s", exc)
                await asyncio.sleep(6)

        sequence_task = asyncio.create_task(sequence_research.refresh_worker())
        warmup_task = asyncio.create_task(_warm_quant_caches())
        live_stream_task = asyncio.create_task(_live_market_stream_loop())
        nightly_scheduler_task = asyncio.create_task(_nightly_meta_scheduler())

    yield  # Application is running

    for bg_task in (warmup_task, live_stream_task, nightly_scheduler_task, sequence_task):
        if bg_task is not None and not bg_task.done():
            bg_task.cancel()
    try:
        from services.providers.upstox_market_data import close_shared_http_clients

        await close_shared_http_clients()
    except Exception:
        pass
    logger.info("Market Intelligence AI shutting down")
    if MongoDBManager.client:
        MongoDBManager.client.close()


# ── App ───────────────────────────────────────────────────────

app = FastAPI(
    title="Market Intelligence AI",
    lifespan=lifespan,
)


# ── Middleware ────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    allow_headers=["*"],
)


# ── Exception handlers ────────────────────────────────────────

app.add_exception_handler(MarketIntelligenceError, domain_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)


# ── Routers ──────────────────────────────────────────────────

from api.routes import health, signals, portfolio, bot, orders, news, finance
from api.routes import agents as agents_route
from api.routes.token import router as token_router
from api.routes.auth import router as auth_router

app.include_router(health.router, tags=["Health"])
app.include_router(auth_router, prefix="/api/v1/auth", tags=["Auth"])
app.include_router(signals.router, prefix="/api/v1/signals", tags=["Signals"])
app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["Portfolio"])
from api.routes import sequence_research
app.include_router(sequence_research.router, prefix="/api/v1/bot", tags=["Research"])
app.include_router(bot.router, prefix="/api/v1/bot", tags=["Bot"])
app.include_router(orders.router, prefix="/api/v1/orders", tags=["Orders"])
app.include_router(news.router, prefix="/api/v1/news", tags=["News"])
app.include_router(token_router, prefix="/api/v1/token", tags=["Token"])
app.include_router(agents_route.router, prefix="/api/v1/agents", tags=["AI Agents"])

# SME Finance module — conditionally included based on feature flag
from core.config import get_settings as _get_settings
# This module still shares a single demo profile. Keep it off protected deployments.
if (_get_settings().feature_sme_finance and _get_settings().app_env == "development"
        and not _get_settings().api_auth_enabled and not _get_settings().live_trading_enabled):
    app.include_router(finance.router, prefix="/api/v1/finance", tags=["SME Finance"])


async def _build_ws_telemetry_snapshot() -> dict:
    """Assemble the live telemetry payload broadcast over /ws/live."""
    from datetime import datetime, timezone
    from services.ingestion import live_feed
    from trading.bot_engine import _is_nse_swing_session_open, engine

    account = {}
    positions = []
    try:
        broker = await engine._ensure_broker()
        account = await broker.get_account()
        positions = await broker.get_positions()
    except Exception:
        pass
    with live_feed._lock:
        ticks_snap = dict(live_feed.last_ticks)
        ticks_count = live_feed.ticks_ingested
    feed_status = live_feed.get_status()

    return {
        "type": "live_tick",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "market_open_ist": _is_nse_swing_session_open(datetime.now(timezone.utc)),
        "ticks_ingested": ticks_count,
        "feed_status": feed_status,
        "ticks": ticks_snap,
        "portfolio": account,
        "positions": positions,
        "bot": {
            "is_running": engine.is_running,
            "cycle_count": engine.cycle_count,
            "auto_strategy": engine.auto_strategy,
            "last_cycle_at": engine.last_cycle_at,
        },
    }


@app.websocket("/ws/live")
async def live_telemetry_websocket(websocket: WebSocket):
    """Push real-time ticks, portfolio equity/P&L, and bot telemetry over WebSocket."""
    import asyncio

    if settings.api_auth_enabled or settings.is_production or settings.live_trading_enabled:
        from api.deps import _parse_b2b_keys, _verify_api_key
        from core.security import decode_token, has_permission

        key_hdr = (websocket.headers.get("x-api-key") or "").strip()
        auth_hdr = (websocket.headers.get("authorization") or "").strip()
        role = None
        scheme, _, token = auth_hdr.partition(" ")
        if scheme.lower() == "bearer" and token:
            try:
                payload = decode_token(token)
                if payload.get("type") == "access" and payload.get("sub") and payload.get("exp"):
                    role = str(payload.get("role", "viewer"))
            except Exception:
                pass
        if role is None and key_hdr:
            role = _verify_api_key(key_hdr, _parse_b2b_keys(settings.b2b_api_keys))
        if not role or not has_permission(role, "read:portfolio"):
            await websocket.close(code=1008)
            return

    await websocket.accept()
    try:
        while True:
            await websocket.send_json(await _build_ws_telemetry_snapshot())
            await asyncio.sleep(3.0)
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass
