from typing import Literal, Optional
import asyncio
import os
from time import monotonic
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel, Field, model_validator
from api.deps import require_api_access
from services.quote_validation import checked_quote, current_daily_score
from trading.bot_engine import engine

router = APIRouter()

_TARGET_PORTFOLIO_TTL_SECONDS = 60.0
_TARGET_PORTFOLIO_LOCK = asyncio.Lock()
_TARGET_PORTFOLIO_CACHE: dict[tuple[float, frozenset[str]], tuple[float, dict]] = {}
_TARGET_PORTFOLIO_REFRESHING: set[tuple[float, frozenset[str]]] = set()
_TARGET_PORTFOLIO_GEN = 0


def invalidate_target_portfolio_cache() -> None:
    """Clear cached target portfolios on trade events or data refreshes."""
    global _TARGET_PORTFOLIO_GEN
    _TARGET_PORTFOLIO_GEN += 1
    _TARGET_PORTFOLIO_CACHE.clear()


class StartRequest(BaseModel):
    market_mode: Literal["stocks", "crypto"] = "stocks"
    auto_strategy: Literal["swing_cnc", "hybrid", "intraday"] = "swing_cnc"


class RunCycleRequest(BaseModel):
    auto_strategy: Optional[Literal["swing_cnc", "hybrid", "intraday"]] = None


class LiveCashLedgerSeedRequest(BaseModel):
    confirmed: bool = False
    reason: str = Field(min_length=8, max_length=500)
    rebase: bool = False


class EmergencyKillSwitchResetRequest(BaseModel):
    confirmed: bool = False
    reason: str = Field(min_length=8, max_length=500)


class ManualPaperOrderRequest(BaseModel):
    symbol: str
    # Accept both "direction"/"BUY"/"SELL" and legacy "side"/"buy"/"sell" from frontend
    direction: Optional[Literal["BUY", "SELL"]] = None
    side: Optional[str] = None
    # Accept both "quantity" and legacy "qty"
    quantity: Optional[int] = None
    qty: Optional[int] = None

    @model_validator(mode="after")
    def _resolve_aliases(self) -> "ManualPaperOrderRequest":
        # Resolve direction from side if not provided
        if self.direction is None:
            raw = (self.side or "").strip().upper()
            if raw in ("BUY", "SELL"):
                self.direction = raw  # type: ignore[assignment]
        if self.direction is None:
            raise ValueError("'direction' (BUY/SELL) or 'side' (buy/sell) is required.")
        # Resolve quantity from qty if not provided
        if self.quantity is None:
            self.quantity = self.qty
        if self.quantity is None or self.quantity <= 0:
            raise ValueError("'quantity' or 'qty' must be a positive integer.")
        return self

@router.get("/status", dependencies=[Depends(require_api_access("read:signals"))])
async def get_status():
    from datetime import datetime, timezone
    from intelligence.swing_alpha import _load_ledger
    from trading.bot_engine import _is_nse_intraday_open

    ledger = _load_ledger()
    open_tranches = sum(1 for t in ledger.get("tranches", []) if t.get("status") == "open")
    protected_syms = sorted(engine.get_protected_swing_symbols())
    return {
        "agent_id": "stock_trading_agent",
        "agent_name": "Financial Stock & Trading AI Agent",
        "is_running": engine.is_running,
        "market_mode": engine.market_mode,
        "auto_strategy": engine.auto_strategy,
        "market_provider": "Upstox" if engine.market_mode == "stocks" else "CoinDCX",
        "crypto_ready": False,
        "cycle_count": engine.cycle_count,
        "last_cycle_at": engine.last_cycle_at,
        "is_paper": getattr(engine.broker, "is_paper", None),
        "last_paper_scan": engine.last_paper_scan if getattr(engine.broker, "is_paper", False) else None,
        "last_review": engine.last_review,
        "active_swing_tranches": open_tranches,
        "protected_swing_symbols": protected_syms,
        "recent_decisions_count": len(engine.trade_journal),
        "market_open_ist": _is_nse_intraday_open(datetime.now(timezone.utc)),
        "performance_metrics": engine.get_performance_metrics(),
        "logs": engine.logs,
    }


@router.get("/performance", dependencies=[Depends(require_api_access("read:signals"))])
async def get_performance():
    """Return closed-loop learning & institutional risk/return telemetry."""
    from intelligence.online_learner import online_learner
    from intelligence.readiness import get_readiness_snapshot

    readiness = get_readiness_snapshot()
    return {
        **engine.get_performance_metrics(),
        "swing_oos_ready": readiness.get("swing_oos_ready", False),
        "intraday_oos_ready": readiness.get("intraday_oos_ready", False),
        "deep_quant_ready": readiness.get("deep_quant_ready", False),
        "recommended_strategy": readiness.get("recommended_strategy"),
        "research_blocking_reasons": list(readiness.get("research_blocking_reasons") or []),
        "online_learning": online_learner.get_summary(),
    }


@router.get("/learning", dependencies=[Depends(require_api_access("read:signals"))])
async def get_online_learning_status():
    """Return persistent mistake-learning, dynamic model blend weights, and symbol cooldowns."""
    from intelligence.online_learner import online_learner

    return {"status": "ok", **online_learner.get_summary()}


class PaperResetRequest(BaseModel):
    initial_capital: float = Field(default=20_000.0, gt=100.0, le=100_000_000.0)
    clear_ledger: bool = True
    reset_learning: bool = False


@router.post("/paper-reset", dependencies=[Depends(require_api_access("paper_trade"))])
async def reset_paper_portfolio(payload: PaperResetRequest | None = None):
    """Reset PaperBroker to a fresh clean balance (e.g. Rs.20,000) and clear stale test/split artifacts."""
    req = payload or PaperResetRequest()
    res = await engine.reset_paper_account(
        initial_capital=req.initial_capital,
        clear_ledger=req.clear_ledger,
        reset_learning=req.reset_learning,
    )
    try:
        from api.routes import signals as _signals_routes

        _signals_routes._SWING_CACHE.clear()
        _signals_routes._SIGNALS_CACHE["ts"] = 0.0
        _signals_routes._SIGNALS_CACHE["payload"] = None
    except Exception:
        pass
    invalidate_target_portfolio_cache()
    return res


class PaperArenaRequest(BaseModel):
    initial_capital: float = Field(default=20_000.0, gt=500.0, le=100_000_000.0)
    arena_sessions: int = Field(default=120, ge=30, le=365)
    deep_epochs: int = Field(default=8, ge=1, le=30)
    run_llm_post_mortem: bool = False
    warm_online_learner: bool = False
    ml_mode: Literal["standard", "aggressive"] = "standard"


@router.post("/paper-arena", dependencies=[Depends(require_api_access("paper_trade"))])
async def run_paper_money_arena(payload: PaperArenaRequest | None = None):
    """Run a zero-leakage PaperBroker training & closed-trade learning arena over unseen NSE sessions."""
    from intelligence.paper_arena import run_paper_arena_simulation

    req = payload or PaperArenaRequest()
    return await run_paper_arena_simulation(
        initial_capital=req.initial_capital,
        arena_sessions=req.arena_sessions,
        deep_epochs=req.deep_epochs,
        run_llm_post_mortem=req.run_llm_post_mortem,
        warm_online_learner=req.warm_online_learner,
        ml_mode=req.ml_mode,
    )


@router.get("/paper-arena/latest", dependencies=[Depends(require_api_access("read:signals"))])
async def get_paper_money_arena_latest():
    """Return latest Paper-Money Arena training & adaptation benchmark report."""
    from intelligence.paper_arena import get_latest_paper_arena_report

    return get_latest_paper_arena_report()

@router.post("/start", dependencies=[Depends(require_api_access("paper_trade"))])
async def start_bot(request: StartRequest | None = None):
    market_mode = request.market_mode if request else "stocks"
    auto_strategy = request.auto_strategy if request else "swing_cnc"
    started = engine.start(market_mode=market_mode, auto_strategy=auto_strategy)
    return {
        "status": "started" if started else "unavailable",
        "market_mode": market_mode,
        "auto_strategy": engine.auto_strategy,
        "message": "CoinDCX adapter is not configured yet." if market_mode == "crypto" else None,
    }

@router.post("/stop", dependencies=[Depends(require_api_access("paper_trade"))])
async def stop_bot():
    engine.stop()
    return {"status": "stopped"}


@router.post("/run-cycle", dependencies=[Depends(require_api_access("paper_trade"))])
async def run_ai_cycle(request: RunCycleRequest | None = None):
    """Execute one immediate autonomous AI evaluation/execution cycle."""
    auto_strategy = request.auto_strategy if request else None
    result = await engine.run_single_cycle(auto_strategy=auto_strategy)
    return {"status": "ok", **result}

@router.get("/journal", dependencies=[Depends(require_api_access("read:signals"))])
async def get_journal():
    return {
        "journal": engine.trade_journal
    }


@router.get("/readiness", dependencies=[Depends(require_api_access("read:signals"))])
async def get_readiness():
    from intelligence.readiness import get_readiness_snapshot

    return get_readiness_snapshot()


@router.post("/swing/paper-scan", dependencies=[Depends(require_api_access("paper_trade"))])
async def run_swing_paper_scan(execute: bool = False, record: bool = False):
    """Score top-5 15d CNC delivery picks, optionally place paper orders using live
    Upstox market prices, and optionally record the tranche into the persistent ledger."""
    from core.config import get_settings
    from intelligence.swing_alpha import (
        SWING_TOTAL_ALLOCATION_PCT,
        record_swing_paper_tranche,
        score_latest_swing_universe,
    )
    from services.providers.upstox_market_data import get_live_quote
    from trading.paper_broker import PaperBroker, default_paper_state_path

    settings = get_settings()
    if engine.broker is None:
        engine.broker = PaperBroker(
            initial_capital=settings.paper_trading_initial_capital,
            state_path=default_paper_state_path(),
        )

    if execute and not engine.broker.is_paper:
        return {
            "status": "blocked",
            "reason": "PAPER_ONLY_ENDPOINT",
            "orders": [],
        }

    acct = await engine.broker.get_account()
    equity = float(acct.get("total_equity") or settings.paper_trading_initial_capital)
    scored = score_latest_swing_universe(
        capital=equity,
        total_allocation_pct=SWING_TOTAL_ALLOCATION_PCT,
    )
    placed: list[dict] = []

    if execute and scored.get("status") == "ok":
        if not current_daily_score(scored.get("as_of")):
            return {"status": "blocked", "reason": "STALE_OR_MISSING_DAILY_SCORE",
                    "orders": [], "executed": False, "ledger_tranche": None}
        existing_positions = await engine.broker.get_positions()
        existing = {p["symbol"].upper() for p in existing_positions}
        for sym_held in list(existing):
            try:
                q_held = await get_live_quote(sym_held)
                mark, _ = checked_quote(q_held, sym_held, max_age=settings.max_price_staleness_seconds)
                engine.broker.update_price(sym_held, mark)
            except Exception:
                return {"status": "blocked", "reason": "STALE_POSITION_MARK", "placed": []}

        for rec in scored.get("recommendations", []):
            sym = rec["symbol"].upper()
            qty = int(rec.get("suggested_qty", 0))
            if qty <= 0 or sym in existing:
                continue
            try:
                quote = await get_live_quote(sym)
                exec_price, _ = checked_quote(quote, sym, max_age=settings.max_price_staleness_seconds, book=True)
            except Exception:
                continue
            res = await engine.broker.place_order(
                ticker=sym,
                direction="BUY",
                quantity=qty,
                order_type="MARKET",
                price=exec_price,
                tag="swing_15d_cnc",
            )
            placed.append({"symbol": sym, "qty": qty, "exec_price": exec_price, "result": res})
            if res.get("status") == "FILLED":
                existing.add(sym)
        if any((p.get("result") or {}).get("status") == "FILLED" for p in placed):
            invalidate_target_portfolio_cache()

    # Record prospective tranche into the paper ledger
    recorded_tranche = None
    fills = {p["symbol"]: p["result"] for p in placed if p["result"].get("status") == "FILLED"}
    if record and fills:
        from datetime import datetime
        from core.universe import IST_ZONE
        recorded_tranche = record_swing_paper_tranche(
            recommendations=[
                {**r, "last_close": fills[r["symbol"]]["fill_price"],
                 "suggested_qty": fills[r["symbol"]]["quantity"],
                 "suggested_budget_inr": fills[r["symbol"]]["notional"]}
                for r in scored["recommendations"] if r["symbol"] in fills
            ],
            as_of=datetime.now(IST_ZONE).isoformat(),
            capital=equity,
        )

    return {
        **scored,
        "executed": bool(fills),
        "orders": placed,
        "ledger_tranche": recorded_tranche,
    }


@router.post("/swing/mark-to-market", dependencies=[Depends(require_api_access("paper_trade"))])
async def mark_paper_positions_to_live():
    """Refresh all open paper positions using live Upstox market quotes."""
    from core.config import get_settings
    from services.providers.upstox_market_data import get_live_quote
    from trading.paper_broker import PaperBroker, default_paper_state_path

    if engine.broker is None:
        settings = get_settings()
        engine.broker = PaperBroker(
            initial_capital=settings.paper_trading_initial_capital,
            state_path=default_paper_state_path(),
        )
    if not engine.broker.is_paper:
        return {"status": "blocked", "reason": "PAPER_ONLY_ENDPOINT", "updated": []}

    updated: list[dict] = []
    for pos in await engine.broker.get_positions():
        sym = pos["symbol"].upper()
        ticker = pos["ticker"]
        try:
            q = await get_live_quote(sym)
            ltp, _ = checked_quote(q, sym, max_age=get_settings().max_price_staleness_seconds)
            engine.broker.update_price(ticker, ltp)
            updated.append({"symbol": sym, "ltp": ltp})
        except Exception:
            continue

    acct = await engine.broker.get_account()
    return {"status": "ok", "updated": updated, "account": acct}


@router.post("/paper-order", dependencies=[Depends(require_api_access("paper_trade"))])
async def place_manual_paper_order(payload: ManualPaperOrderRequest):
    """Execute a simulated BUY or SELL order in PaperBroker using live Upstox LTP."""
    from fastapi import HTTPException
    from core.config import get_settings
    from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quote
    from trading.paper_broker import PaperBroker, default_paper_state_path

    sym = payload.symbol.strip().upper()
    if sym not in INSTRUMENT_KEYS:
        raise HTTPException(status_code=404, detail=f"Unknown NSE symbol: {sym}")
    if payload.quantity <= 0:
        raise HTTPException(status_code=400, detail="Quantity must be greater than zero.")

    settings = get_settings()
    if engine.broker is None:
        engine.broker = PaperBroker(
            initial_capital=settings.paper_trading_initial_capital,
            state_path=default_paper_state_path(),
        )
    if not engine.broker.is_paper:
        return {"status": "blocked", "reason": "PAPER_ONLY_ENDPOINT"}

    quote = await get_live_quote(sym)
    try:
        px, _ = checked_quote(quote, sym, max_age=settings.max_price_staleness_seconds, book=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=502, detail=f"Invalid market data for {sym}") from exc

    result = await engine.broker.place_order(
        ticker=sym,
        direction=payload.direction,
        quantity=payload.quantity,
        order_type="MARKET",
        price=px,
        tag="manual_desk_paper",
    )
    if result.get("status") == "FILLED":
        invalidate_target_portfolio_cache()
    account = await engine.broker.get_account()
    return {"status": result.get("status"), "order": result, "account": account, "quote_ltp": px}


@router.get("/swing/ledger", dependencies=[Depends(require_api_access("read:signals"))])
async def get_swing_ledger():
    """Return the full prospective 15-day CNC paper ledger with aggregate stats."""
    from intelligence.swing_alpha import get_swing_paper_ledger_stats

    return get_swing_paper_ledger_stats()


@router.post("/swing/ledger/{tranche_id}/resolve", dependencies=[Depends(require_api_access("paper_trade"))])
async def resolve_swing_ledger_tranche(tranche_id: str, exit_prices: dict):
    """
    Resolve a specific open tranche with actual exit prices.
    Body: {"SYMBOL1": 1234.50, "SYMBOL2": 2345.00, ...}
    """
    from intelligence.swing_alpha import resolve_swing_paper_tranche

    try:
        tranche = resolve_swing_paper_tranche(tranche_id, exit_prices)
        invalidate_target_portfolio_cache()
        return {"status": "resolved", "tranche": tranche}
    except ValueError as exc:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=str(exc))


class TrainRequest(BaseModel):
    days_back: int = Field(default=60, ge=5, le=3650)
    full_refresh: bool = False
    include_swing: bool = True
    include_pytorch: bool = True
    include_microstructure: bool = False
    include_stress: bool = True
    sync_parquet: bool = True
    epochs: int = Field(default=12, ge=1, le=50)
    refresh_intraday_readiness: bool = False
    training_mode: Literal["standard", "aggressive"] = "standard"
    mode: Optional[Literal["standard", "aggressive"]] = None
    run_paper_cycle: bool = False
    auto_strategy: Literal["swing_cnc", "hybrid", "intraday"] = "swing_cnc"
    target_profit_inr: float = Field(default=1000.0, gt=0.0)
    async_mode: bool = False

    @model_validator(mode="after")
    def _resolve_mode_alias(self) -> "TrainRequest":
        if self.mode is not None:
            self.training_mode = self.mode
        return self


# In-memory store for background training jobs: job_id -> status dict
_TRAIN_JOBS: dict[str, dict] = {}


def _run_training_job(job_id: str, req_dict: dict) -> None:
    """Synchronous wrapper executed in a thread by BackgroundTasks."""
    import asyncio as _aio
    from intelligence.training_pipeline import (
        run_live_paper_trading_step,
        run_live_training_pipeline,
    )

    _TRAIN_JOBS[job_id]["status"] = "running"
    try:
        loop = _aio.new_event_loop()
        training = loop.run_until_complete(
            run_live_training_pipeline(
                days_back=req_dict["days_back"],
                full_refresh=req_dict["full_refresh"],
                include_swing=req_dict["include_swing"],
                include_pytorch=req_dict["include_pytorch"],
                include_microstructure=req_dict.get("include_microstructure", False),
                include_stress=req_dict.get("include_stress", True),
                sync_parquet=req_dict.get("sync_parquet", True),
                epochs=req_dict["epochs"],
                refresh_intraday_readiness=req_dict["refresh_intraday_readiness"],
                training_mode=req_dict.get("training_mode", "standard"),
            )
        )
        paper_cycle = None
        if req_dict["run_paper_cycle"] and training.get("status") == "ok":
            paper_cycle = loop.run_until_complete(
                run_live_paper_trading_step(
                    auto_strategy=req_dict["auto_strategy"],
                    target_profit_inr=req_dict["target_profit_inr"],
                )
            )
        loop.close()
        _TRAIN_JOBS[job_id].update({
            "status": "done" if training.get("status") == "ok" else "error",
            "result": {**training, "paper_cycle": paper_cycle},
        })
    except Exception as exc:
        _TRAIN_JOBS[job_id].update({"status": "error", "error": str(exc)})


@router.post("/train", dependencies=[Depends(require_api_access("paper_trade"))])
async def train_models_live(payload: TrainRequest | None = None, background_tasks: BackgroundTasks = BackgroundTasks()):
    """Refresh live Upstox candles and retrain Swing + PyTorch (+ optional intraday) models.
    Runs synchronously by default; set async_mode=true for background polling via /train/{job_id}."""
    from intelligence.training_pipeline import (
        run_live_paper_trading_step,
        run_live_training_pipeline,
    )

    req = payload or TrainRequest()
    if req.async_mode:
        job_id = str(uuid.uuid4())[:8]
        _TRAIN_JOBS[job_id] = {"status": "queued", "result": None, "error": None}
        if background_tasks is not None:
            background_tasks.add_task(_run_training_job, job_id, req.model_dump())
        else:
            asyncio.create_task(asyncio.to_thread(_run_training_job, job_id, req.model_dump()))
        return {
            "status": "accepted",
            "job_id": job_id,
            "message": "Training started in background. Poll GET /api/v1/bot/train/{job_id} for status.",
            "poll_url": f"/api/v1/bot/train/{job_id}",
        }

    training = await run_live_training_pipeline(
        days_back=req.days_back,
        full_refresh=req.full_refresh,
        include_swing=req.include_swing,
        include_pytorch=req.include_pytorch,
        include_microstructure=req.include_microstructure,
        include_stress=req.include_stress,
        sync_parquet=req.sync_parquet,
        epochs=req.epochs,
        refresh_intraday_readiness=req.refresh_intraday_readiness,
        training_mode=req.training_mode,
    )
    paper_cycle = None
    if req.run_paper_cycle and training.get("status") == "ok":
        paper_cycle = await run_live_paper_trading_step(
            auto_strategy=req.auto_strategy,
            target_profit_inr=req.target_profit_inr,
        )
    return {
        "status": "ok",
        **training,
        "paper_cycle": paper_cycle,
    }


@router.get("/train/{job_id}", dependencies=[Depends(require_api_access("read:signals"))])
async def get_train_job_status(job_id: str):
    """Poll the status of a background training job launched via POST /api/v1/bot/train."""
    from fastapi import HTTPException
    job = _TRAIN_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
    return {"job_id": job_id, **job}


@router.get("/stress-test", dependencies=[Depends(require_api_access("read:signals"))])
async def get_monte_carlo_stress_test():
    """Return latest 10,000-simulation block Monte Carlo drawdown and CVaR stress report."""
    from intelligence.monte_carlo_agent import get_cached_stress_report

    return get_cached_stress_report()


@router.get("/meta-audit", dependencies=[Depends(require_api_access("read:signals"))])
async def get_meta_drift_audit():
    """Return rolling Sharpe/IC drift audit across all active AI models plus backup version history."""
    from intelligence.meta_agent import evaluate_agent_drift, read_version_history

    return {
        "drift_audit": evaluate_agent_drift(),
        "version_history": read_version_history(limit=10),
    }


@router.post("/meta-check", dependencies=[Depends(require_api_access("paper_trade"))])
async def trigger_meta_drift_check(auto_retrain: bool = False):
    """Run MetaAgent drift audit and optionally snapshot & retrain drifted models."""
    from intelligence.meta_agent import run_nightly_meta_check

    return await run_nightly_meta_check(trigger_retrain_if_needed=auto_retrain)


@router.get("/feed-status", dependencies=[Depends(require_api_access("read:signals"))])
async def get_ingestion_feed_status():
    """Return LiveFeed connection state, Redis/FakeRedis backend, FeatureStore buffers, and Kafka queue stats."""
    from datetime import datetime, timezone
    from services.ingestion import live_feed
    from trading.bot_engine import _is_nse_swing_session_open

    return {
        **live_feed.get_status(),
        "market_open_ist": _is_nse_swing_session_open(datetime.now(timezone.utc)),
    }


@router.get("/forward-ledger", dependencies=[Depends(require_api_access("read:signals"))])
async def get_forward_paper_ledger():
    """Return cryptographically SHA-256 timestamped prospective forward paper trading ledger."""
    from trading.forward_ledger import get_forward_ledger_summary

    return get_forward_ledger_summary()


@router.get("/kill-rule", dependencies=[Depends(require_api_access("read:signals"))])
async def get_kill_rule_status():
    """Return automated live-vs-backtest Kill Rule monitor state."""
    perf = engine.get_performance_metrics()
    return perf.get("kill_rule") or {"triggered": False, "status": "MONITORING"}


@router.get("/live-safety", dependencies=[Depends(require_api_access("admin"))])
async def get_live_safety_state():
    """Inspect persisted live safety state without exposing broker credentials."""
    from core.config import get_settings
    from trading.execution_agent import execution_agent
    from trading.live_state import emergency_kill_switch_is_active, get_live_safety_store

    store = get_live_safety_store()
    pending = execution_agent.get_unresolved_executions()
    return {
        "live_trading_enabled": bool(get_settings().live_trading_enabled),
        "emergency_kill_switch_active": bool(
            get_settings().emergency_kill_switch_active or emergency_kill_switch_is_active()
        ),
        "emergency_kill_switch": store.get_kill_switch(),
        "cash_ledger": store.get_cash_ledger(),
        "pending_execution_count": len(pending),
        "pending_execution_ids": [order.get("execution_id") for order in pending],
    }


@router.post("/live-cash-ledger/seed", summary="Seed or manually rebase the durable live cash ledger")
async def seed_live_cash_ledger(
    payload: LiveCashLedgerSeedRequest,
    principal: dict = Depends(require_api_access("admin")),
):
    """Read broker funds and record an operator-confirmed cash baseline; never places orders."""
    from fastapi import HTTPException
    from core.config import get_settings
    from trading.execution_agent import execution_agent
    from trading.live_broker import LiveBroker
    from trading.live_state import LiveStateError, get_live_safety_store

    if not payload.confirmed:
        raise HTTPException(status_code=400, detail="Set confirmed=true after checking the Upstox account funds.")

    try:
        pending = execution_agent.get_unresolved_executions()
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"Cannot verify persisted orders: {exc}")
    if pending:
        raise HTTPException(status_code=409, detail="Resolve all persisted pending orders before seeding or rebasing cash.")

    broker = engine.broker
    if broker is None or bool(getattr(broker, "is_paper", False)):
        broker = LiveBroker(
            api_key=os.environ.get("UPSTOX_API_KEY", ""),
            api_secret=os.environ.get("UPSTOX_API_SECRET", ""),
            redirect_uri=os.environ.get("UPSTOX_REDIRECT_URI", "https://127.0.0.1"),
        )
    try:
        account = await broker.get_account()
        if account.get("status") != "UPSTOX_CONNECTED":
            raise HTTPException(status_code=502, detail=f"Upstox funds could not be verified: {account.get('status')}")
        open_orders = await broker.get_orders()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstox read-only account verification failed: {exc}")

    terminal = {"COMPLETE", "COMPLETED", "FILLED", "TRADED", "REJECTED", "CANCELLED", "CANCELED", "EXPIRED"}
    if any(str(order.get("status") or "").strip().upper().replace(" ", "_") not in terminal for order in open_orders):
        raise HTTPException(status_code=409, detail="Upstox has open orders; resolve them before seeding/rebasing cash.")

    try:
        ledger = get_live_safety_store().set_cash_baseline(
            float(account["cash"]),
            operator=str(principal.get("sub") or "admin"),
            reason=payload.reason,
            rebase=payload.rebase,
        )
    except LiveStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Upstox cash value was invalid: {exc}")

    return {
        "status": "seeded" if not payload.rebase else "rebased",
        "live_trading_enabled": bool(get_settings().live_trading_enabled),
        "ledger": ledger,
        "message": "Cash baseline saved. Live trading remains subject to all readiness and reconciliation gates.",
    }


@router.post("/emergency-kill-switch/reset", summary="Manually reset the persisted emergency kill switch")
async def reset_emergency_kill_switch(
    payload: EmergencyKillSwitchResetRequest,
    principal: dict = Depends(require_api_access("admin")),
):
    from fastapi import HTTPException
    from pathlib import Path
    from core.config import get_settings
    from trading.live_state import get_live_safety_store

    if not payload.confirmed:
        raise HTTPException(status_code=400, detail="Set confirmed=true after reviewing the kill-switch trigger.")
    settings = get_settings()
    configured_active = os.environ.get("EMERGENCY_KILL_SWITCH_ACTIVE", "").strip().lower() in {"1", "true", "yes", "on"}
    env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip().upper() == "EMERGENCY_KILL_SWITCH_ACTIVE":
                    configured_active = configured_active or value.strip().strip("\"'").lower() in {"1", "true", "yes", "on"}
                    break
        except OSError as exc:
            raise HTTPException(status_code=503, detail=f"Could not check configured kill switch: {exc}")
    if configured_active:
        raise HTTPException(status_code=409, detail="EMERGENCY_KILL_SWITCH_ACTIVE is set in the process environment; clear it manually first.")
    try:
        state = get_live_safety_store().set_kill_switch(
            False,
            reason=payload.reason,
            changed_by=str(principal.get("sub") or "admin"),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not persist manual kill-switch reset: {exc}")
    object.__setattr__(settings, "emergency_kill_switch_active", False)
    return {"status": "reset", "emergency_kill_switch": state}


@router.post("/kill-rule/reset", dependencies=[Depends(require_api_access("paper_trade"))])
async def reset_kill_rule_status():
    """Manually reset automated live Kill Rule halt after human review."""
    return engine.risk_manager.reset_kill_rule(operator="api_manual_reset")


@router.get("/champion-challenger", dependencies=[Depends(require_api_access("read:signals"))])
async def get_champion_challenger():
    """Return Champion vs shadow Challenger forward evaluation summary."""
    from intelligence.champion_challenger import get_champion_challenger_status

    return get_champion_challenger_status()


@router.post("/champion-challenger/evaluate", dependencies=[Depends(require_api_access("paper_trade"))])
async def evaluate_champion_challenger(auto_promote: bool = False):
    """Evaluate Challenger promotion against frozen Champion using forward shadow outcomes."""
    from intelligence.champion_challenger import evaluate_challenger_promotion

    return evaluate_challenger_promotion(auto_promote=auto_promote)


@router.get("/events", dependencies=[Depends(require_api_access("read:signals"))])
async def list_replayable_events(event_type: str | None = None, symbol: str | None = None, limit: int = 100):
    """Replay recorded signal, decision, fill, and exit events from the append-only event log."""
    from trading.event_log import replay_events

    return {"events": replay_events(event_type=event_type, symbol=symbol, limit=limit)}


@router.get("/target-portfolio", dependencies=[Depends(require_api_access("read:signals"))])
async def get_daily_target_portfolio(capital: float | None = None):
    """Return target portfolio produced by the decoupled Signal Service (TTL-cached + background refresh)."""
    from core.config import get_settings
    from services.signal_service import generate_daily_target_portfolio

    eff_cap = round(
        float(capital) if (capital is not None and capital > 0) else float(get_settings().paper_trading_initial_capital),
        2,
    )
    held: set[str] = set()
    try:
        if engine.broker is not None:
            pos = await engine.broker.get_positions()
            held = {str(p.get("symbol") or "").upper() for p in pos if p.get("symbol")}
    except Exception:
        pass

    cache_key = (eff_cap, frozenset(held))
    use_cache = "PYTEST_CURRENT_TEST" not in os.environ

    if use_cache:
        hit = _TARGET_PORTFOLIO_CACHE.get(cache_key)
        if hit is not None:
            ts, payload = hit
            if (monotonic() - ts) < _TARGET_PORTFOLIO_TTL_SECONDS:
                return payload
            if cache_key not in _TARGET_PORTFOLIO_REFRESHING:
                _TARGET_PORTFOLIO_REFRESHING.add(cache_key)
                gen_at_start = _TARGET_PORTFOLIO_GEN

                async def _bg_refresh_tp(k: tuple[float, frozenset[str]], cap_v: float, held_v: set[str], gen_v: int) -> None:
                    try:
                        fresh = await asyncio.to_thread(
                            generate_daily_target_portfolio,
                            capital=cap_v,
                            held_symbols=held_v,
                            log_event=False,
                        )
                        if gen_v == _TARGET_PORTFOLIO_GEN:
                            _TARGET_PORTFOLIO_CACHE[k] = (monotonic(), fresh)
                    except Exception:
                        pass
                    finally:
                        _TARGET_PORTFOLIO_REFRESHING.discard(k)

                asyncio.create_task(_bg_refresh_tp(cache_key, eff_cap, set(held), gen_at_start))
            return payload

    async with _TARGET_PORTFOLIO_LOCK:
        if use_cache:
            hit = _TARGET_PORTFOLIO_CACHE.get(cache_key)
            if hit is not None and (monotonic() - hit[0]) < _TARGET_PORTFOLIO_TTL_SECONDS:
                return hit[1]
        gen_at_start = _TARGET_PORTFOLIO_GEN
        fresh = await asyncio.to_thread(
            generate_daily_target_portfolio,
            capital=eff_cap,
            held_symbols=held,
            log_event=False,
        )
        if use_cache and gen_at_start == _TARGET_PORTFOLIO_GEN:
            _TARGET_PORTFOLIO_CACHE[cache_key] = (monotonic(), fresh)
        return fresh
