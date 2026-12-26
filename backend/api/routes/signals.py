"""api/routes/signals.py — Real-time trade signals from Upstox Official NSE data."""
import asyncio
import inspect
import os
from datetime import datetime, time, timezone
from time import monotonic
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query
import httpx
from pydantic import BaseModel, Field

from api.deps import require_api_access
from core.logging_config import get_logger

router = APIRouter()
logger = get_logger("signals")

_SIGNALS_LOCK = asyncio.Lock()
_SIGNALS_CACHE: dict[str, object] = {"ts": 0.0, "payload": None}
_SWING_LOCK = asyncio.Lock()
_SWING_CACHE: dict[float, tuple[float, dict]] = {}
_SIGNALS_TTL_SECONDS = 6.0
_SWING_TTL_SECONDS = 20.0
_BG_DAILY_REFRESH_LOCK = asyncio.Lock()
_BG_DAILY_REFRESH_TS = float("-inf")
_DATA_QUALITY_LOCK = asyncio.Lock()
_DATA_QUALITY_CACHE: dict[str, object] = {"sig": None, "payload": None, "refreshing": False}

from core.config import get_settings
from core.universe import is_nse_equity_session_open
from services.providers.upstox_market_data import equity_symbols
from services.quote_validation import checked_quote

WATCHLIST = equity_symbols()  # Compatibility for existing watchlist readers.


def quote_status(symbol, features):
    if not is_nse_equity_session_open(datetime.now(timezone.utc)):
        return "MARKET CLOSED"
    try:
        checked_quote(dict(symbol=symbol, timestamp=features.get("quote_timestamp"), ltp=features["ltp"]),
                      symbol, max_age=get_settings().max_price_staleness_seconds)
    except (ValueError, TypeError, OverflowError):
        return "STALE OR MISSING QUOTE"
    return "LIVE"


async def _active_paper_capital() -> float:
    """Return active PaperBroker equity (or fallback configured initial capital)."""
    from core.config import get_settings

    fallback = round(float(get_settings().paper_trading_initial_capital), 2)
    try:
        from trading.bot_engine import engine
        from trading.paper_broker import PaperBroker, default_paper_state_path

        broker = getattr(engine, "broker", None)
        if broker is None and "PYTEST_CURRENT_TEST" not in os.environ:
            broker = PaperBroker(
                initial_capital=fallback,
                state_path=default_paper_state_path(),
            )
            engine.broker = broker
        if broker is not None and hasattr(broker, "get_account"):
            acct = await broker.get_account()
            eq = float(acct.get("total_equity") or getattr(broker, "initial_capital", 0.0) or 0.0)
            if eq > 0:
                return round(eq, 2)
    except Exception:
        pass
    return fallback


async def _analyze_symbol(
    symbol: str,
    snapshot: dict | None = None,
    swing_lookup: dict[str, dict] | None = None,
    deep_lookup: dict[str, dict] | None = None,
) -> dict | None:
    """Run the shared technical, ML, and AI-arbiter pipeline."""
    try:
        from services.providers.upstox_market_data import compute_features
        from intelligence.decision_engine import analyze_setup

        features = await compute_features(symbol, interval="30m", snapshot=snapshot)
        status = quote_status(symbol, features)
        decision = analyze_setup(features)
        rsi = features["rsi"]
        sym_u = symbol.upper()
        swing_pred = (swing_lookup or {}).get(sym_u)
        deep_pred = (deep_lookup or {}).get(sym_u)
        swing_net = float(swing_pred.get("predicted_15d_net_pct") or 0.0) if swing_pred else None
        direction = (
            "LONG"
            if (swing_pred and swing_pred.get("direction") == "LONG" and (swing_net or 0.0) > 0.0)
            else decision["candidate_direction"]
            if decision["decision"] == "TRADE"
            else "NO_TRADE"
        )
        if status != "LIVE" or (swing_pred and swing_pred.get("direction") != "LONG"):
            direction = "NO_TRADE"
        conf_pct = round(float(decision["technical_score"]), 1)

        return {
            "id": f"sig_{symbol}",
            "symbol": symbol,
            "direction": direction,
            "candidateDirection": decision["candidate_direction"],
            "decision": "NO_TRADE" if direction == "NO_TRADE" else "TRADE",
            "confidence": conf_pct,
            "timeHorizon": "SWING_CNC",
            "eventType": decision["reason"],
            "verificationStatus": status,
            "quoteTimestamp": features.get("quote_timestamp"),
            "candleTimestamp": features.get("timestamp"),
            "informationType": "UPSTOX" + (" + SWING QUANT" if swing_pred else "") + (" + PYTORCH" if deep_pred else ""),
            "technicalScore": decision["technical_score"],
            "scoreBreakdown": decision["score_breakdown"],
            "deepQuantPrediction": deep_pred,
            "swing15dPrediction": (
                {
                    "predicted_15d_gross_pct": swing_pred.get("predicted_15d_gross_pct"),
                    "predicted_15d_net_pct": swing_pred.get("predicted_15d_net_pct"),
                    "direction": swing_pred.get("direction"),
                    "cooldown_veto": swing_pred.get("cooldown_veto", False),
                }
                if swing_pred
                else None
            ),
            "ltp": round(features["ltp"], 2),
            "rsi": round(rsi, 1),
            "sma20": round(features["sma20"], 2),
            "generatedAt": features.get("quote_timestamp") or features.get("timestamp"),
        }
    except Exception:
        logger.exception("Live signal analysis failed for %s", symbol)
        return None


@router.get("", summary="List live AI trade signals based on RSI/SMA analysis", dependencies=[Depends(require_api_access("read:signals"))])
async def list_signals():
    """Fetches real candles for all watchlist stocks and returns live signals."""
    use_cache = "PYTEST_CURRENT_TEST" not in os.environ
    if use_cache and _SIGNALS_CACHE["payload"] is not None:
        if (monotonic() - float(_SIGNALS_CACHE["ts"])) < _SIGNALS_TTL_SECONDS:
            return _SIGNALS_CACHE["payload"]

    async with _SIGNALS_LOCK:
        if use_cache and _SIGNALS_CACHE["payload"] is not None:
            if (monotonic() - float(_SIGNALS_CACHE["ts"])) < _SIGNALS_TTL_SECONDS:
                return _SIGNALS_CACHE["payload"]
        try:
            swing_lookup: dict[str, dict] = {}
            deep_lookup: dict[str, dict] = {}
            if use_cache:
                try:
                    from intelligence.deep_quant_net import predict_deep_swing_for_universe
                    from intelligence.swing_alpha import score_latest_swing_universe

                    cap = await _active_paper_capital()
                    swing_res, deep_res = await asyncio.gather(
                        asyncio.to_thread(score_latest_swing_universe, capital=cap, paper_scan=not get_settings().live_trading_enabled),
                        asyncio.wait_for(asyncio.to_thread(predict_deep_swing_for_universe), timeout=4.0),
                        return_exceptions=True,
                    )
                    if isinstance(swing_res, dict):
                        swing_lookup = {
                            str(item["symbol"]).upper(): item
                            for item in swing_res.get("all_ranked", [])
                            if item.get("symbol")
                        }
                    if isinstance(deep_res, dict):
                        deep_lookup = deep_res
                except Exception:
                    logger.debug("Swing/DeepQuant enrichment skipped in signals scan")

            from services.providers.upstox_market_data import get_live_quotes_batch
            from trading.bot_engine import engine
            scan_symbols = list(dict.fromkeys([*equity_symbols(), *swing_lookup]))
            if engine.broker is not None:
                try:
                    for pos in await engine.broker.get_positions():
                        sym = str(pos.get("symbol") or "").strip().upper()
                        if sym and sym not in scan_symbols:
                            scan_symbols.append(sym)
                except Exception:
                    logger.warning("Could not include additional held symbols")
            try:
                quotes = await get_live_quotes_batch(scan_symbols)
            except Exception:
                logger.warning("Quotes unavailable, showing dated candle analysis")
                quotes = {}
            slots = asyncio.Semaphore(8)

            async def analyze(sym):
                async with slots:
                    return await _analyze_symbol(sym, quotes.get(sym, {}), swing_lookup, deep_lookup)

            results = await asyncio.gather(*(analyze(sym) for sym in scan_symbols), return_exceptions=True)
            signals = [r for r in results if isinstance(r, dict)]
            signals.sort(key=lambda x: x["confidence"], reverse=True)
            try:
                from intelligence.swing_alpha import get_swing_status

                swing_model = (
                    get_swing_status(paper_scan=not get_settings().live_trading_enabled)
                    if "paper_scan" in inspect.signature(get_swing_status).parameters
                    else get_swing_status()
                )
            except Exception:
                swing_model = {"state": "unavailable", "swing_oos_ready": False}

            payload = {
                "signals": signals,
                "requested": len(scan_symbols),
                "failed": [sym for sym, row in zip(scan_symbols, results) if not isinstance(row, dict)],
                "live_count": sum(row.get("verificationStatus") == "LIVE" for row in signals),
                "swing_model": swing_model,
                "scanned_at": datetime.now().isoformat(),
                "source": "Upstox NSE quotes and candles",
            }
            if use_cache:
                _SIGNALS_CACHE["ts"] = monotonic()
                _SIGNALS_CACHE["payload"] = payload
            return payload
        except Exception:
            logger.exception("Failed to build live signal response")
            return {
                "signals": [],
                "swing_model": {"state": "unavailable", "swing_oos_ready": False},
                "scanned_at": datetime.now().isoformat(),
                "source": "Upstox NSE quotes and candles",
            }


def _overlay_live_quotes_on_swing(
    rows: list[dict],
    quote_map: dict[str, dict],
    capital: float,
    *,
    recalc_qty: bool = False,
) -> bool:
    """Update ranked swing rows or recommendations in-place with real-time Upstox LTP."""
    any_updated = False
    for item in rows:
        sym_u = str(item.get("symbol") or "").upper()
        q = quote_map.get(sym_u)
        if not q or float(q.get("ltp") or 0.0) <= 0.0:
            continue
        ltp = round(float(q["ltp"]), 2)
        ref_close = float(q.get("close") or q.get("open") or item.get("last_close") or 0.0)
        item["live_ltp"] = ltp
        item["last_close"] = ltp
        item["live_change_pct"] = round(((ltp / ref_close) - 1.0) * 100.0, 2) if ref_close > 0 else 0.0
        item["quote_timestamp"] = q.get("timestamp")
        if recalc_qty:
            budget = float(item.get("suggested_budget_inr") or 0.0)
            if budget > 0 and ltp > 0:
                qty = int(budget / ltp)
                if qty == 0 and ltp <= capital * 0.10:
                    qty = 1
                item["suggested_qty"] = qty
        any_updated = True
    return any_updated


@router.get("/swing", summary="Top 15-day CNC delivery swing alpha picks", dependencies=[Depends(require_api_access("read:signals"))])
async def list_swing_signals(capital: Annotated[float | None, Query(gt=0.0, le=100_000_000.0)] = None):
    """Return latest ranked 15-trading-day CNC delivery opportunities overlaid with real-time Upstox quotes."""
    global _BG_DAILY_REFRESH_TS
    from intelligence.swing_alpha import get_swing_status, refresh_daily_cache_from_upstox, score_latest_swing_universe
    from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quotes_batch, get_market_data_token

    effective_capital = round(float(capital), 2) if capital is not None else await _active_paper_capital()
    use_cache = "PYTEST_CURRENT_TEST" not in os.environ
    cached = _SWING_CACHE.get(effective_capital)
    if use_cache and cached is not None and (monotonic() - cached[0]) < _SWING_TTL_SECONDS:
        return cached[1]

    async with _SWING_LOCK:
        cached = _SWING_CACHE.get(effective_capital)
        if use_cache and cached is not None and (monotonic() - cached[0]) < _SWING_TTL_SECONDS:
            return cached[1]

        from core.config import get_settings
        scored = await asyncio.to_thread(score_latest_swing_universe, capital=effective_capital,
                                         paper_scan=not get_settings().live_trading_enabled)
        ranked = [dict(row) for row in (scored.get("all_ranked") or [])]
        recs = [dict(row) for row in (scored.get("recommendations") or [])]
        skipped_cost = [dict(row) for row in (scored.get("skipped_cost_hurdle") or [])]
        skipped_unaff = [dict(row) for row in (scored.get("skipped_unaffordable") or [])]
        skipped_risk = [dict(row) for row in (scored.get("skipped_risk_veto") or [])]
        skipped_liq = [dict(row) for row in (scored.get("skipped_liquidity") or [])]
        live_synced_at: str | None = None

        if use_cache and ranked and get_market_data_token():
            if int(scored.get("stale_days") or 0) > 0 and (monotonic() - _BG_DAILY_REFRESH_TS) > 600.0:
                _BG_DAILY_REFRESH_TS = monotonic()

                async def _bg_daily_sync() -> None:
                    if _BG_DAILY_REFRESH_LOCK.locked():
                        return
                    async with _BG_DAILY_REFRESH_LOCK:
                        try:
                            res = await refresh_daily_cache_from_upstox(days_back=15)
                            if res.get("updated_symbols", 0) > 0:
                                _SWING_CACHE.clear()
                                _SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
                                _DATA_QUALITY_CACHE.update({"sig": None, "payload": None})
                                try:
                                    from api.routes.bot import invalidate_target_portfolio_cache

                                    invalidate_target_portfolio_cache()
                                except Exception:
                                    pass
                        except Exception:
                            pass

                asyncio.create_task(_bg_daily_sync())

            try:
                all_overlay_rows = [*ranked, *recs, *skipped_cost, *skipped_unaff, *skipped_risk, *skipped_liq]
                ranked_syms = list(
                    dict.fromkeys(str(r.get("symbol") or "").upper() for r in all_overlay_rows if r.get("symbol"))
                )
                quote_map = await asyncio.wait_for(get_live_quotes_batch(ranked_syms), timeout=4.0)
                if quote_map:
                    updated_ranked = _overlay_live_quotes_on_swing(ranked, quote_map, effective_capital, recalc_qty=False)
                    _overlay_live_quotes_on_swing(recs, quote_map, effective_capital, recalc_qty=True)
                    _overlay_live_quotes_on_swing(skipped_cost, quote_map, effective_capital, recalc_qty=False)
                    _overlay_live_quotes_on_swing(skipped_unaff, quote_map, effective_capital, recalc_qty=False)
                    _overlay_live_quotes_on_swing(skipped_risk, quote_map, effective_capital, recalc_qty=False)
                    _overlay_live_quotes_on_swing(skipped_liq, quote_map, effective_capital, recalc_qty=False)
                    if updated_ranked:
                        live_synced_at = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
            except Exception:
                pass

        payload = {
            **scored,
            "all_ranked": ranked,
            "recommendations": recs,
            "skipped_cost_hurdle": skipped_cost,
            "skipped_unaffordable": skipped_unaff,
            "skipped_risk_veto": skipped_risk,
            "skipped_liquidity": skipped_liq,
            "data_source": "Upstox Real-Time NSE + Swing Alpha" if live_synced_at else scored.get("data_source"),
            "quotes_synced_at": live_synced_at,
            "universe_symbols": sorted(INSTRUMENT_KEYS.keys()),
            "swing_model": (
                _gs_fn(paper_scan=not get_settings().live_trading_enabled)
                if "paper_scan" in inspect.signature(_gs_fn := get_swing_status).parameters
                else _gs_fn()
            ),
        }
        if use_cache:
            _SWING_CACHE[effective_capital] = (monotonic(), payload)
        return payload


@router.get("/quote/{symbol}", summary="Fetch live Upstox quote and metadata for any registered NSE symbol", dependencies=[Depends(require_api_access("read:signals"))])
async def get_symbol_live_quote(symbol: str):
    """Return live/last-session Upstox market quote, sector, and instrument key for a symbol."""
    from fastapi import HTTPException
    from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quote
    from trading.bot_engine import SYMBOL_SECTORS

    sym = symbol.strip().upper()
    if sym not in INSTRUMENT_KEYS:
        if sym in SYMBOL_SECTORS:
            raise HTTPException(
                status_code=404,
                detail=f"Symbol '{sym}' is not supported for live Upstox quotes (not registered in INSTRUMENT_KEYS).",
            )
        raise HTTPException(status_code=404, detail=f"Unknown NSE symbol: {sym}")

    try:
        quote = await get_live_quote(sym)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstox quote unavailable for {sym}: {exc}")

    return {
        **quote,
        "sector": SYMBOL_SECTORS.get(sym, "OTHER"),
    }


class AskSignalRequest(BaseModel):
    question: str = Field(default="", description="Natural language stock question or ticker query")
    symbol: str | None = Field(default=None, description="Optional explicit NSE/BSE equity symbol")
    exchange: str | None = Field(default=None, description="NSE or BSE")


@router.post("/ask", summary="Ask the multi-model AI for exact entry, stop-loss, target, and verdict", dependencies=[Depends(require_api_access("read:signals"))])
async def ask_signal_post(payload: AskSignalRequest):
    from intelligence.decision_engine import answer_stock_question

    if not payload.question.strip() and not payload.symbol:
        return {
            "status": "prompt_required",
            "message": "Please provide a question or symbol.",
            "examples": [
                {"question": "Should I buy RELIANCE?"},
                {"symbol": "TCS"},
            ],
        }

    capital = await _active_paper_capital()
    try:
        return await asyncio.wait_for(
            answer_stock_question(
                payload.question,
                symbol=payload.symbol,
                exchange=payload.exchange,
                capital=capital,
            ),
            timeout=28.0,
        )
    except asyncio.TimeoutError:
        return {
            "status": "timeout",
            "message": "AI analysis timed out. Please retry — live data may be slow.",
            "query": payload.question,
            "symbol": payload.symbol,
        }


@router.get("/ask", summary="Ask the multi-model AI via query string", dependencies=[Depends(require_api_access("read:signals"))])
async def ask_signal_get(
    q: str = Query(default="", description="Question or ticker, e.g. Should I buy RELIANCE?"),
    symbol: str | None = Query(default=None),
    exchange: str | None = Query(default=None),
):
    from intelligence.decision_engine import answer_stock_question

    # Return a helpful prompt if no query provided — avoids hanging on live-news fetch
    if not q.strip() and not symbol:
        return {
            "status": "prompt_required",
            "message": "Please provide a question or symbol. Example: ?q=Should+I+buy+RELIANCE or ?symbol=INFY",
            "examples": ["?q=Should I buy RELIANCE?", "?symbol=TCS", "?q=HDFC outlook"],
        }

    capital = await _active_paper_capital()
    try:
        return await asyncio.wait_for(
            answer_stock_question(q, symbol=symbol, exchange=exchange, capital=capital),
            timeout=28.0,
        )
    except asyncio.TimeoutError:
        return {
            "status": "timeout",
            "message": "AI analysis timed out. Please retry — live data may be slow.",
            "query": q,
            "symbol": symbol,
        }


@router.get("/deep-quant", summary="PyTorch TemporalAlphaPatchNet predictions and 90% Conformal Uncertainty bands", dependencies=[Depends(require_api_access("read:signals"))])
async def get_deep_quant_signals():
    from intelligence.deep_quant_net import get_deep_quant_status, predict_deep_swing_for_universe

    status = get_deep_quant_status()
    if status.get("state") == "not_trained":
        return {
            "status": status,
            "ranked_predictions": [],
            "message": "PyTorch model not yet trained. Run POST /api/v1/bot/train first.",
        }

    try:
        preds = await asyncio.wait_for(
            asyncio.to_thread(predict_deep_swing_for_universe),
            timeout=25.0,
        )
    except asyncio.TimeoutError:
        return {
            "status": status,
            "ranked_predictions": [],
            "message": "Deep quant inference timed out (PyTorch model loading). Retry in a few seconds — results are cached after first run.",
        }
    except Exception as exc:
        logger.exception("Deep quant inference failed")
        return {
            "status": status,
            "ranked_predictions": [],
            "message": f"Deep quant error: {exc}",
        }

    ranked = sorted(preds.values(), key=lambda x: x["deep_pred_15d_pct"], reverse=True)
    return {
        "status": status,
        "ranked_predictions": ranked,
    }


@router.get("/market-regime", summary="Live India VIX and NIFTY Option Chain Regime Telemetry", dependencies=[Depends(require_api_access("read:signals"))])
async def get_market_regime():
    """Return live India VIX, NIFTY PCR, Max Pain, and ATM OI buildup from Upstox V2."""
    from intelligence.options_regime_agent import fetch_live_options_regime

    return await fetch_live_options_regime()


@router.get("/backtest-report", summary="Download or inspect HTML Multi-Agent Backtest & Stress Tear-Sheet", dependencies=[Depends(require_api_access("read:signals"))])
async def get_backtest_html_report():
    """Generate and serve self-contained HTML performance report across all AI phases."""
    from fastapi.responses import HTMLResponse
    from backtesting.metrics import generate_backtest_html_report

    html = generate_backtest_html_report()
    return HTMLResponse(content=html, status_code=200)


@router.get("/factors/{symbol}", summary="Inspect real Indian Fundamentals, Earnings Blackout, NSE Delivery %, F&O & Pledge Risk", dependencies=[Depends(require_api_access("read:signals"))])
async def get_symbol_indian_factors(symbol: str, refresh: bool = False):
    """Return cached or freshly fetched Indian equity quality, calendar, NSE delivery, F&O, FII/DII, and governance risk filters."""
    from intelligence.indian_factors import get_symbol_factor_profile

    return await asyncio.to_thread(get_symbol_factor_profile, symbol.strip().upper(), allow_network=refresh)


async def _compute_data_quality_audit(cache_path) -> dict:
    import json
    from services.parquet_store import audit_ohlcv_quality

    cached = await asyncio.to_thread(lambda: json.loads(cache_path.read_text(encoding="utf-8")))
    return await asyncio.to_thread(audit_ohlcv_quality, cached)


@router.get("/data-quality", summary="Run OHLCV data-quality audit (splits/bonuses, stale candles, session gaps)", dependencies=[Depends(require_api_access("read:signals"))])
async def get_data_quality_audit():
    """Audit cached daily NSE OHLCV history (cached by file mtime + background refresh)."""
    from intelligence.swing_alpha import DAILY_CACHE_PATH

    if not DAILY_CACHE_PATH.is_file():
        return {"passed": False, "reason": "daily_cache_missing"}

    st = DAILY_CACHE_PATH.stat()
    sig = (str(DAILY_CACHE_PATH), st.st_mtime_ns, st.st_size)
    use_cache = "PYTEST_CURRENT_TEST" not in os.environ

    if use_cache:
        cached_payload = _DATA_QUALITY_CACHE.get("payload")
        if cached_payload is not None and _DATA_QUALITY_CACHE.get("sig") == sig:
            return cached_payload
        if cached_payload is not None and not _DATA_QUALITY_CACHE.get("refreshing"):
            _DATA_QUALITY_CACHE["refreshing"] = True

            async def _bg_refresh_dq(target_sig: tuple) -> None:
                try:
                    fresh = await _compute_data_quality_audit(DAILY_CACHE_PATH)
                    _DATA_QUALITY_CACHE["sig"] = target_sig
                    _DATA_QUALITY_CACHE["payload"] = fresh
                except Exception:
                    logger.exception("Background data-quality audit refresh failed")
                finally:
                    _DATA_QUALITY_CACHE["refreshing"] = False

            asyncio.create_task(_bg_refresh_dq(sig))
            return cached_payload

    async with _DATA_QUALITY_LOCK:
        if use_cache and _DATA_QUALITY_CACHE.get("payload") is not None and _DATA_QUALITY_CACHE.get("sig") == sig:
            return _DATA_QUALITY_CACHE["payload"]
        fresh = await _compute_data_quality_audit(DAILY_CACHE_PATH)
        if use_cache:
            _DATA_QUALITY_CACHE["sig"] = sig
            _DATA_QUALITY_CACHE["payload"] = fresh
        return fresh


@router.get("/{thesis_id}", summary="Get trade thesis detail", dependencies=[Depends(require_api_access("read:signals"))])
async def get_thesis(thesis_id: str):
    """Return full journal thesis matches plus live multi-model AI thesis if thesis_id maps to an NSE ticker."""
    from fastapi import HTTPException
    from intelligence.decision_engine import answer_stock_question
    from services.providers.upstox_market_data import INSTRUMENT_KEYS
    from trading.bot_engine import engine

    tid = thesis_id.strip()
    tid_upper = tid.upper()
    sym_candidate = tid_upper[4:] if tid_upper.startswith("SIG_") else tid_upper

    journal_matches = [
        entry
        for entry in getattr(engine, "trade_journal", [])
        if str(entry.get("id", "")).strip().lower() == tid.lower()
        or str(entry.get("order_id", "")).strip().lower() == tid.lower()
        or str(entry.get("symbol", "")).strip().upper() == sym_candidate
    ]

    if sym_candidate in INSTRUMENT_KEYS:
        capital = await _active_paper_capital()
        try:
            analysis = await asyncio.wait_for(
                answer_stock_question(
                    f"Detailed live thesis for {sym_candidate}",
                    symbol=sym_candidate,
                    capital=capital,
                ),
                timeout=25.0,
            )
            return {
                "thesis_id": thesis_id,
                "status": "ok",
                "symbol": sym_candidate,
                "analysis": analysis,
                "journal_entries": journal_matches[:10],
            }
        except asyncio.TimeoutError:
            return {
                "thesis_id": thesis_id,
                "status": "partial",
                "symbol": sym_candidate,
                "message": "Live thesis generation timed out; returning cached journal records.",
                "journal_entries": journal_matches[:10],
            }

    if journal_matches:
        return {
            "thesis_id": thesis_id,
            "status": "ok",
            "symbol": journal_matches[0].get("symbol"),
            "journal_entries": journal_matches[:10],
        }

    raise HTTPException(status_code=404, detail=f"Trade thesis or NSE symbol '{thesis_id}' not found.")
