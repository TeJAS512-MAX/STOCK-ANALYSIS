"""api/routes/signals.py — Real-time trade signals from Upstox Official NSE data."""
import asyncio
import os
from datetime import datetime, time
from time import monotonic
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Query
import httpx
from pydantic import BaseModel, Field

from api.deps import require_api_access
from core.logging_config import get_logger
from intelligence.stock_direction import get_candidate_status

router = APIRouter()
logger = get_logger("signals")

_SIGNALS_LOCK = asyncio.Lock()
_SIGNALS_CACHE: dict[str, object] = {"ts": 0.0, "payload": None}
_SWING_LOCK = asyncio.Lock()
_SWING_CACHE: dict[float, tuple[float, dict]] = {}
_SIGNALS_TTL_SECONDS = 5.0
_SWING_TTL_SECONDS = 8.0
_BG_DAILY_REFRESH_LOCK = asyncio.Lock()
_BG_DAILY_REFRESH_TS = 0.0

# Instruments the AI watches — must match upstox_market_data.INSTRUMENT_KEYS
WATCHLIST = ['RELIANCE', 'INFY', 'TCS', 'SBIN', 'ETERNAL', 'ITC', 'ICICIBANK', 'WIPRO']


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
    market_candles: list[dict] | None = None,
    swing_lookup: dict[str, dict] | None = None,
    deep_lookup: dict[str, dict] | None = None,
) -> dict | None:
    """Run the shared technical, ML, and AI-arbiter pipeline."""
    try:
        from services.providers.upstox_market_data import compute_features, get_candles
        from intelligence.decision_engine import analyze_setup
        from intelligence.stock_direction import (
            MODEL_PATH,
            candidate_supports_symbol,
            predict_next_session,
        )

        features = await compute_features(symbol, interval="30m")
        decision = analyze_setup(features)
        rsi = features["rsi"]
        next_session_prediction = None
        prediction_status = "model_not_trained"
        if MODEL_PATH.is_file():
            prediction_status = "symbol_not_qualified"
            try:
                if candidate_supports_symbol(symbol):
                    prediction_status = "unavailable"
                    daily_candles = await get_candles(symbol, interval="1D", days_back=90)
                    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
                    if (
                        daily_candles
                        and datetime.fromisoformat(daily_candles[-1]["timestamp"]).date() == now_ist.date()
                        and now_ist.time() < time(15, 30)
                    ):
                        daily_candles = daily_candles[:-1]
                    next_session_prediction = predict_next_session(
                        symbol,
                        daily_candles,
                        market_candles=market_candles,
                    )
                    prediction_status = "available"
            except (ValueError, httpx.HTTPError, OSError, KeyError):
                logger.exception("Next-session prediction unavailable for %s", symbol)
            except Exception:
                logger.exception("Unexpected next-session prediction failure for %s", symbol)

        ml_raw_prob = None
        ml_threshold = None
        ml_models_count = 0
        try:
            import pandas as _pd
            from intelligence.ml_filter import ml_filter

            if ml_filter.is_loaded and isinstance(features, dict) and "ltp" in features:
                ml_models_count = len(ml_filter.models)
                ml_threshold = round(float(ml_filter.approval_threshold), 4)
                probs = ml_filter.predict_batch(_pd.DataFrame([features]))
                if len(probs):
                    ml_raw_prob = round(float(probs[0]), 4)
        except Exception:
            pass

        sym_u = symbol.upper()
        swing_pred = (swing_lookup or {}).get(sym_u)
        deep_pred = (deep_lookup or {}).get(sym_u)
        effective_prob = decision.get("ml_probability")
        if effective_prob is None:
            effective_prob = ml_raw_prob

        return {
            "id": f"sig_{symbol}",
            "symbol": symbol,
            "direction": (
                decision["candidate_direction"]
                if decision["decision"] == "TRADE"
                else "NO_TRADE"
            ),
            "candidateDirection": decision["candidate_direction"],
            "decision": decision["decision"],
            "confidence": round((effective_prob or 0.0) * 100),
            "timeHorizon": "INTRADAY",
            "eventType": decision["reason"],
            "verificationStatus": "AI FILTERED",
            "informationType": (
                f"LIVE DATA + {ml_models_count}-MODEL ML + PYTORCH"
                if (ml_models_count and deep_pred)
                else "LIVE DATA + ML"
            ),
            "technicalScore": decision["technical_score"],
            "mlProbability": decision["ml_probability"],
            "mlRawProbability": ml_raw_prob,
            "mlThreshold": ml_threshold,
            "scoreBreakdown": decision["score_breakdown"],
            "nextSessionPrediction": next_session_prediction,
            "nextSessionPredictionStatus": prediction_status,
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
            "generatedAt": datetime.now().strftime("%H:%M:%S"),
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
            try:
                direction_model = get_candidate_status()
            except Exception:
                logger.exception("Failed to load next-session model evaluation status")
                direction_model = {"state": "unavailable"}

            market_candles = None
            if (
                direction_model.get("state") == "qualified_research"
                and direction_model.get("requires_market_context", False)
            ):
                try:
                    from services.providers.upstox_market_data import get_daily_history_v3

                    market_candles = await get_daily_history_v3("NIFTY50", days_back=90)
                except Exception:
                    logger.exception("NIFTY50 market context is unavailable for predictions")

            swing_lookup: dict[str, dict] = {}
            deep_lookup: dict[str, dict] = {}
            if use_cache:
                try:
                    from intelligence.deep_quant_net import predict_deep_swing_for_universe
                    from intelligence.swing_alpha import score_latest_swing_universe

                    cap = await _active_paper_capital()
                    swing_res, deep_res = await asyncio.gather(
                        asyncio.to_thread(score_latest_swing_universe, capital=cap),
                        asyncio.to_thread(predict_deep_swing_for_universe),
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

            scan_symbols = list(WATCHLIST)
            if use_cache:
                dynamic_syms: list[str] = []
                try:
                    from trading.bot_engine import engine as _eng_sig
                    if _eng_sig.broker is not None:
                        held = await _eng_sig.broker.get_positions()
                        for pos in held:
                            s = str(pos.get("symbol") or "").strip().upper()
                            if s:
                                dynamic_syms.append(s)
                except Exception:
                    pass
                for item in sorted(swing_lookup.values(), key=lambda x: int(x.get("rank") or 999))[:4]:
                    s = str(item.get("symbol") or "").strip().upper()
                    if s:
                        dynamic_syms.append(s)
                seen_sym = set(scan_symbols)
                for s in dynamic_syms:
                    if s not in seen_sym:
                        seen_sym.add(s)
                        scan_symbols.append(s)
                    if len(scan_symbols) >= 14:
                        break

            tasks = [
                _analyze_symbol(
                    sym,
                    market_candles=market_candles,
                    swing_lookup=swing_lookup,
                    deep_lookup=deep_lookup,
                )
                if (swing_lookup or deep_lookup)
                else (
                    _analyze_symbol(sym, market_candles)
                    if market_candles is not None
                    else _analyze_symbol(sym)
                )
                for sym in scan_symbols
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            signals = [r for r in results if isinstance(r, dict)]
            signals.sort(key=lambda x: x["confidence"], reverse=True)
            try:
                from intelligence.swing_alpha import get_swing_status

                swing_model = get_swing_status()
            except Exception:
                swing_model = {"state": "unavailable", "swing_oos_ready": False}

            payload = {
                "signals": signals,
                "direction_model": direction_model,
                "swing_model": swing_model,
                "scanned_at": datetime.now().isoformat(),
                "source": "Upstox Official API (Real-time NSE)",
            }
            if use_cache:
                _SIGNALS_CACHE["ts"] = monotonic()
                _SIGNALS_CACHE["payload"] = payload
            return payload
        except Exception:
            logger.exception("Failed to build live signal response")
            return {
                "signals": [],
                "direction_model": {"state": "unavailable"},
                "swing_model": {"state": "unavailable", "swing_oos_ready": False},
                "scanned_at": datetime.now().isoformat(),
                "source": "Upstox Official API (Real-time NSE)",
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
async def list_swing_signals():
    """Return latest ranked 15-trading-day CNC delivery opportunities overlaid with real-time Upstox quotes."""
    global _BG_DAILY_REFRESH_TS
    from intelligence.swing_alpha import get_swing_status, refresh_daily_cache_from_upstox, score_latest_swing_universe
    from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quotes_batch, get_market_data_token

    capital = await _active_paper_capital()
    use_cache = "PYTEST_CURRENT_TEST" not in os.environ
    cached = _SWING_CACHE.get(capital)
    if use_cache and cached is not None and (monotonic() - cached[0]) < _SWING_TTL_SECONDS:
        return cached[1]

    async with _SWING_LOCK:
        cached = _SWING_CACHE.get(capital)
        if use_cache and cached is not None and (monotonic() - cached[0]) < _SWING_TTL_SECONDS:
            return cached[1]

        scored = await asyncio.to_thread(score_latest_swing_universe, capital=capital)
        ranked = [dict(row) for row in (scored.get("all_ranked") or [])]
        recs = [dict(row) for row in (scored.get("recommendations") or [])]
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
                        except Exception:
                            pass

                asyncio.create_task(_bg_daily_sync())

            try:
                ranked_syms = [str(r.get("symbol") or "").upper() for r in ranked if r.get("symbol")]
                quote_map = await asyncio.wait_for(get_live_quotes_batch(ranked_syms), timeout=4.0)
                if quote_map:
                    updated_ranked = _overlay_live_quotes_on_swing(ranked, quote_map, capital, recalc_qty=False)
                    _overlay_live_quotes_on_swing(recs, quote_map, capital, recalc_qty=True)
                    if updated_ranked:
                        live_synced_at = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
            except Exception:
                pass

        payload = {
            **scored,
            "all_ranked": ranked,
            "recommendations": recs,
            "data_source": "Upstox Real-Time NSE + Swing Alpha" if live_synced_at else scored.get("data_source"),
            "quotes_synced_at": live_synced_at,
            "universe_symbols": sorted(INSTRUMENT_KEYS.keys()),
            "swing_model": get_swing_status(),
        }
        if use_cache:
            _SWING_CACHE[capital] = (monotonic(), payload)
        return payload


@router.get("/quote/{symbol}", summary="Fetch live Upstox quote and metadata for any registered NSE symbol", dependencies=[Depends(require_api_access("read:signals"))])
async def get_symbol_live_quote(symbol: str):
    """Return live/last-session Upstox market quote, sector, and instrument key for a symbol."""
    from fastapi import HTTPException
    from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quote
    from trading.bot_engine import SYMBOL_SECTORS

    sym = symbol.strip().upper()
    if sym not in INSTRUMENT_KEYS:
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
