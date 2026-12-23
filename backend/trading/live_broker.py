"""
trading/live_broker.py — Live Broker implementation for NSE.

Implements a Hybrid BrokerProvider:
- REAL LIVE TRADING (Execution & Portfolio) via Upstox Developer API.
- LIVE MARKET DATA (Quotes/Analysis) via Zerodha Kite Connect.
WARNING: THIS MODULE PLACES ACTUAL ORDERS ON THE STOCK EXCHANGE.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from datetime import datetime, timezone
import threading
from typing import Any, Dict, List, Optional
import os

import httpx
try:
    from kiteconnect import KiteConnect
except ImportError:
    KiteConnect = None

from core.config import get_settings
from core.logging_config import audit, get_logger
from services.interfaces import BrokerProvider
from trading.live_state import emergency_kill_switch_is_active, get_live_safety_store

logger = get_logger(__name__)
settings = get_settings()
_TOKEN_ALERTS: set[tuple[str, str]] = set()
_TOKEN_ALERT_LOCK = threading.Lock()


def _token_expiry_status(token: str | None) -> Dict[str, Any]:
    """Decode JWT exp without treating token contents as trusted identity data."""
    raw = str(token or "").strip()
    if not raw:
        return {"present": False, "expired": True, "expires_at": None, "remaining_seconds": None}
    parts = raw.split(".")
    if len(parts) != 3:
        return {"present": True, "expired": False, "expires_at": None, "remaining_seconds": None}
    try:
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        exp = payload.get("exp")
        if exp is None:
            return {"present": True, "expired": False, "expires_at": None, "remaining_seconds": None}
        expiry = datetime.fromtimestamp(float(exp), tz=timezone.utc)
        remaining = (expiry - datetime.now(timezone.utc)).total_seconds()
        return {
            "present": True,
            "expired": remaining <= 0,
            "expires_at": expiry.isoformat(),
            "remaining_seconds": remaining,
        }
    except (ValueError, TypeError, OverflowError, json.JSONDecodeError):
        return {"present": True, "expired": False, "expires_at": None, "remaining_seconds": None}


def _emit_token_alert(token: str, category: str, message: str, *, level: int) -> None:
    """Log one actionable alert per token/category without logging the credential."""
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    key = (fingerprint, category)
    with _TOKEN_ALERT_LOCK:
        if key in _TOKEN_ALERTS:
            return
        _TOKEN_ALERTS.add(key)
    logger.log(level, message)
    audit("UPSTOX_TOKEN_EXPIRY_ALERT", category=category, token_fingerprint=fingerprint, message=message)
    try:
        from trading.bot_engine import engine

        engine.add_log("ERROR" if level >= 40 else "WARN", message)
    except Exception:
        pass

class LiveBroker(BrokerProvider):
    """
    Real broker integration for NSE.
    Executes live market and limit orders directly via Upstox.
    Uses Zerodha Kite Connect to fetch live pricing for analysis.
    """

    def __init__(self, api_key: str, api_secret: str, redirect_uri: str) -> None:
        # Upstox Initialization
        self.api_key = api_key
        upstox_access = os.getenv("UPSTOX_ACCESS_TOKEN")
        self._upstox_access_token = upstox_access
        if upstox_access:
            logger.warning("LIVE BROKER INITIALIZED [UPSTOX REST]. TRADES WILL USE REAL CAPITAL.")
        else:
            logger.error("MISSING UPSTOX_ACCESS_TOKEN in .env. Execution will fail.")
            
        # Zerodha KiteConnect Initialization for Data
        kite_api = os.getenv("KITE_API_KEY")
        kite_access = os.getenv("KITE_ACCESS_TOKEN")
        if KiteConnect is None:
            logger.error("kiteconnect package is not installed.")
            self.kite = None
        elif not kite_api or not kite_access:
            logger.error("MISSING KITE_API_KEY or KITE_ACCESS_TOKEN in .env. Live Data will fail.")
            self.kite = None
        else:
            self.kite = KiteConnect(api_key=kite_api)
            self.kite.set_access_token(kite_access)
            logger.info("ZERODHA KITE CONNECT INITIALIZED [LIVE DATA].")

        self._is_paper = False

    @property
    def is_paper(self) -> bool:
        return self._is_paper

    @property
    def provider_name(self) -> str:
        return "Hybrid_UpstoxTrade_ZerodhaData"

    def _rest_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._upstox_access_token or ''}",
            "Accept": "application/json",
        }

    def get_access_token_status(self) -> Dict[str, Any]:
        """Return expiry metadata and emit near-expiry/unknown-expiry alerts."""
        token = self._upstox_access_token or ""
        status = _token_expiry_status(token)
        remaining = status.get("remaining_seconds")
        if not status["present"]:
            _emit_token_alert(token or "missing", "missing", "Upstox access token is missing; live orders are blocked.", level=40)
        elif status["expired"]:
            _emit_token_alert(token, "expired", "Upstox access token is expired; live orders are blocked until refreshed.", level=40)
        elif remaining is None:
            _emit_token_alert(
                token,
                "expiry_unknown",
                "Upstox access token expiry could not be decoded; verify it in the token status panel.",
                level=30,
            )
        elif remaining <= 15 * 60:
            _emit_token_alert(
                token,
                "expiring_soon",
                "Upstox access token expires within 15 minutes; new live orders are blocked to avoid an ambiguous submit.",
                level=40,
            )
        elif remaining <= 24 * 60 * 60:
            _emit_token_alert(
                token,
                "expiring_24h",
                "Upstox access token expires within 24 hours; refresh it before the next live session.",
                level=30,
            )
        return status

    @staticmethod
    def _order_field(record: Any, name: str, default: Any = None) -> Any:
        if isinstance(record, dict):
            return record.get(name, default)
        return getattr(record, name, default)

    @classmethod
    def _latest_order_record(cls, data: Any) -> Dict[str, Any]:
        """Normalize Upstox order-details responses returned as object or list."""
        if isinstance(data, dict):
            return data
        if not isinstance(data, list):
            return {}
        records = [item for item in data if isinstance(item, dict) or item is not None]
        if not records:
            return {}

        def order_key(item_and_index: tuple[Any, int]) -> tuple[int, float, int]:
            item, index = item_and_index
            raw = next(
                (
                    cls._order_field(item, key)
                    for key in ("exchange_timestamp", "order_timestamp", "updated_at", "timestamp")
                    if cls._order_field(item, key)
                ),
                None,
            )
            if isinstance(raw, datetime):
                parsed = raw
            else:
                try:
                    parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else None
                except (TypeError, ValueError):
                    parsed = None
            if parsed is not None:
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return (1, parsed.timestamp(), index)
            # If the broker omits timestamps, use the final record in its
            # response; Upstox appends later order-state records to the list.
            return (0, 0.0, index)

        latest = max(enumerate(records), key=lambda indexed: order_key((indexed[1], indexed[0])))[1]
        return latest if isinstance(latest, dict) else {
            key: cls._order_field(latest, key)
            for key in ("order_id", "status", "filled_quantity", "average_price", "pending_quantity", "status_message")
        }

    async def get_account(self) -> Dict[str, Any]:
        """Fetch live account margins and balances from Upstox."""
        if not self._upstox_access_token:
            return {
                "cash": 0.0,
                "total_equity": 0.0,
                "currency": "INR",
                "is_paper": False,
                "status": "ERROR: MISSING_UPSTOX_ACCESS_TOKEN",
            }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.upstox.com/v2/user/get-funds-and-margin",
                    headers=self._rest_headers(),
                )
                resp.raise_for_status()
                payload = resp.json()
                if str(payload.get("status", "success")).lower() != "success":
                    raise RuntimeError(f"Upstox funds response status: {payload.get('status')}")
                equity = payload.get("data", {}).get("equity", {})
            return {
                "cash": equity.get('available_margin', 0.0),
                "total_equity": equity.get('net_margin', 0.0),
                "currency": "INR",
                "is_paper": False,
                "status": "UPSTOX_CONNECTED"
            }
        except Exception as e:
            logger.error(f"Failed to fetch Upstox account: {e}")
            return {
                "cash": 0.0,
                "total_equity": 0.0,
                "currency": "INR",
                "is_paper": False,
                "status": f"ERROR: {str(e)}"
            }

    async def get_positions(self) -> List[Dict[str, Any]]:
        """Fetch real open positions from Upstox."""
        if not self._upstox_access_token:
            raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN; positions cannot be verified")
        positions = []
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                "https://api.upstox.com/v2/portfolio/short-term-positions",
                headers=self._rest_headers(),
            )
            resp.raise_for_status()
            payload = resp.json()
            if str(payload.get("status", "success")).lower() != "success":
                raise RuntimeError(f"Upstox positions response status: {payload.get('status')}")
            raw_positions = payload.get("data", []) or []

        for pos in raw_positions:
            get_f = pos.get if isinstance(pos, dict) else (lambda k, d=None: getattr(pos, k, d))
            avg_p = float(get_f("average_price", 0.0) or 0.0)
            qty = float(get_f("quantity", 0) or 0)
            pnl = float(get_f("pnl", 0.0) or 0.0)
            denom = abs(avg_p * qty)
            tsym = get_f("tradingsymbol", get_f("trading_symbol", ""))
            positions.append({
                "ticker": get_f("instrument_token", tsym),
                "symbol": tsym,
                "quantity": qty,
                "avg_price": avg_p,
                "current_price": float(get_f("last_price", 0.0) or 0.0),
                "pnl": pnl,
                "pnl_pct": (pnl / denom) * 100 if denom > 0 else 0.0,
                "side": "LONG" if qty > 0 else ("SHORT" if qty < 0 else "FLAT")
            })
        return positions

    async def get_holdings(self) -> List[Dict[str, Any]]:
        """Fetch long-term equity holdings; failures are not treated as empty."""
        if not self._upstox_access_token:
            raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN; holdings cannot be verified")
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                "https://api.upstox.com/v2/portfolio/long-term-holdings",
                headers=self._rest_headers(),
            )
            resp.raise_for_status()
            payload = resp.json()
            if str(payload.get("status", "success")).lower() != "success":
                raise RuntimeError(f"Upstox holdings response status: {payload.get('status')}")
            raw_holdings = payload.get("data", []) or []

        holdings: List[Dict[str, Any]] = []
        for holding in raw_holdings:
            get_f = holding.get if isinstance(holding, dict) else (lambda k, d=None: getattr(holding, k, d))
            symbol = get_f("tradingsymbol", get_f("trading_symbol", ""))
            quantity = float(get_f("quantity", get_f("quantity_available", 0)) or 0)
            holdings.append({
                "symbol": str(symbol or "").upper(),
                "ticker": get_f("instrument_token", symbol),
                "quantity": quantity,
                "avg_price": float(get_f("average_price", 0.0) or 0.0),
                "current_price": float(get_f("last_price", 0.0) or 0.0),
                "side": "LONG" if quantity > 0 else ("SHORT" if quantity < 0 else "FLAT"),
            })
        return holdings

    async def get_quote(self, ticker: str) -> Dict[str, Any]:
        """Fetch live tick data via Kite Connect or Upstox official quote API."""
        if self.kite:
            try:
                symbol_clean = ticker.split("|")[-1] if "|" in ticker else ticker
                instrument = f"NSE:{symbol_clean}" if not symbol_clean.startswith("NSE:") else symbol_clean
                quote_data = await asyncio.to_thread(self.kite.quote, instrument)
                data = quote_data.get(instrument, {})
                last_price = float(data.get("last_price", 0.0) or 0.0)
                if last_price > 0:
                    return {
                        "ticker": ticker,
                        "last_price": last_price,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "is_paper": False,
                    }
            except Exception as e:
                logger.error(f"Failed to fetch live quote from Zerodha for {ticker}: {e}")

        try:
            from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_live_quote

            symbol = next(
                (sym for sym, key in INSTRUMENT_KEYS.items() if key == ticker or sym == ticker),
                ticker.split("|")[-1],
            )
            upstox_quote = await get_live_quote(symbol)
            ltp = float(upstox_quote.get("ltp", 0.0) or 0.0)
            return {
                "ticker": ticker,
                "last_price": ltp,
                "timestamp": upstox_quote.get("timestamp", datetime.now(timezone.utc).isoformat()),
                "is_paper": False,
            }
        except Exception as e:
            logger.error(f"Failed to fetch live quote from Upstox for {ticker}: {e}")
            return {
                "ticker": ticker,
                "last_price": 0.0,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "is_paper": False,
            }

    async def place_order(
        self,
        ticker: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        tag: Optional[str] = None,
        product: str = "D",
    ) -> Dict[str, Any]:
        """
        Places a real order on the exchange using Upstox after fail-closed safety checks.
        """
        live_settings = get_settings()
        if not live_settings.live_trading_enabled:
            logger.error("LIVE_TRADING_ENABLED=false. Real order blocked by LiveBroker gate.")
            return {"status": "REJECTED", "reason": "LIVE_TRADING_DISABLED", "is_paper": False}
        if live_settings.emergency_kill_switch_active or settings.emergency_kill_switch_active:
            logger.error("KILL SWITCH ACTIVE. Order blocked.")
            return {"status": "REJECTED", "reason": "KILL_SWITCH", "is_paper": False}
        if emergency_kill_switch_is_active():
            logger.error("PERSISTED KILL SWITCH ACTIVE. Order blocked.")
            return {"status": "REJECTED", "reason": "KILL_SWITCH", "is_paper": False}
        token_status = self.get_access_token_status()
        if not self._upstox_access_token:
            logger.error("Upstox access token missing.")
            return {"status": "REJECTED", "reason": "BROKER_NOT_INITIALIZED", "is_paper": False}
        if token_status.get("expired"):
            return {"status": "REJECTED", "reason": "UPSTOX_ACCESS_TOKEN_EXPIRED", "is_paper": False}
        if token_status.get("remaining_seconds") is not None and token_status["remaining_seconds"] <= 15 * 60:
            return {"status": "REJECTED", "reason": "UPSTOX_ACCESS_TOKEN_EXPIRING_SOON", "is_paper": False}
        try:
            cash_ledger = get_live_safety_store().get_cash_ledger()
        except Exception as exc:
            logger.critical("Live order blocked because durable cash ledger state is unreadable: %s", exc)
            return {"status": "REJECTED", "reason": "LIVE_CASH_LEDGER_UNAVAILABLE", "is_paper": False}
        if not cash_ledger.get("initialized"):
            logger.error("Live order blocked because cash ledger has not been seeded from broker funds.")
            return {"status": "REJECTED", "reason": "LIVE_CASH_LEDGER_NOT_INITIALIZED", "is_paper": False}

        # Reject malformed orders instead of silently coercing them into sells or limits.
        import math

        if direction not in {"BUY", "SELL"} or order_type not in {"MARKET", "LIMIT"}:
            return {"status": "REJECTED", "reason": "INVALID_ORDER_SIDE_OR_TYPE", "is_paper": False}
        try:
            valid_quantity = not isinstance(quantity, bool) and math.isfinite(quantity) and quantity > 0 and int(quantity) == quantity
            valid_price = order_type != "LIMIT" or (not isinstance(price, bool) and price is not None and math.isfinite(price) and price > 0)
        except (TypeError, ValueError, OverflowError):
            valid_quantity = valid_price = False
        if not valid_quantity or not valid_price:
            return {"status": "REJECTED", "reason": "INVALID_ORDER_QUANTITY_OR_PRICE", "is_paper": False}

        # Resolve bare equity symbols at the broker boundary, preserving symbols
        # in upstream strategy and execution records.
        from services.providers.upstox_market_data import INSTRUMENT_KEYS, get_exchange_instrument_key

        try:
            instrument_key = ticker.strip()
            if "|" not in instrument_key:
                instrument_key = get_exchange_instrument_key(instrument_key)
            if not instrument_key.startswith("NSE_EQ|") or instrument_key not in INSTRUMENT_KEYS.values():
                raise ValueError("Not an approved delivery equity")
        except (AttributeError, ValueError):
            return {"status": "REJECTED", "reason": "UNKNOWN_OR_UNTRADABLE_INSTRUMENT", "is_paper": False}

        transaction_type = 'BUY' if direction == "BUY" else 'SELL'
        order_type_upstox = 'MARKET' if order_type == "MARKET" else 'LIMIT'
        if str(product).upper() not in {"D", "CNC", "DELIVERY"}:
            return {"status": "REJECTED", "reason": "UNSUPPORTED_PRODUCT", "is_paper": False}
        upstox_product = "D"
        if direction == "SELL" and tag != "swing_15d_cnc_exit":
            return {"status": "REJECTED", "reason": "UNVERIFIED_EXIT", "is_paper": False}
        # A tag is not authorization. No side may bypass the unverified live transport.
        try:
            from intelligence.readiness import get_readiness_snapshot
            ready = get_readiness_snapshot().get("live_capital_ready") is True
        except Exception:
            ready = False
        if not ready:
            return {"status": "REJECTED", "reason": "LIVE_CAPITAL_NOT_READY", "is_paper": False}

        audit("LIVE_ORDER_INITIATED", ticker=ticker, direction=direction, quantity=quantity, product=upstox_product)
        
        try:
            payload = {
                "quantity": int(quantity),
                "product": upstox_product,
                "validity": "DAY",
                "price": price if price and order_type_upstox == "LIMIT" else 0.0,
                "instrument_token": instrument_key,
                "order_type": order_type_upstox,
                "transaction_type": transaction_type,
                "disclosed_quantity": 0,
                "trigger_price": stop_price or 0,
                "is_amo": False,
            }
            if tag:
                payload["tag"] = str(tag)
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    "https://api.upstox.com/v2/order/place",
                    headers={**self._rest_headers(), "Content-Type": "application/json"},
                    json=payload,
                )
                resp.raise_for_status()
                response_payload = resp.json()
            if str(response_payload.get("status", "success")).lower() != "success":
                return {
                    "status": "REJECTED",
                    "reason": str(response_payload.get("errors") or response_payload.get("message") or "Upstox rejected order request"),
                    "is_paper": False,
                }
            order_data = self._latest_order_record(response_payload.get("data"))
            order_id = order_data.get("order_id")
            if not order_id:
                logger.error("Upstox acknowledged order submission without an order_id; marking state unknown")
                return {"status": "SUBMISSION_UNKNOWN", "reason": "Upstox response omitted order_id", "is_paper": False}

            logger.warning(f"LIVE UPSTOX ORDER PLACED: {direction} {quantity} {ticker} -> ID: {order_id}")
            return {
                "order_id": order_id,
                "ticker": ticker,
                "status": "EXCHANGE_PENDING",
                "is_paper": False
            }
        except Exception as e:
            logger.error(f"Upstox live order failed: {str(e)}")
            # A transport error may happen after Upstox accepted the request.
            # Without an order id, callers must treat this as unresolved and
            # stop rather than risk a duplicate submission.
            return {"status": "SUBMISSION_UNKNOWN", "reason": str(e), "is_paper": False}

    async def cancel_order(self, broker_order_id: str) -> bool:
        if not self._upstox_access_token or not get_settings().live_trading_enabled:
            return False
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.delete(
                    "https://api.upstox.com/v2/order/cancel",
                    headers=self._rest_headers(),
                    params={"order_id": broker_order_id},
                )
                resp.raise_for_status()
            audit("LIVE_ORDER_CANCELLED", order_id=broker_order_id)
            return True
        except Exception as e:
            logger.error(f"Failed to cancel Upstox order {broker_order_id}: {e}")
            return False

    async def get_order_status(self, broker_order_id: str) -> Dict[str, Any]:
        if not self._upstox_access_token:
            return {"order_id": broker_order_id, "status": "UNAVAILABLE"}
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.upstox.com/v2/order/details",
                    headers=self._rest_headers(),
                    params={"order_id": broker_order_id},
                )
                resp.raise_for_status()
                data = self._latest_order_record(resp.json().get("data"))
                return {
                    "order_id": broker_order_id,
                    "status": self._order_field(data, "status", "UNKNOWN"),
                    "filled_quantity": self._order_field(data, "filled_quantity", 0),
                    "average_price": self._order_field(data, "average_price", 0.0),
                    "pending_quantity": self._order_field(data, "pending_quantity", 0),
                    "status_message": self._order_field(data, "status_message", ""),
                }
        except Exception as e:
            logger.error(f"Failed to fetch order status for {broker_order_id}: {e}")
            return {"order_id": broker_order_id, "status": "ERROR", "reason": str(e)}

    async def get_orders(self) -> List[Dict[str, Any]]:
        if not self._upstox_access_token:
            raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN; order book cannot be verified")
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                "https://api.upstox.com/v2/order/retrieve-all",
                headers=self._rest_headers(),
            )
            resp.raise_for_status()
            payload = resp.json()
        if str(payload.get("status", "success")).lower() != "success":
            raise RuntimeError(f"Upstox order-book response status: {payload.get('status')}")
        raw_orders = payload.get("data", []) or []
        orders = []
        for o in raw_orders:
            get_f = o.get if isinstance(o, dict) else (lambda k, d=None: getattr(o, k, d))
            orders.append({
                "id": get_f("order_id", ""),
                "symbol": get_f("tradingsymbol", get_f("trading_symbol", "")),
                "side": get_f("transaction_type", ""),
                "type": get_f("order_type", ""),
                "qty": get_f("quantity", 0),
                "filled_qty": get_f("filled_quantity", 0),
                "price": get_f("average_price", 0.0) or get_f("price", 0.0),
                "status": get_f("status", "UNKNOWN"),
                "time": get_f("order_timestamp", "--"),
            })
        return orders

    async def get_reconciliation_snapshot(self) -> Dict[str, Any]:
        """Fetch a strict account snapshot; any failed API call aborts it."""
        if not self._upstox_access_token:
            raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN; live account reconciliation unavailable")
        account = await self.get_account()
        if str(account.get("status", "")).startswith("ERROR:"):
            raise RuntimeError(f"Upstox funds API failed: {account['status']}")
        positions, holdings, orders = await asyncio.gather(
            self.get_positions(), self.get_holdings(), self.get_orders()
        )
        return {
            "account": account,
            "positions": positions,
            "holdings": holdings,
            "orders": orders,
            "captured_at": datetime.now(timezone.utc).isoformat(),
        }
