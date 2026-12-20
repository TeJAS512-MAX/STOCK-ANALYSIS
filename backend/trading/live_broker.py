"""
trading/live_broker.py — Live Broker implementation for NSE.

Implements a Hybrid BrokerProvider:
- REAL LIVE TRADING (Execution & Portfolio) via Upstox Developer API.
- LIVE MARKET DATA (Quotes/Analysis) via Zerodha Kite Connect.
WARNING: THIS MODULE PLACES ACTUAL ORDERS ON THE STOCK EXCHANGE.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
import os

import httpx
try:
    import upstox_client
except ImportError:
    upstox_client = None
try:
    from kiteconnect import KiteConnect
except ImportError:
    KiteConnect = None

from core.config import get_settings
from core.logging_config import audit, get_logger
from services.interfaces import BrokerProvider

logger = get_logger(__name__)
settings = get_settings()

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
        self.configuration = upstox_client.Configuration() if upstox_client is not None else None
        self.portfolio_api = None
        self.user_api = None
        self.order_api = None
        if upstox_access:
            if upstox_client is not None:
                self.configuration.access_token = upstox_access
                self.portfolio_api = upstox_client.PortfolioApi(upstox_client.ApiClient(self.configuration))
                self.user_api = upstox_client.UserApi(upstox_client.ApiClient(self.configuration))
                self.order_api = upstox_client.OrderApi(upstox_client.ApiClient(self.configuration))
            logger.warning("LIVE BROKER INITIALIZED [UPSTOX REST/SDK EXECUTION]. TRADES WILL USE REAL CAPITAL.")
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
            if self.user_api is not None:
                funds_response = await asyncio.to_thread(
                    self.user_api.get_user_fund_margin, api_version='2.0'
                )
                equity = funds_response.data.get('equity', {})
            else:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.get(
                        "https://api.upstox.com/v2/user/get-funds-and-margin",
                        headers=self._rest_headers(),
                    )
                    resp.raise_for_status()
                    equity = resp.json().get("data", {}).get("equity", {})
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
        if self.portfolio_api is not None:
            api_response = await asyncio.to_thread(
                self.portfolio_api.get_positions, api_version='2.0'
            )
            raw_positions = getattr(api_response, "data", []) or []
        else:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.upstox.com/v2/portfolio/short-term-positions",
                    headers=self._rest_headers(),
                )
                resp.raise_for_status()
                raw_positions = resp.json().get("data", []) or []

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
            raw_holdings = resp.json().get("data", []) or []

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
        product: str = "I",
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
        if not self._upstox_access_token:
            logger.error("Upstox access token missing.")
            return {"status": "REJECTED", "reason": "BROKER_NOT_INITIALIZED", "is_paper": False}

        transaction_type = 'BUY' if direction == "BUY" else 'SELL'
        order_type_upstox = 'MARKET' if order_type == "MARKET" else 'LIMIT'
        upstox_product = "D" if str(product).upper() in {"D", "CNC", "DELIVERY"} else "I"

        audit("LIVE_ORDER_INITIATED", ticker=ticker, direction=direction, quantity=quantity, product=upstox_product)
        
        try:
            place_method = None
            if self.order_api is not None:
                place_method = getattr(self.order_api, "place_order", None) or getattr(self.order_api, "place_order1", None)
            if callable(place_method) and upstox_client is not None:
                body = upstox_client.PlaceOrderRequest(
                    quantity=int(quantity),
                    product=upstox_product,
                    validity='DAY',
                    price=price if price and order_type_upstox == 'LIMIT' else 0.0,
                    instrument_token=ticker,
                    order_type=order_type_upstox,
                    transaction_type=transaction_type,
                    disclosed_quantity=0,
                    trigger_price=stop_price or 0,
                    is_amo=False
                )
                api_response = await asyncio.to_thread(
                    place_method, body, api_version='2.0'
                )
                order_id = api_response.data.order_id if api_response.data else str(uuid.uuid4())
            else:
                payload = {
                    "quantity": int(quantity),
                    "product": upstox_product,
                    "validity": "DAY",
                    "price": price if price and order_type_upstox == "LIMIT" else 0.0,
                    "instrument_token": ticker,
                    "order_type": order_type_upstox,
                    "transaction_type": transaction_type,
                    "disclosed_quantity": 0,
                    "trigger_price": stop_price or 0,
                    "is_amo": False,
                }
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.post(
                        "https://api.upstox.com/v2/order/place",
                        headers={**self._rest_headers(), "Content-Type": "application/json"},
                        json=payload,
                    )
                    resp.raise_for_status()
                    order_id = resp.json().get("data", {}).get("order_id") or str(uuid.uuid4())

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
            cancel_method = None
            if self.order_api is not None:
                cancel_method = getattr(self.order_api, "cancel_order", None) or getattr(self.order_api, "cancel_order1", None)
            if callable(cancel_method):
                await asyncio.to_thread(
                    cancel_method, order_id=broker_order_id, api_version='2.0'
                )
            else:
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
            status_method = getattr(self.order_api, "get_order_status", None) if self.order_api is not None else None
            if callable(status_method):
                resp = await asyncio.to_thread(
                    status_method, order_id=broker_order_id
                )
                data = resp.data
                return {
                    "order_id": broker_order_id,
                    "status": getattr(data, "status", "UNKNOWN"),
                    "filled_quantity": getattr(data, "filled_quantity", 0),
                    "average_price": getattr(data, "average_price", 0.0),
                    "pending_quantity": getattr(data, "pending_quantity", 0),
                    "status_message": getattr(data, "status_message", ""),
                }
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.upstox.com/v2/order/details",
                    headers=self._rest_headers(),
                    params={"order_id": broker_order_id},
                )
                resp.raise_for_status()
                data = resp.json().get("data", {})
                return {
                    "order_id": broker_order_id,
                    "status": data.get("status", "UNKNOWN"),
                    "filled_quantity": data.get("filled_quantity", 0),
                    "average_price": data.get("average_price", 0.0),
                    "pending_quantity": data.get("pending_quantity", 0),
                    "status_message": data.get("status_message", ""),
                }
        except Exception as e:
            logger.error(f"Failed to fetch order status for {broker_order_id}: {e}")
            return {"order_id": broker_order_id, "status": "ERROR", "reason": str(e)}

    async def get_orders(self) -> List[Dict[str, Any]]:
        if not self._upstox_access_token:
            raise RuntimeError("Missing UPSTOX_ACCESS_TOKEN; order book cannot be verified")
        if self.order_api is not None:
            resp = await asyncio.to_thread(self.order_api.get_order_book, api_version='2.0')
            raw_orders = getattr(resp, "data", []) or []
        else:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://api.upstox.com/v2/order/retrieve-all",
                    headers=self._rest_headers(),
                )
                resp.raise_for_status()
                raw_orders = resp.json().get("data", []) or []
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
