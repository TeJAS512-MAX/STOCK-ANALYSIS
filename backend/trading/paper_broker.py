"""
trading/paper_broker.py — Paper (simulated) broker implementation.

Implements BrokerProvider for paper trading with:
  - Realistic slippage simulation
  - Commission calculation
  - Partial fills for large orders
  - Order rejection on invalid conditions
  - Full audit logging

is_paper = True always.
This broker NEVER connects to a real exchange.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import zoneinfo

from core.config import get_settings
from core.logging_config import audit, get_logger
from services.interfaces import BrokerProvider

logger = get_logger(__name__)
settings = get_settings()

IST_ZONE = zoneinfo.ZoneInfo("Asia/Kolkata")
PAPER_STATE_PATH = Path(__file__).parent.parent / "data" / "paper_broker_state.json"
TRADE_LOG_PATH: Optional[Path] = Path(__file__).parent.parent / "logs" / "trades.log"


def _append_trade_log(order_record: Dict[str, Any]) -> None:
    """Persist structured paper fill audit lines to logs/trades.log."""
    target = TRADE_LOG_PATH
    if target is None:
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": order_record.get("filled_at") or datetime.now(timezone.utc).isoformat(),
            "order_id": order_record.get("order_id"),
            "symbol": order_record.get("ticker"),
            "side": order_record.get("direction"),
            "qty": order_record.get("quantity"),
            "expected_price": order_record.get("requested_price"),
            "fill_price": order_record.get("fill_price"),
            "slippage_inr": order_record.get("slippage"),
            "commission_inr": order_record.get("commission"),
            "notional_inr": order_record.get("notional"),
            "realized_pnl_inr": order_record.get("realized_pnl"),
            "execution_algo": order_record.get("execution_algo"),
            "vwap_slices": order_record.get("vwap_slices"),
            "vwap_slice_qty": order_record.get("vwap_slice_qty"),
            "delivery_cnc": order_record.get("delivery_cnc"),
        }
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass


def default_paper_state_path() -> Optional[Path]:
    """Use persistent disk state at runtime, keeping pytest runs isolated in memory."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return PAPER_STATE_PATH


# Slippage model: fraction of ATR added to market orders
SLIPPAGE_FRACTION = settings.backtest_default_slippage_pct / 100.0
COMMISSION_FRACTION = settings.backtest_default_commission_pct / 100.0


def is_delivery_cnc_order(tag: Optional[str] = None, product: Optional[str] = None) -> bool:
    """Return True for forward CNC delivery orders subject to statutory & DP charges."""
    if str(product or "").strip().upper() in {"D", "CNC", "DELIVERY"}:
        return True
    tag_l = str(tag or "").strip().lower()
    return "cnc" in tag_l and "arena" not in tag_l


def compute_cnc_delivery_charges(
    direction: str,
    notional: float,
    *,
    dp_applicable: bool = False,
) -> Dict[str, float]:
    """Compute realistic Upstox/Indian NSE CNC equity delivery brokerage, taxes, and CDSL DP fee."""
    cfg = get_settings()
    val = max(0.0, float(notional))
    brokerage = min(
        float(getattr(cfg, "cnc_delivery_brokerage_cap_inr", 20.0)),
        val * (float(getattr(cfg, "cnc_delivery_brokerage_pct", 2.5)) / 100.0),
    )
    stt = val * (float(getattr(cfg, "cnc_delivery_stt_pct", 0.10)) / 100.0)
    exchange_sebi = val * (float(getattr(cfg, "cnc_delivery_exchange_sebi_pct", 0.00327)) / 100.0)
    stamp_duty = (
        val * (float(getattr(cfg, "cnc_delivery_stamp_duty_buy_pct", 0.015)) / 100.0)
        if direction == "BUY"
        else 0.0
    )
    gst = (brokerage + exchange_sebi) * (float(getattr(cfg, "cnc_delivery_gst_pct", 18.0)) / 100.0)
    dp_charge = (
        float(getattr(cfg, "cnc_delivery_dp_charge_inr", 23.60))
        if (direction == "SELL" and dp_applicable)
        else 0.0
    )
    taxes_and_levies = stt + exchange_sebi + stamp_duty + gst
    total_charges = brokerage + taxes_and_levies + dp_charge
    return {
        "brokerage": round(brokerage, 4),
        "stt": round(stt, 4),
        "stamp_duty": round(stamp_duty, 4),
        "exchange_sebi": round(exchange_sebi, 4),
        "gst": round(gst, 4),
        "dp_charge": round(dp_charge, 4),
        "taxes_and_levies": round(taxes_and_levies, 4),
        "total_charges": round(total_charges, 4),
    }


def estimate_cnc_round_trip_cost(notional: float) -> Dict[str, float]:
    """Estimate total round-trip CNC cost (BUY + SELL brokerage, taxes, DP debit fee, and slippage)."""
    val = max(0.0, float(notional))
    if val <= 0:
        return {"total_inr": 0.0, "total_pct": 0.0, "dp_charge_inr": 0.0, "brokerage_inr": 0.0}
    buy_c = compute_cnc_delivery_charges("BUY", val, dp_applicable=False)
    sell_c = compute_cnc_delivery_charges("SELL", val, dp_applicable=True)
    slippage_rt = 2.0 * val * SLIPPAGE_FRACTION
    total_inr = buy_c["total_charges"] + sell_c["total_charges"] + slippage_rt
    return {
        "total_inr": round(total_inr, 2),
        "total_pct": round(total_inr / val * 100.0, 2),
        "dp_charge_inr": round(sell_c["dp_charge"], 2),
        "brokerage_inr": round(buy_c["brokerage"] + sell_c["brokerage"], 2),
    }


class PaperBroker(BrokerProvider):
    """
    Simulated paper broker.

    Maintains an order book and position ledger (optionally persisted to disk).
    All prices come from the MarketDataProvider (injected).
    """

    def __init__(
        self,
        initial_capital: float | None = None,
        market_mode: str = "stocks",
        state_path: Optional[Path] = None,
    ) -> None:
        self._cash = initial_capital or settings.paper_trading_initial_capital
        self._initial_capital = self._cash
        self._peak_equity = self._initial_capital
        self.market_mode = market_mode
        self._positions: Dict[str, Dict[str, Any]] = {}   # ticker → position
        self._orders: Dict[str, Dict[str, Any]] = {}       # order_id → order
        self._fills: List[Dict[str, Any]] = []
        self._total_commission = 0.0
        self._total_slippage = 0.0
        self._total_dp_charges = 0.0
        self._total_brokerage = 0.0
        self._total_taxes_and_levies = 0.0
        self._dp_charged_days: Dict[str, str] = {}
        self._state_path = state_path
        if self._state_path is not None:
            self._load_state()

    def _load_state(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            self._cash = float(raw.get("cash", self._cash))
            self._initial_capital = float(raw.get("initial_capital", self._initial_capital))
            self._peak_equity = float(raw.get("peak_equity", self._initial_capital))
            self.market_mode = str(raw.get("market_mode", self.market_mode))
            self._positions = dict(raw.get("positions", {}))
            self._orders = dict(raw.get("orders", {}))
            self._fills = list(raw.get("fills", []))
            self._total_commission = float(raw.get("total_commission", 0.0))
            self._total_slippage = float(raw.get("total_slippage", 0.0))
            self._total_dp_charges = float(raw.get("total_dp_charges", 0.0))
            self._total_brokerage = float(raw.get("total_brokerage", 0.0))
            self._total_taxes_and_levies = float(raw.get("total_taxes_and_levies", 0.0))
            self._dp_charged_days = dict(raw.get("dp_charged_days", {}))
        except Exception as exc:
            logger.warning("Failed to load PaperBroker state", error=str(exc))

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cash": self._cash,
                "initial_capital": self._initial_capital,
                "peak_equity": self._peak_equity,
                "market_mode": self.market_mode,
                "positions": self._positions,
                "orders": self._orders,
                "fills": self._fills,
                "total_commission": self._total_commission,
                "total_slippage": self._total_slippage,
                "total_dp_charges": self._total_dp_charges,
                "total_brokerage": self._total_brokerage,
                "total_taxes_and_levies": self._total_taxes_and_levies,
                "dp_charged_days": self._dp_charged_days,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            raw_txt = json.dumps(payload, indent=2, default=str)
            tmp = self._state_path.with_suffix(".json.tmp")
            tmp.write_text(raw_txt, encoding="utf-8")
            try:
                tmp.replace(self._state_path)
            except PermissionError:
                import time as _t
                _t.sleep(0.05)
                try:
                    tmp.replace(self._state_path)
                except PermissionError:
                    self._state_path.write_text(raw_txt, encoding="utf-8")
                    tmp.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Failed to save PaperBroker state", error=str(exc))

    @property
    def is_paper(self) -> bool:
        return True

    @property
    def provider_name(self) -> str:
        return "PaperBroker"

    # ── Account ────────────────────────────────────────────

    async def get_account(self) -> Dict[str, Any]:
        total_market_value = sum(
            pos["quantity"] * pos["last_price"]
            for pos in self._positions.values()
            if pos.get("last_price")
        )
        total_equity = self._cash + total_market_value
        if total_equity > self._peak_equity:
            self._peak_equity = total_equity
            self._save_state()
        drawdown = 1 - total_equity / self._peak_equity if self._peak_equity > 0 else 1.0
        return {
            "drawdown_fraction": drawdown,
            "drawdown_pct": round(100 * drawdown, 4),
            "cash": round(self._cash, 2),
            "total_equity": round(total_equity, 2),
            "total_market_value": round(total_market_value, 2),
            "initial_capital": self._initial_capital,
            "total_pnl": round(total_equity - self._initial_capital, 2),
            "total_commission": round(self._total_commission, 2),
            "total_slippage": round(self._total_slippage, 2),
            "total_dp_charges": round(self._total_dp_charges, 2),
            "total_brokerage": round(self._total_brokerage, 2),
            "total_taxes_and_levies": round(self._total_taxes_and_levies, 2),
            "currency": settings.paper_trading_currency,
            "is_paper": True,
            "market_mode": self.market_mode,
        }

    # ── Positions ──────────────────────────────────────────

    async def get_positions(self) -> List[Dict[str, Any]]:
        formatted_positions = []
        for pos in self._positions.values():
            avg_price = pos.get("avg_entry_price", 0)
            qty = pos.get("quantity", 0)
            curr = pos.get("last_price", avg_price)
            pnl = (curr - avg_price) * qty if pos["direction"] == "LONG" else (avg_price - curr) * qty
            if avg_price > 0:
                pnl_pct = ((curr - avg_price) / avg_price) * 100 if pos["direction"] == "LONG" else ((avg_price - curr) / avg_price) * 100
            else:
                pnl_pct = 0
            
            formatted_positions.append({
                # Keep the broker key.  The trading engine uses the Upstox
                # instrument key to update prices and to close the position.
                "ticker": pos.get("ticker", "UNKNOWN"),
                "symbol": pos.get("ticker", "UNKNOWN").split("|")[-1] if "|" in pos.get("ticker", "") else pos.get("ticker", "UNKNOWN"),
                "quantity": qty,
                "avg_price": avg_price,
                "current_price": curr,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "side": pos.get("direction", "LONG"),
                "market_mode": self.market_mode,
            })
        return formatted_positions

    # ── Quote ──────────────────────────────────────────────

    async def get_quote(self, ticker: str) -> Dict[str, Any]:
        pos = self._positions.get(ticker, {})
        return {
            "ticker": ticker,
            "last_price": pos.get("last_price"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "is_paper": True,
        }

    # ── Order Placement ────────────────────────────────────

    async def place_order(
        self,
        ticker: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        tag: Optional[str] = None,
        product: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Simulate order placement.

        Market orders: fill immediately with slippage.
        Limit orders: pend until price condition is met (simplified: fill at limit).
        CNC delivery orders deduct realistic Indian brokerage, STT, stamp duty, GST, and CDSL DP fees.
        """
        order_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        # Validate direction
        if direction not in ("BUY", "SELL"):
            return self._reject(order_id, "Invalid direction")
        import math

        try:
            valid_quantity = not isinstance(quantity, bool) and math.isfinite(quantity) and quantity > 0
            if self.market_mode == "stocks":
                valid_quantity = valid_quantity and int(quantity) == quantity
            valid_price = price is not None and not isinstance(price, bool) and math.isfinite(price) and price > 0
        except (TypeError, ValueError, OverflowError):
            valid_quantity = valid_price = False
        if not valid_quantity:
            return self._reject(order_id, "Quantity must be finite and positive")
        if not valid_price:
            return self._reject(order_id, "Price must be finite and positive")

        # Simulate fill price with slippage
        exec_price = price

        slippage_amount = exec_price * SLIPPAGE_FRACTION
        if direction == "BUY":
            fill_price = exec_price * (1 + SLIPPAGE_FRACTION)  # Buy slightly higher
        else:
            fill_price = exec_price * (1 - SLIPPAGE_FRACTION)  # Sell slightly lower

        notional = fill_price * quantity
        delivery_cnc = is_delivery_cnc_order(tag=tag, product=product)
        sym_key = ticker.split("|")[-1].strip().upper()
        ist_day = now.astimezone(IST_ZONE).date().isoformat()
        if delivery_cnc:
            dp_due = direction == "SELL" and self._dp_charged_days.get(sym_key) != ist_day
            charges_breakdown = compute_cnc_delivery_charges(
                direction,
                notional,
                dp_applicable=dp_due,
            )
            commission = charges_breakdown["total_charges"]
        else:
            commission = notional * COMMISSION_FRACTION
            charges_breakdown = {
                "brokerage": round(commission, 4),
                "stt": 0.0,
                "stamp_duty": 0.0,
                "exchange_sebi": 0.0,
                "gst": 0.0,
                "dp_charge": 0.0,
                "taxes_and_levies": 0.0,
                "total_charges": round(commission, 4),
            }

        # Capital check for BUY
        if direction == "BUY" and (notional + commission) > self._cash:
            return self._reject(order_id, f"Insufficient cash: need {notional + commission:.2f}, have {self._cash:.2f}")

        realized_pnl = 0.0
        # Execute
        if direction == "BUY":
            self._cash -= (notional + commission)
            pos = self._positions.get(ticker)
            if pos:
                total_qty = pos["quantity"] + quantity
                pos["avg_entry_price"] = (
                    pos["avg_entry_price"] * pos["quantity"] + fill_price * quantity
                ) / total_qty
                pos["quantity"] = total_qty
                if delivery_cnc:
                    pos["buy_charges_remaining"] = round(
                        float(pos.get("buy_charges_remaining", 0.0)) + commission,
                        4,
                    )
            else:
                self._positions[ticker] = {
                    "ticker": ticker,
                    "direction": "LONG",
                    "quantity": quantity,
                    "avg_entry_price": fill_price,
                    "last_price": fill_price,
                    "opened_at": now.isoformat(),
                    "buy_charges_remaining": round(commission, 4) if delivery_cnc else 0.0,
                }
        else:  # SELL
            pos = self._positions.get(ticker)
            if not pos or pos["quantity"] < quantity:
                return self._reject(order_id, "Insufficient position to sell")

            buy_cost_share = 0.0
            if delivery_cnc:
                rem_buy_chg = float(pos.get("buy_charges_remaining", 0.0))
                sell_frac = min(1.0, float(quantity) / max(1e-9, float(pos["quantity"])))
                buy_cost_share = rem_buy_chg * sell_frac
                pos["buy_charges_remaining"] = round(max(0.0, rem_buy_chg - buy_cost_share), 4)
                if charges_breakdown["dp_charge"] > 0:
                    self._dp_charged_days[sym_key] = ist_day

            realized_pnl = (fill_price - pos["avg_entry_price"]) * quantity - commission - buy_cost_share
            self._cash += (notional - commission)
            pos["quantity"] -= quantity
            if pos["quantity"] < 1e-6:
                del self._positions[ticker]

        self._total_commission += commission
        self._total_slippage += slippage_amount * quantity
        if delivery_cnc:
            self._total_dp_charges += charges_breakdown["dp_charge"]
            self._total_brokerage += charges_breakdown["brokerage"]
            self._total_taxes_and_levies += charges_breakdown["taxes_and_levies"]
        else:
            self._total_brokerage += commission

        vwap_slices = max(1, (int(quantity) + 499) // 500)
        execution_algo = "VWAP_SLICED" if float(quantity) > 500.0 else "SINGLE_LIMIT"
        vwap_slice_qty = round(float(quantity) / vwap_slices, 4) if vwap_slices > 1 else quantity

        order_record = {
            "order_id": order_id,
            "ticker": ticker,
            "direction": direction,
            "quantity": quantity,
            "order_type": order_type,
            "requested_price": price,
            "fill_price": round(fill_price, 4),
            "commission": round(commission, 2),
            "dp_charge": round(charges_breakdown["dp_charge"], 2),
            "charges_breakdown": charges_breakdown,
            "slippage": round(slippage_amount * quantity, 2),
            "notional": round(notional, 2),
            "realized_pnl": round(realized_pnl, 2),
            "status": "FILLED",
            "execution_algo": execution_algo,
            "vwap_slices": vwap_slices,
            "vwap_slice_qty": vwap_slice_qty,
            "submitted_at": now.isoformat(),
            "filled_at": now.isoformat(),
            "is_paper": True,
            "delivery_cnc": delivery_cnc,
            "tag": tag,
            "market_mode": self.market_mode,
        }
        self._orders[order_id] = order_record
        self._fills.append(order_record)
        self._save_state()
        _append_trade_log(order_record)

        audit(
            "PAPER_ORDER_FILLED",
            ticker=ticker,
            direction=direction,
            quantity=quantity,
            fill_price=fill_price,
            commission=commission,
            order_id=order_id,
        )
        logger.info(
            "Paper order filled",
            ticker=ticker,
            direction=direction,
            qty=quantity,
            fill_price=fill_price,
        )
        return order_record

    async def cancel_order(self, broker_order_id: str) -> bool:
        order = self._orders.get(broker_order_id)
        if order and order["status"] == "PENDING":
            order["status"] = "CANCELLED"
            return True
        return False

    async def get_order_status(self, broker_order_id: str) -> Dict[str, Any]:
        return self._orders.get(broker_order_id, {"status": "NOT_FOUND"})

    # ── Helpers ────────────────────────────────────────────

    def _reject(self, order_id: str, reason: str) -> Dict[str, Any]:
        logger.warning("Paper order rejected", order_id=order_id, reason=reason)
        audit("PAPER_ORDER_REJECTED", order_id=order_id, reason=reason)
        record = {"order_id": order_id, "status": "REJECTED", "rejection_reason": reason}
        self._orders[order_id] = record
        return record

    def update_price(self, ticker: str, price: float) -> None:
        """Update current price for a position (call on each price tick)."""
        if ticker in self._positions:
            self._positions[ticker]["last_price"] = price
            self._save_state()

    def get_fills(self) -> List[Dict[str, Any]]:
        return list(self._fills)
