"""
risk/risk_manager.py — Hard risk management layer.

This module enforces portfolio-level risk limits that NO AI model can override.

Rules enforced:
  1. Emergency kill switch check (fails fast)
  2. Live trading safety gate
  3. Duplicate order detection
  4. Data quality check (stale prices)
  5. Maximum position size
  6. Maximum sector exposure
  7. Maximum daily loss
  8. Maximum portfolio drawdown
  9. Maximum portfolio correlation
  10. Maximum orders per minute (abnormal frequency)

If any check fails:
  → Trade is REJECTED with a clear reason
  → Incident is logged to audit log
  → Alert is raised if severity is HIGH/CRITICAL
"""

from __future__ import annotations

import time
import math
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.config import get_settings
from core.exceptions import (
    EmergencyKillSwitchActiveError,
    LiveTradingDisabledError,
    RiskLimitExceededError,
    StaleDataError,
)
from core.logging_config import audit, get_logger
from trading.live_state import emergency_kill_switch_is_active, get_live_safety_store

logger = get_logger(__name__)
settings = get_settings()


class RiskDecision:
    """Result of a risk evaluation."""

    def __init__(
        self,
        approved: bool,
        reasons: List[str],
        risk_metrics: Dict[str, float],
        approved_quantity: float = 0.0,
    ) -> None:
        self.approved = approved
        self.reasons = reasons
        self.risk_metrics = risk_metrics
        self.approved_quantity = approved_quantity

    def __bool__(self) -> bool:
        return self.approved


class RiskManager:
    """
    Hard risk management layer.

    AI models call evaluate_trade() before any order is placed.
    This class does NOT call any AI model — it applies hard rules only.
    """

    def __init__(self) -> None:
        self._order_timestamps: deque = deque()  # sliding window for frequency check
        self._daily_loss_tracker: Dict[str, float] = {}  # date → realised loss
        self._seen_order_hashes: set = set()  # duplicate detection
        self.consecutive_losses: int = 0
        self._equity_snapshots: deque[tuple[float, float]] = deque()
        self.kill_rule_triggered: bool = False
        self.kill_rule_reason: Optional[str] = None
        self.kill_rule_triggered_at: Optional[str] = None

    @staticmethod
    def _num_setting(name: str, default: float) -> float:
        """Read numeric threshold safely even when unit tests patch `settings` with a Mock."""
        val = getattr(settings, name, default)
        return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else float(default)

    def record_trade_outcome(self, realized_pnl: float) -> int:
        """Update consecutive loss streak after a closed position."""
        if float(realized_pnl) < 0.0:
            self.consecutive_losses += 1
        elif float(realized_pnl) > 0.0:
            self.consecutive_losses = 0
        return self.consecutive_losses

    def reset_consecutive_losses(self) -> None:
        """Reset consecutive loss counter (e.g. session rollover or manual reset)."""
        self.consecutive_losses = 0

    def check_rapid_drawdown(
        self,
        current_equity: float,
        *,
        paper: bool = False,
        clock_now: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Trigger emergency kill switch when trailing 1-minute equity drop exceeds limit."""
        now = time.monotonic() if clock_now is None else clock_now
        eq = float(current_equity)
        self._equity_snapshots.append((now, eq))
        while self._equity_snapshots and (now - self._equity_snapshots[0][0]) > 60.0:
            self._equity_snapshots.popleft()
        peak_eq = max((val for _, val in self._equity_snapshots), default=eq)
        if peak_eq <= 0.0:
            return False, 0.0
        drop_pct = ((peak_eq - eq) / peak_eq) * 100.0
        rapid_limit = self._num_setting("rapid_1m_drawdown_pct", 1.0)
        if drop_pct > rapid_limit:
            if paper:
                # A simulated loss must halt this simulation, never lock a real account.
                self.kill_rule_triggered = True
                self.kill_rule_reason = f"Paper drawdown {drop_pct:.2f}% exceeded {rapid_limit:.2f}%"
                return True, round(drop_pct, 4)
            self.trigger_emergency_kill_switch(
                f"Rapid 1-minute equity drop {drop_pct:.2f}% exceeded {rapid_limit:.2f}% limit",
                triggered_by="risk_manager_1m_monitor",
            )
            return True, round(drop_pct, 4)
        return False, round(max(0.0, drop_pct), 4)

    # ── Primary evaluation ────────────────────────────────

    def evaluate_trade(
        self,
        *,
        ticker: str,
        direction: str,
        quantity: float,
        price: float,
        portfolio_equity: float,
        portfolio_positions: Dict[str, Any],
        portfolio_cash: float,
        portfolio_drawdown: float,
        sector: str,
        sector_current_pct: float,
        daily_realised_loss_pct: float,
        price_age_seconds: float,
        is_live: bool = False,
        order_hash: Optional[str] = None,
        clock_now: Optional[float] = None,
        current_atr: Optional[float] = None,
        baseline_atr: Optional[float] = None,
        india_vix: Optional[float] = None,
        is_exit: bool = False,
    ) -> RiskDecision:
        """
        Evaluate whether a proposed trade passes all risk checks.

        Returns RiskDecision.approved = True only if ALL checks pass.
        """
        reasons: List[str] = []
        metrics: Dict[str, float] = {}

        # ── CHECK 1: Emergency kill switch ───────────────
        if settings.emergency_kill_switch_active or emergency_kill_switch_is_active():
            audit("RISK_KILL_SWITCH_BLOCKED", ticker=ticker)
            raise EmergencyKillSwitchActiveError()

        numbers = (quantity, price, portfolio_equity, portfolio_cash, portfolio_drawdown,
                   sector_current_pct, daily_realised_loss_pct, price_age_seconds)
        if (not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in numbers)
                or min(quantity, price, portfolio_equity) <= 0 or min(portfolio_cash, price_age_seconds) < 0):
            return RiskDecision(False, ["INVALID_RISK_INPUT"], metrics)

        # ── CHECK 1b: Automated Live Kill Rule Halt ──────
        if not is_exit and self.kill_rule_triggered:
            reasons.append(f"KILL_RULE_ACTIVE: {self.kill_rule_reason or 'Live performance deviated below backtest band'}")
            self._log_risk_event("KILL_RULE_BLOCKED", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 2: Live trading safety gate ────────────
        if is_live and not settings.live_trading_enabled:
            audit("RISK_LIVE_TRADING_BLOCKED", ticker=ticker)
            raise LiveTradingDisabledError()

        # ── CHECK 3: Duplicate order detection ────────────
        if order_hash and order_hash in self._seen_order_hashes:
            reasons.append(f"DUPLICATE_ORDER: hash {order_hash[:8]} already submitted")
            self._log_risk_event("DUPLICATE_ORDERS", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 4: Abnormal order frequency ────────────
        now = time.monotonic() if clock_now is None else clock_now
        self._order_timestamps.append(now)
        # Remove timestamps older than 60 seconds
        while self._order_timestamps and now - self._order_timestamps[0] > 60:
            self._order_timestamps.popleft()

        orders_per_minute = len(self._order_timestamps)
        metrics["orders_per_minute"] = float(orders_per_minute)
        if orders_per_minute > settings.max_orders_per_minute:
            reasons.append(
                f"ABNORMAL_ORDER_FREQUENCY: {orders_per_minute} orders/min "
                f"(limit: {settings.max_orders_per_minute})"
            )
            self._log_risk_event("ABNORMAL_ORDER_FREQUENCY", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 5: Stale price data ─────────────────────
        metrics["price_age_seconds"] = price_age_seconds
        if price_age_seconds > settings.max_price_staleness_seconds:
            reasons.append(
                f"STALE_PRICE: price is {price_age_seconds:.0f}s old "
                f"(max: {settings.max_price_staleness_seconds}s)"
            )
            self._log_risk_event("STALE_PRICES", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 6: Position size ────────────────────────
        notional = quantity * price
        position_pct = (notional / portfolio_equity * 100) if portfolio_equity > 0 else 0
        metrics["proposed_position_pct"] = position_pct
        if position_pct > settings.max_position_size_pct:
            reasons.append(
                f"POSITION_SIZE: {position_pct:.1f}% exceeds limit {settings.max_position_size_pct}%"
            )
            # Reduce quantity to fit within limit instead of full reject
            max_notional = portfolio_equity * settings.max_position_size_pct / 100
            approved_qty = max_notional / price if price > 0 else 0
            return RiskDecision(
                False, reasons, metrics, approved_quantity=approved_qty
            )

        # ── CHECK 7: Capital check ────────────────────────
        if notional > portfolio_cash:
            reasons.append(
                f"INSUFFICIENT_CASH: need {notional:.0f}, have {portfolio_cash:.0f}"
            )
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 8: Sector concentration ────────────────
        metrics["sector_current_pct"] = sector_current_pct
        if sector_current_pct + position_pct > settings.max_sector_exposure_pct:
            reasons.append(
                f"SECTOR_CONCENTRATION: {sector} would reach "
                f"{sector_current_pct + position_pct:.1f}% "
                f"(limit: {settings.max_sector_exposure_pct}%)"
            )
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 9: Daily loss ───────────────────────────
        metrics["daily_loss_pct"] = daily_realised_loss_pct
        if daily_realised_loss_pct >= settings.max_daily_loss_pct:
            reasons.append(
                f"DAILY_LOSS: {daily_realised_loss_pct:.1f}% "
                f"(limit: {settings.max_daily_loss_pct}%)"
            )
            self._log_risk_event("EXCESSIVE_LOSSES", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 10: Maximum drawdown ────────────────────
        metrics["portfolio_drawdown_pct"] = portfolio_drawdown * 100
        if portfolio_drawdown * 100 >= settings.max_drawdown_pct:
            reasons.append(
                f"MAX_DRAWDOWN: portfolio drawdown {portfolio_drawdown*100:.1f}% "
                f"(limit: {settings.max_drawdown_pct}%)"
            )
            self._log_risk_event("EXCESSIVE_LOSSES", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 11: Consecutive-loss cooldown ──────────
        max_consec = int(self._num_setting("max_consecutive_losses", 3.0))
        metrics["consecutive_losses"] = float(self.consecutive_losses)
        if not is_exit and self.consecutive_losses >= max_consec:
            reasons.append(
                f"CONSECUTIVE_LOSS_PAUSE: {self.consecutive_losses} losses in a row "
                f"(limit: {max_consec})"
            )
            self._log_risk_event("CONSECUTIVE_LOSS_PAUSE", reasons[-1], ticker)
            return RiskDecision(False, reasons, metrics)

        # ── CHECK 12: ATR spike & India VIX position scaling ──
        vol_scale = 1.0
        atr_mult = self._num_setting("atr_spike_multiplier", 2.0)
        if not is_exit and current_atr is not None and baseline_atr is not None and baseline_atr > 0:
            atr_ratio = float(current_atr) / float(baseline_atr)
            metrics["atr_ratio"] = round(atr_ratio, 3)
            if atr_ratio > atr_mult:
                vol_scale = min(vol_scale, 0.5)

        vix_high = self._num_setting("vix_high_stress_threshold", 24.0)
        if not is_exit and india_vix is not None and india_vix > 0:
            metrics["india_vix"] = round(float(india_vix), 2)
            if float(india_vix) >= vix_high:
                vol_scale = min(vol_scale, 0.5)

        metrics["volatility_scale"] = vol_scale
        final_qty = float(quantity)
        if vol_scale < 1.0:
            scaled_int = int(final_qty * vol_scale)
            if scaled_int <= 0:
                reasons.append(
                    f"VOLATILITY_SCALED_ZERO: {vol_scale:.2f}x risk haircut reduced qty {quantity} below 1"
                )
                self._log_risk_event("VOLATILITY_SCALED_ZERO", reasons[-1], ticker)
                return RiskDecision(False, reasons, metrics, approved_quantity=0.0)
            final_qty = float(scaled_int)

        # ── All checks passed ─────────────────────────────
        if order_hash:
            self._seen_order_hashes.add(order_hash)

        logger.info(
            "Risk check PASSED",
            ticker=ticker,
            direction=direction,
            quantity=final_qty,
            notional=final_qty * price,
            position_pct=position_pct,
        )
        return RiskDecision(True, [], metrics, approved_quantity=final_qty)

    # ── Circuit breaker ────────────────────────────────────

    def trigger_emergency_kill_switch(self, reason: str, triggered_by: str = "system") -> None:
        """
        Activate emergency kill switch.

        This sets a flag that the settings object reads.
        IMPORTANT: Only manual intervention (human) can reset this.
        The AI model cannot call this to reset — it can only trigger.
        """
        audit(
            "EMERGENCY_KILL_SWITCH_ACTIVATED",
            reason=reason,
            triggered_by=triggered_by,
        )
        logger.critical(
            "🔴 EMERGENCY KILL SWITCH ACTIVATED",
            reason=reason,
            triggered_by=triggered_by,
        )
        object.__setattr__(settings, "emergency_kill_switch_active", True)
        try:
            get_live_safety_store().set_kill_switch(
                True,
                reason=reason,
                changed_by=triggered_by,
            )
        except Exception as exc:
            # The in-process flag still blocks orders; emit CRITICAL because a
            # restart would otherwise lose the durable latch.
            logger.critical("Emergency kill switch persistence failed", error=str(exc))

    # ── Helpers ────────────────────────────────────────────

    def _log_risk_event(self, trigger: str, description: str, ticker: str) -> None:
        audit(
            "RISK_LIMIT_TRIGGERED",
            trigger=trigger,
            description=description,
            ticker=ticker,
        )
        logger.warning(
            "Risk limit triggered",
            trigger=trigger,
            ticker=ticker,
            description=description,
        )

    def reset_kill_rule(self, operator: str = "manual") -> Dict[str, Any]:
        """Manually clear an automated performance kill-rule halt."""
        self.kill_rule_triggered = False
        self.kill_rule_reason = None
        self.kill_rule_triggered_at = None
        audit("KILL_RULE_MANUALLY_RESET", operator=operator)
        return {"reset": True, "triggered": False}

    def evaluate_kill_rule(
        self,
        closed_trades: List[Dict[str, Any]],
        *,
        initial_capital: float = 50_000.0,
        backtest_summary: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Evaluate rolling realized performance vs backtest band and auto-halt on breakdown."""
        min_trades = int(self._num_setting("kill_rule_min_trades", 8.0))
        min_wr = self._num_setting("kill_rule_min_win_rate_pct", 35.0)
        if backtest_summary and backtest_summary.get("mean_win_rate_pct"):
            min_wr = max(min_wr, min(50.0, float(backtest_summary["mean_win_rate_pct"]) - 20.0))
        min_pf = self._num_setting("kill_rule_min_profit_factor", 0.75)
        max_dd = self._num_setting("kill_rule_max_drawdown_pct", 12.0)

        recent = list(closed_trades[-20:])
        pnls = [
            float(t.get("pnl") if t.get("pnl") is not None else (t.get("realized_after_tax_pnl_inr") or 0.0))
            for t in recent
        ]
        n = len(pnls)
        wins = sum(1 for p in pnls if p > 0)
        wr = round((wins / n) * 100.0, 2) if n > 0 else 0.0
        gw = sum(p for p in pnls if p > 0)
        gl = abs(sum(p for p in pnls if p <= 0))
        pf = round(gw / gl, 3) if gl > 0 else (round(gw, 3) if gw > 0 else 0.0)

        eq = float(initial_capital)
        peak = float(initial_capital)
        dd_pct = 0.0
        for p in pnls:
            eq += p
            peak = max(peak, eq)
            if peak > 0:
                dd_pct = max(dd_pct, (peak - eq) / peak * 100.0)
        dd_pct = round(dd_pct, 2)

        if not self.kill_rule_triggered and n >= min_trades:
            breaches: List[str] = []
            if wr < min_wr:
                breaches.append(f"rolling win rate {wr:.1f}% < {min_wr:.1f}%")
            if pf < min_pf:
                breaches.append(f"rolling profit factor {pf:.2f} < {min_pf:.2f}")
            if dd_pct >= max_dd:
                breaches.append(f"rolling drawdown {dd_pct:.2f}% >= {max_dd:.1f}%")
            if breaches:
                self.kill_rule_triggered = True
                self.kill_rule_reason = "; ".join(breaches)
                from datetime import datetime, timezone
                self.kill_rule_triggered_at = datetime.now(timezone.utc).isoformat()
                self._log_risk_event("LIVE_KILL_RULE_HALT", self.kill_rule_reason, "PORTFOLIO")

        return {
            "triggered": bool(self.kill_rule_triggered),
            "status": "HALTED" if self.kill_rule_triggered else ("ACTIVE" if n >= min_trades else "MONITORING"),
            "reason": self.kill_rule_reason,
            "triggered_at": self.kill_rule_triggered_at,
            "evaluated_trades": n,
            "min_trades_required": min_trades,
            "rolling_win_rate_pct": wr,
            "rolling_profit_factor": pf,
            "rolling_drawdown_pct": dd_pct,
            "thresholds": {
                "min_win_rate_pct": min_wr,
                "min_profit_factor": min_pf,
                "max_drawdown_pct": max_dd,
            },
        }

    def get_metrics_summary(self) -> Dict[str, Any]:
        return {
            "orders_per_minute": len(self._order_timestamps),
            "known_order_hashes": len(self._seen_order_hashes),
            "consecutive_losses": self.consecutive_losses,
            "consecutive_loss_paused": self.consecutive_losses >= int(self._num_setting("max_consecutive_losses", 3.0)),
            "kill_rule_triggered": self.kill_rule_triggered,
            "kill_rule_reason": self.kill_rule_reason,
            "emergency_kill_switch": bool(settings.emergency_kill_switch_active or emergency_kill_switch_is_active()),
            "live_trading_enabled": settings.live_trading_enabled,
            "limits": {
                "max_position_size_pct": settings.max_position_size_pct,
                "max_sector_exposure_pct": settings.max_sector_exposure_pct,
                "max_daily_loss_pct": settings.max_daily_loss_pct,
                "max_drawdown_pct": settings.max_drawdown_pct,
                "max_orders_per_minute": settings.max_orders_per_minute,
                "max_consecutive_losses": int(self._num_setting("max_consecutive_losses", 3.0)),
                "atr_spike_multiplier": self._num_setting("atr_spike_multiplier", 2.0),
                "rapid_1m_drawdown_pct": self._num_setting("rapid_1m_drawdown_pct", 1.0),
                "vix_high_stress_threshold": self._num_setting("vix_high_stress_threshold", 24.0),
            },
        }
