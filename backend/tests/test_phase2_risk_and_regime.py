"""Phase 2 tests: RiskManager streak cooldown, ATR/VIX adaptive sizing, 1m rapid drawdown kill switch, and bot integration."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from core.exceptions import EmergencyKillSwitchActiveError
from risk.risk_manager import RiskManager


def _valid_trade_params(**overrides) -> dict:
    base = {
        "ticker": "RELIANCE",
        "direction": "BUY",
        "quantity": 10.0,
        "price": 1300.0,
        "portfolio_equity": 1_000_000.0,
        "portfolio_positions": {},
        "portfolio_cash": 500_000.0,
        "portfolio_drawdown": 0.01,
        "sector": "ENERGY_POWER",
        "sector_current_pct": 5.0,
        "daily_realised_loss_pct": 0.4,
        "price_age_seconds": 3.0,
        "is_live": False,
    }
    base.update(overrides)
    return base


def test_consecutive_loss_streak_pauses_entries_but_allows_exits() -> None:
    rm = RiskManager()
    assert rm.consecutive_losses == 0

    rm.record_trade_outcome(-120.0)
    rm.record_trade_outcome(-85.0)
    assert rm.consecutive_losses == 2
    assert rm.evaluate_trade(**_valid_trade_params()).approved is True

    # 3rd loss hits default limit -> pauses new entries
    rm.record_trade_outcome(-50.0)
    assert rm.consecutive_losses == 3
    blocked = rm.evaluate_trade(**_valid_trade_params())
    assert blocked.approved is False
    assert any("CONSECUTIVE_LOSS_PAUSE" in r for r in blocked.reasons)

    # Risk-reducing exit order remains permitted
    exit_ok = rm.evaluate_trade(**_valid_trade_params(direction="SELL", is_exit=True))
    assert exit_ok.approved is True

    # A profitable outcome clears the streak
    rm.record_trade_outcome(240.0)
    assert rm.consecutive_losses == 0
    assert rm.evaluate_trade(**_valid_trade_params()).approved is True


def test_atr_spike_and_high_vix_halve_approved_quantity() -> None:
    rm = RiskManager()

    # Normal/moderate VIX (< 24) and normal ATR -> full quantity (validated: keeps bull-rally alpha)
    normal = rm.evaluate_trade(
        **_valid_trade_params(quantity=10.0, current_atr=18.0, baseline_atr=15.0, india_vix=19.5)
    )
    assert normal.approved is True
    assert normal.approved_quantity == 10.0
    assert normal.risk_metrics["volatility_scale"] == 1.0

    # ATR > 2x baseline -> 0.5x scaling (10 -> 5)
    atr_spike = rm.evaluate_trade(
        **_valid_trade_params(quantity=10.0, current_atr=32.0, baseline_atr=15.0, india_vix=14.0)
    )
    assert atr_spike.approved is True
    assert atr_spike.approved_quantity == 5.0
    assert atr_spike.risk_metrics["volatility_scale"] == 0.5

    # High-stress VIX >= 24 -> 0.5x scaling (8 -> 4)
    vix_stress = rm.evaluate_trade(**_valid_trade_params(quantity=8.0, india_vix=26.4))
    assert vix_stress.approved is True
    assert vix_stress.approved_quantity == 4.0

    # Micro 1-share order gets blocked cleanly instead of rounding up above risk budget
    tiny = rm.evaluate_trade(**_valid_trade_params(quantity=1.0, india_vix=26.4))
    assert tiny.approved is False
    assert any("VOLATILITY_SCALED_ZERO" in r for r in tiny.reasons)


def test_rapid_1m_drawdown_triggers_kill_switch() -> None:
    from risk import risk_manager as rm_mod

    rm = RiskManager()
    orig_flag = rm_mod.settings.emergency_kill_switch_active
    try:
        object.__setattr__(rm_mod.settings, "emergency_kill_switch_active", False)
        tripped1, drop1 = rm.check_rapid_drawdown(100_000.0, clock_now=100.0)
        assert tripped1 is False and drop1 == 0.0

        # 0.6% dip within 60s -> stays clear
        tripped2, drop2 = rm.check_rapid_drawdown(99_400.0, clock_now=120.0)
        assert tripped2 is False and 0.59 <= drop2 <= 0.61

        # 1.25% dip within 60s -> triggers emergency kill switch
        tripped3, drop3 = rm.check_rapid_drawdown(98_750.0, clock_now=145.0)
        assert tripped3 is True and drop3 > 1.0
        with pytest.raises(EmergencyKillSwitchActiveError):
            rm.evaluate_trade(**_valid_trade_params())
    finally:
        object.__setattr__(rm_mod.settings, "emergency_kill_switch_active", orig_flag)


def test_bot_engine_exposes_risk_telemetry_and_records_outcomes(monkeypatch) -> None:
    from trading.bot_engine import AITradingEngine

    eng = AITradingEngine()
    eng._latest_market_regime = {"status": "ok", "india_vix": 15.06, "pcr": 0.91}
    eng._record_closed_trade_learning(
        symbol="RELIANCE",
        regime="trending",
        realized_pnl=-150.0,
        notional=15_000.0,
        strategy="swing_cnc",
    )
    assert eng.consecutive_losses == 1
    assert eng.risk_manager.consecutive_losses == 1

    perf = eng.get_performance_metrics()
    assert "risk_telemetry" in perf
    assert perf["risk_telemetry"]["consecutive_losses"] == 1
    assert perf["market_regime"]["india_vix"] == 15.06
