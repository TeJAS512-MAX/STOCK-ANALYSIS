"""
tests/test_paper_trading.py — Paper broker and trading engine tests.
"""

from __future__ import annotations

import pytest
from services.quote_validation import prior_weekday

from trading.paper_broker import PaperBroker


@pytest.mark.asyncio
async def test_default_paper_account_starts_with_50000_inr() -> None:
    broker = PaperBroker()

    account = await broker.get_account()

    assert account["initial_capital"] == 50_000.0
    assert account["cash"] == 50_000.0
    assert account["currency"] == "INR"


@pytest.fixture
def broker() -> PaperBroker:
    return PaperBroker(initial_capital=1_000_000.0)


@pytest.mark.asyncio
async def test_initial_account_state(broker: PaperBroker) -> None:
    account = await broker.get_account()
    assert account["cash"] == 1_000_000.0
    assert account["total_equity"] == 1_000_000.0
    assert account["is_paper"] is True
    assert account["currency"] == "INR"


@pytest.mark.asyncio
async def test_buy_order_reduces_cash(broker: PaperBroker) -> None:
    result = await broker.place_order(
        ticker="TCS", direction="BUY", quantity=10, order_type="MARKET", price=4000.0
    )
    assert result["status"] == "FILLED"
    assert result["is_paper"] is True

    account = await broker.get_account()
    # Cash reduced by notional + commission + slippage
    assert account["cash"] < 1_000_000.0
    assert account["cash"] > 900_000.0  # shouldn't have spent too much


@pytest.mark.asyncio
async def test_sell_without_position_rejected(broker: PaperBroker) -> None:
    result = await broker.place_order(
        ticker="INFY", direction="SELL", quantity=10, order_type="MARKET", price=1500.0
    )
    assert result["status"] == "REJECTED"
    assert "Insufficient position" in result["rejection_reason"]


@pytest.mark.asyncio
async def test_buy_then_sell_position_closes(broker: PaperBroker) -> None:
    # Buy 10 shares
    await broker.place_order("WIPRO", "BUY", 10, "MARKET", price=500.0)
    positions_before = await broker.get_positions()
    assert len(positions_before) == 1
    assert positions_before[0]["symbol"] == "WIPRO"
    assert positions_before[0]["ticker"] == "WIPRO"

    # Sell all 10 shares
    await broker.place_order("WIPRO", "SELL", 10, "MARKET", price=550.0)
    positions_after = await broker.get_positions()
    assert len(positions_after) == 0  # Position closed


@pytest.mark.asyncio
async def test_updated_market_price_is_used_for_open_position(broker: PaperBroker) -> None:
    await broker.place_order("NSE_EQ|INE467B01029", "BUY", 10, "MARKET", price=4000.0)
    broker.update_price("NSE_EQ|INE467B01029", 4100.0)

    positions = await broker.get_positions()
    assert positions[0]["ticker"] == "NSE_EQ|INE467B01029"
    assert positions[0]["current_price"] == 4100.0


@pytest.mark.asyncio
async def test_insufficient_cash_rejected(broker: PaperBroker) -> None:
    # Try to buy 3000 shares at 2500 = 7.5M > 1M initial capital
    result = await broker.place_order("RELIANCE", "BUY", 3000, "MARKET", price=2500.0)
    assert result["status"] == "REJECTED"
    assert "cash" in result["rejection_reason"].lower()


@pytest.mark.asyncio
async def test_slippage_applied_to_buy(broker: PaperBroker) -> None:
    result = await broker.place_order("HDFC", "BUY", 1, "MARKET", price=1000.0)
    assert result["status"] == "FILLED"
    # Fill price must be slightly above requested (slippage on buy)
    assert result["fill_price"] >= 1000.0


@pytest.mark.asyncio
async def test_slippage_applied_to_sell(broker: PaperBroker) -> None:
    await broker.place_order("HDFC", "BUY", 5, "MARKET", price=1000.0)
    result = await broker.place_order("HDFC", "SELL", 5, "MARKET", price=1000.0)
    assert result["status"] == "FILLED"
    # Fill price must be slightly below requested (slippage on sell)
    assert result["fill_price"] <= 1000.0


@pytest.mark.asyncio
async def test_commission_is_deducted(broker: PaperBroker) -> None:
    result = await broker.place_order("BAJAJ", "BUY", 10, "MARKET", price=8000.0)
    assert result["commission"] > 0


@pytest.mark.asyncio
async def test_fills_are_recorded(broker: PaperBroker) -> None:
    await broker.place_order("TATASTEEL", "BUY", 5, "MARKET", price=150.0)
    fills = broker.get_fills()
    assert len(fills) == 1
    assert fills[0]["ticker"] == "TATASTEEL"


@pytest.mark.asyncio
async def test_invalid_direction_rejected(broker: PaperBroker) -> None:
    result = await broker.place_order("TCS", "HOLD", 10, "MARKET", price=4000.0)
    assert result["status"] == "REJECTED"


@pytest.mark.asyncio
async def test_zero_quantity_rejected(broker: PaperBroker) -> None:
    result = await broker.place_order("TCS", "BUY", 0, "MARKET", price=4000.0)
    assert result["status"] == "REJECTED"


@pytest.mark.asyncio
async def test_short_position_pnl_pct_is_positive_when_price_drops(broker: PaperBroker) -> None:
    broker._positions["TEST_SHORT"] = {
        "ticker": "TEST_SHORT",
        "direction": "SHORT",
        "quantity": 10,
        "avg_entry_price": 100.0,
        "last_price": 95.0,
    }
    positions = await broker.get_positions()
    assert len(positions) == 1
    assert positions[0]["pnl"] == pytest.approx(50.0)
    assert positions[0]["pnl_pct"] == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_cnc_delivery_order_charges_brokerage_stt_and_dp_once_per_day() -> None:
    b = PaperBroker(initial_capital=50_000.0)
    buy_res = await b.place_order("INFY", "BUY", 4, "MARKET", price=1500.0, tag="swing_15d_cnc_auto")
    assert buy_res["status"] == "FILLED"
    assert buy_res["delivery_cnc"] is True
    assert buy_res["dp_charge"] == 0.0
    assert buy_res["charges_breakdown"]["brokerage"] == pytest.approx(20.0, abs=0.01)
    assert buy_res["charges_breakdown"]["stt"] > 5.0

    # Sell 2 shares -> deducts CDSL DP fee (Rs.23.60) + sell brokerage + STT + pro-rated buy fee
    sell1 = await b.place_order("INFY", "SELL", 2, "MARKET", price=1550.0, tag="swing_15d_cnc_exit")
    assert sell1["status"] == "FILLED"
    assert sell1["dp_charge"] == pytest.approx(23.60, abs=0.01)

    # Sell remaining 2 shares on same IST day -> no duplicate DP charge
    sell2 = await b.place_order("INFY", "SELL", 2, "MARKET", price=1550.0, tag="swing_15d_cnc_exit")
    assert sell2["status"] == "FILLED"
    assert sell2["dp_charge"] == 0.0

    acct = await b.get_account()
    assert acct["total_dp_charges"] == pytest.approx(23.60, abs=0.01)
    # Closed cash delta must reconcile cleanly with sum of net realized P&Ls
    net_realized = sell1["realized_pnl"] + sell2["realized_pnl"]
    assert (acct["total_equity"] - 50_000.0) == pytest.approx(net_realized, abs=0.08)


@pytest.mark.asyncio
async def test_cnc_cost_hurdle_guard_skips_uneconomic_micro_ticket(qualifying_neural_inputs, monkeypatch, tmp_path) -> None:
    from intelligence import readiness, swing_alpha
    from trading import bot_engine

    ledger_path = tmp_path / "swing_cost_ledger.json"
    monkeypatch.setattr(swing_alpha, "SWING_PAPER_LEDGER_PATH", ledger_path)
    monkeypatch.setattr(readiness, "get_readiness_snapshot", lambda: {"swing_oos_ready": True})

    async def q_fn(sym: str):
        from datetime import datetime, timezone
        return {"symbol": sym, "ltp": 1900.0, "close": 1900.0, "timestamp": datetime.now(timezone.utc).isoformat(),
                "best_bid": 1899.5, "best_ask": 1900.5, "bid_qty": 50, "ask_qty": 50}

    monkeypatch.setattr(bot_engine, "get_live_quote", q_fn)
    monkeypatch.setattr(
        swing_alpha,
        "score_latest_swing_universe",
        lambda capital, total_allocation_pct=None, **kwargs: {
            "status": "ok",
            "as_of": f"{prior_weekday()}T00:00:00+05:30",
            "nifty_above_sma200": True,
            "all_ranked": [
                {
                    "symbol": "TCS",
                    "rank": 1,
                    "sector": "IT",
                    "direction": "LONG",
                    "core_eligible": True,
                    "last_close": 1900.0,
                    "suggested_budget_inr": 2000.0,  # Includes room for entry slippage.
                    "predicted_15d_gross_pct": 1.8,
                    "predicted_15d_net_pct": 1.48,
                    "rsi14": 52.0,
                }
            ],
        },
    )

    eng = bot_engine.AITradingEngine()
    eng.broker = PaperBroker(initial_capital=50_000.0)  # A larger order would fit, but must not be substituted.
    res = await eng.run_single_cycle(auto_strategy="swing_cnc")
    assert res["swing_summary"]["entered"] == []
    assert len(res["swing_summary"].get("skipped_cost", [])) == 1


def test_nse_swing_session_and_holiday_quote_guards() -> None:
    from datetime import datetime
    import zoneinfo
    from trading.bot_engine import _is_nse_swing_session_open, _is_quote_from_today_ist

    ist = zoneinfo.ZoneInfo("Asia/Kolkata")
    mon_open = datetime(2026, 11, 30, 10, 15, tzinfo=ist)
    mon_close = datetime(2026, 11, 30, 15, 35, tzinfo=ist)
    sat_open = datetime(2026, 11, 28, 11, 0, tzinfo=ist)

    assert _is_nse_swing_session_open(mon_open) is True
    assert _is_nse_swing_session_open(mon_close) is False
    assert _is_nse_swing_session_open(sat_open) is False
    assert _is_quote_from_today_ist("2026-11-30T10:05:00+05:30", mon_open) is True
    assert _is_quote_from_today_ist("2026-11-29T15:30:00+05:30", mon_open) is False


def test_resolve_swing_paper_tranche_respects_realized_pnls_after_fees(monkeypatch, tmp_path) -> None:
    from intelligence import swing_alpha

    ledger_path = tmp_path / "ledger.json"
    monkeypatch.setattr(swing_alpha, "SWING_PAPER_LEDGER_PATH", ledger_path)
    swing_alpha.record_swing_paper_tranche(
        recommendations=[
            {
                "symbol": "ETERNAL",
                "sector": "CONSUMER",
                "last_close": 400.0,
                "predicted_15d_net_pct": 1.8,
                "suggested_qty": 1,
                "suggested_budget_inr": 0.0,
            }
        ],
        as_of="2026-11-30",
        capital=20_000.0,
    )
    ledger = swing_alpha._load_ledger()
    tid = ledger["tranches"][0]["tranche_id"]
    # Even though exit price > entry price (408 > 400), after DP/brokerage net PnL is negative
    resolved = swing_alpha.resolve_swing_paper_tranche(tid, {"ETERNAL": 408.0}, realized_pnls={"ETERNAL": -18.5})
    assert resolved["positions"][0]["result"] == "loss"
    assert resolved["positions"][0]["realized_pnl_inr"] == -18.5
    assert resolved["summary"]["net_pnl_inr"] == -18.5
