from datetime import datetime, timezone

import pytest

from services.quote_validation import current_daily_score
from trading.bot_engine import AITradingEngine, _trading_sessions_elapsed
from trading import paper_coordinator as pc


def test_december_holiday_cutoff():
    now = datetime(2026, 12, 28, 4, tzinfo=timezone.utc)
    assert current_daily_score("2026-12-24T00:00:00+05:30", now=now)
    assert not current_daily_score("2026-12-23T00:00:00+05:30", now=now)
    assert _trading_sessions_elapsed("2026-12-06T02:56:06+00:00", now) == 15


@pytest.mark.asyncio
async def test_paper_neural_entry_gate(monkeypatch):
    from intelligence.event_radar import event_radar
    monkeypatch.setattr(event_radar, "fetch_recent_events", lambda *a, **k: [])
    row = dict(symbol="PNB", last_close=100., predicted_15d_net_pct=1.5, direction="LONG")
    scores = {"all_ranked": [row]}
    engine = AITradingEngine()
    allocation = dict(equity=100000., manual=[])
    for signals, decision in [((1., 1.), "BUY"), ((-1., 1.), "HOLD"),
                              ((1., -1.), "HOLD"), ((-1., -1.), "HOLD")]:
        forecasts = dict(lstm=[0, 0, 0, signals[0]], transformer=[0, 0, 0, signals[1]])
        monkeypatch.setattr(pc, "neural_snapshot", lambda _: {"PNB": {"forecasts": forecasts}})
        votes, _ = await pc.review(engine, scores, [], allocation, preview=True)
        assert votes[0]["decision"] == decision
        assert votes[0]["neural"]["joint_veto"] == (max(signals) < 0)
    monkeypatch.setattr(pc, "neural_snapshot", lambda _: {})
    votes, _ = await pc.review(engine, scores, [], allocation, preview=False)
    assert votes[0]["decision"] == "HOLD" and "error" in votes[0]


def test_manual_shares_are_never_adopted():
    account, positions = pc.paper_account({"cash": 300}, [
        dict(symbol="PNB", quantity=2, current_price=100),
        dict(symbol="RELIANCE", quantity=60, current_price=1200),
    ], {"tranches": [{"status":"open","positions":[dict(symbol="PNB",suggested_qty=1)]}]})
    assert account["manual"] == ["RELIANCE"] and account["mismatches"] == ["PNB"]
    assert len(positions) == 1 and account["equity"] == 500

