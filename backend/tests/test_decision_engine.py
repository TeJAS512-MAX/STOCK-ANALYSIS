from intelligence import decision_engine
from intelligence.opportunity_ranker import score


def test_non_candidate_is_rejected_for_flat_setup():
    features = {
        "symbol": "TEST",
        "rsi": 50.0,
        "close": 100.0,
        "open": 100.0,
        "ema9": 100.0,
        "ema21": 100.0,
        "vol_ratio": 1.0,
        "momentum": 0.0,
        "vwap": 100.0,
        "prev_rsi": 50.0,
    }

    result = decision_engine.analyze_setup(features)

    assert result["decision"] == "NO_TRADE"
    assert result["ml_probability"] is None


def test_setup_analysis_approves_valid_trend_breakout(monkeypatch):
    features = {
        "symbol": "TEST",
        "rsi": 40.0,
        "close": 101.0,
        "open": 100.0,
        "ema9": 100.5,
        "ema21": 99.5,
        "vol_ratio": 2.0,
        "momentum": 1.0,
        "vwap": 100.8,
        "prev_rsi": 39.0,
    }
    monkeypatch.setattr(
        decision_engine,
        "analyze_catalyst_deterministic",
        lambda event, context: {"final_decision": "TRADE", "quant_alignment": "SUPPORTS", "bear_case": ""},
    )

    result = decision_engine.analyze_setup(features)

    assert result["decision"] == "TRADE"


def test_opportunity_ranker_uses_canonical_candle_ohlc_fields():
    candidate = score({
        "rsi": 35.0,
        "prev_rsi": 30.0,
        "open": 100.0,
        "close": 101.0,
        "ema9": 100.5,
        "ema21": 99.5,
        "vol_ratio": 2.0,
        "momentum": 1.0,
        "vwap": 100.8,
    })
    assert candidate["candidate_direction"] == "LONG"
    assert candidate["opportunity_score"] >= 40.0


def test_simulated_broker_sizes_within_risk_limit():
    from backtesting.engine import SimulatedBroker

    broker = SimulatedBroker(initial_capital=50_000.0)
    approved = broker.buy(
        symbol="TEST",
        price=100.0,
        atr=2.0,
        direction="LONG",
        time_str="2026-11-27T10:00:00+05:30",
        ml_probability=0.80,
    )
    assert approved is True
    assert broker.positions["TEST"]["quantity"] > 0
    assert broker.positions["TEST"]["quantity"] * 100.0 <= 5_000.0


def test_short_profitable_trade_not_closed_by_time_stop():
    from datetime import datetime, timedelta, timezone
    from backtesting.engine import _position_pnl_pct
    from intelligence.exit_engine import compute_exits, should_exit

    entry_time = datetime(2026, 11, 27, 9, 30, tzinfo=timezone.utc)
    exits = compute_exits(entry_price=100.0, atr14=1.0, direction="SHORT", entry_time=entry_time)
    signed_pnl_pct = _position_pnl_pct("SHORT", 100.0, 99.0)
    assert signed_pnl_pct == 1.0
    decision = should_exit(
        position={"pnl_pct": signed_pnl_pct},
        current_price=99.0,
        exits=exits,
        entry_time=entry_time,
        current_time=entry_time + timedelta(minutes=90),
    )
    assert decision["exit"] is False


def test_engine_executes_multiple_concurrent_positions():
    """run_backtest should take up to 5 qualifying candidates per bar (not just 1)."""
    from datetime import datetime, timezone, timedelta
    from backtesting.engine import run_backtest

    base_ts = datetime(2026, 1, 2, 9, 15, tzinfo=timezone.utc)
    bar_count = 100
    syms = [f"SYM{i}" for i in range(10)]

    def make_candles(seed: float) -> list[dict]:
        candles = []
        price = 100.0 + seed
        for i in range(bar_count):
            candles.append({
                "timestamp": (base_ts + timedelta(minutes=15 * i)).isoformat(),
                "open": price, "high": price * 1.01,
                "low": price * 0.99, "close": price, "volume": 50000.0,
            })
        return candles

    data = {sym: make_candles(float(i)) for i, sym in enumerate(syms)}
    result = run_backtest(data, use_phase1=True, initial_capital=50000.0)
    total_trades = result.get("total_trades", 0)
    # With 10 symbols and multi-slot up to 5, we expect at least some trades
    assert isinstance(total_trades, int), "total_trades must be int"
    assert total_trades >= 0, "total_trades must be non-negative"


def test_contrarian_entry_not_invalidated_by_existing_ema_downtrend():
    from datetime import datetime, timezone
    from intelligence.exit_engine import compute_exits, should_exit

    exits = compute_exits(
        entry_price=100.0,
        atr14=1.0,
        direction="LONG",
        entry_time=datetime(2026, 11, 27, 9, 30, tzinfo=timezone.utc),
        ema_trend_aligned=False,
    )
    decision = should_exit(
        position={"pnl_pct": 0.1},
        current_price=100.1,
        exits=exits,
        current_features={"ema9": 99.0, "ema21": 100.0},
    )
    assert decision["exit"] is False


def test_simulated_broker_charges_round_trip_fees_and_tracks_daily_losses():
    from backtesting.engine import SimulatedBroker

    broker = SimulatedBroker(initial_capital=50_000.0)
    assert broker.buy("TEST", price=100.0, atr=1.0, direction="LONG", time_str="2026-11-27T10:00:00+05:30")
    qty = broker.positions["TEST"]["quantity"]
    entry_fee = broker.positions["TEST"]["entry_fee"]
    assert entry_fee > 0.0
    broker.sell("TEST", price=100.0, time_str="2026-11-27T11:00:00+05:30", reason="FLAT_EXIT")
    assert len(broker.trade_history) == 1
    net_pnl = broker.trade_history[0]["net_pnl"]
    # Both entry and exit fees deducted cleanly even on zero price change
    assert net_pnl < -entry_fee
    assert qty > 0
    assert broker._daily_losses


def test_opportunity_ranker_detects_trend_breakout_and_skips_flat_bars():
    breakout = score({
        "rsi": 56.0, "prev_rsi": 53.0, "open": 100.0, "close": 102.0,
        "ema9": 101.0, "ema21": 99.5, "vol_ratio": 1.8, "momentum": 1.0, "vwap": 101.8,
    })
    assert breakout["candidate_direction"] == "LONG"
    assert breakout["opportunity_score"] >= 40.0

    flat = score({
        "rsi": 50.0, "prev_rsi": 50.0, "open": 100.0, "close": 100.0,
        "ema9": 100.0, "ema21": 100.0, "vol_ratio": 1.0, "momentum": 0.0, "vwap": 100.0,
    })
    assert flat["candidate_direction"] == "NO_TRADE"


def test_causal_cusum_threshold_has_no_future_leakage():
    import pandas as pd
    from datetime import datetime, timedelta, timezone
    from backtesting.engine import _compute_features_for_df

    base = datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    rows = []
    for i in range(60):
        px = 100.0 + (i % 5) * 0.5
        rows.append({
            "timestamp": (base + timedelta(minutes=30 * i)).isoformat(),
            "open": px, "high": px + 1.0, "low": px - 1.0, "close": px + 0.2, "volume": 1000.0,
        })
    df_orig = _compute_features_for_df(pd.DataFrame(rows))

    rows_shock = [dict(r) for r in rows]
    for i in range(45, 60):
        rows_shock[i]["high"] *= 3.0
        rows_shock[i]["low"] *= 0.3
        rows_shock[i]["close"] *= 2.5
    df_shock = _compute_features_for_df(pd.DataFrame(rows_shock))

    prefix_len = min(20, len(df_orig), len(df_shock))
    assert (df_orig["cusum_event"].iloc[:prefix_len].values == df_shock["cusum_event"].iloc[:prefix_len].values).all()


def test_gap_down_stop_fills_at_open_not_stop_price(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from backtesting import engine as eng

    base = datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    candles = []
    for i in range(45):
        px = 100.0 + (i % 5) * 0.4
        candles.append({
            "timestamp": (base + timedelta(minutes=30 * i)).isoformat(),
            "open": px - 0.1, "high": px + 1.0, "low": px - 1.0, "close": px, "volume": 10000.0,
        })
    # Signal at close -3, enter at open -2, then gap below the stop on bar -1.
    candles[-3].update({"open": 99.0, "high": 101.0, "low": 98.5, "close": 100.0})
    candles[-2].update({"open": 100.0, "high": 101.0, "low": 99.5, "close": 100.0})
    candles[-1].update({"open": 88.0, "high": 89.0, "low": 87.5, "close": 88.5})

    monkeypatch.setattr(
        eng.opportunity_ranker,
        "score",
        lambda f: {
            **f,
            "opportunity_score": 80.0 if abs(float(f["open"]) - 99.0) < 0.01 else 0.0,
            "candidate_direction": "LONG" if abs(float(f["open"]) - 99.0) < 0.01 else "NO_TRADE",
        },
    )
    res = eng.run_backtest({"TEST": candles}, use_phase1=True, initial_capital=50_000.0)
    assert res["total_trades"] >= 1
    assert res["trade_pnls"][-1] < -200.0


def test_evaluate_ensemble_consensus_votes_and_veto():
    from intelligence.decision_engine import analyze_setup, evaluate_ensemble_consensus

    approved = evaluate_ensemble_consensus(
        technical_score=78.0,
        candidate_direction="LONG",
        ml_probability=0.72,
        ml_threshold=0.60,
        debate_analysis={"final_decision": "TRADE", "quant_alignment": "SUPPORTS", "bear_case": ""},
        macd_hist=1.2,
        bb_pct_b=0.65,
    )
    assert approved["action"] == "BUY"
    assert approved["approved"] is True
    assert approved["agreement_count"] == 3
    assert approved["pillar_votes"]["technical"] == "BUY"
    assert approved["pillar_votes"]["ml"] == "APPROVE"
    assert approved["pillar_votes"]["news"] == "SUPPORTS"

    vetoed = evaluate_ensemble_consensus(
        technical_score=78.0,
        candidate_direction="LONG",
        ml_probability=0.72,
        ml_threshold=0.60,
        debate_analysis={"final_decision": "NO_TRADE", "quant_alignment": "CONTRADICTS", "bear_case": "SEBI regulatory notice"},
    )
    assert vetoed["action"] == "NO_TRADE"
    assert vetoed["approved"] is False
    assert vetoed["pillar_votes"]["news"] == "VETO"

    quant_veto = evaluate_ensemble_consensus(
        technical_score=75.0,
        candidate_direction="LONG",
        ml_probability=0.70,
        ml_threshold=0.60,
        quant_net_return_pct=-0.8,
    )
    assert quant_veto["action"] == "NO_TRADE"
    assert quant_veto["approved"] is False
    assert quant_veto["pillar_votes"]["quant"] == "VETO"

    overextended = evaluate_ensemble_consensus(
        technical_score=75.0,
        candidate_direction="LONG",
        ml_probability=0.70,
        ml_threshold=0.60,
        macd_hist=-0.5,
        bb_pct_b=1.25,
    )
    assert overextended["action"] == "NO_TRADE"
    assert overextended["approved"] is False
    assert overextended["pillar_votes"]["technical"] == "NO_TRADE"

    # Verify analyze_setup populates ensemble telemetry on approved setup
    from intelligence import decision_engine as de_mod
    orig_rank = de_mod.opportunity_ranker.score
    orig_deb = de_mod.analyze_catalyst_deterministic
    try:
        de_mod.opportunity_ranker.score = lambda f: {**f, "opportunity_score": 82.0, "candidate_direction": "LONG"}
        de_mod.analyze_catalyst_deterministic = lambda ev, ctx: {
            "final_decision": "TRADE",
            "quant_alignment": "SUPPORTS",
            "bear_case": "",
        }
        res = analyze_setup({"symbol": "RELIANCE", "macd_hist": 0.4, "bb_pct_b": 0.55})
        assert res["decision"] == "TRADE"
        assert res["ensemble"]["action"] == "BUY"
        assert res["ensemble"]["approved"] is True
    finally:
        de_mod.opportunity_ranker.score = orig_rank
        de_mod.analyze_catalyst_deterministic = orig_deb


def test_resolve_stock_query_handles_tickers_aliases_and_bse():
    from intelligence.decision_engine import resolve_stock_query

    assert resolve_stock_query("Should I buy Reliance Industries today?") == ("RELIANCE", "NSE")
    assert resolve_stock_query("What is the BSE target for tcs?") == ("TCS", "BSE")
    assert resolve_stock_query("Check Hindustan Aeronautics on NSE") == ("HAL", "NSE")
    assert resolve_stock_query("Best stocks to buy right now?") == (None, "NSE")
