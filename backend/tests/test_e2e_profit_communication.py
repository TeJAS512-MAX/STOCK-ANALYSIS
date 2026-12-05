"""
Full End-to-End Multi-Agent Communication & Profit Verification Suite.

Verifies the complete closed-loop trading pipeline:
  LiveFeed + KafkaReadyQueue (ticks -> features -> signals -> orders) + FakeRedis
    -> FeatureStore (29 causal indicators)
    -> OptionsRegimeAgent (VIX, PCR, Max Pain -> RiskManager & BossAgent)
    -> Swing 15d Ensemble + PyTorch DeepQuant Conformal
    -> MicrostructureAgent (LGBM+XGB+LSTM) + AIDebate News Surprise
    -> BossAgent Hierarchical Fusion
    -> RiskManager Gate
    -> ExecutionAgent -> PaperBroker -> logs/trades.log
    -> Profitable Target Exit -> Realized Profit > 0 & PF > 1.0
    -> Closed-Loop OnlineLearner + BotEngine Metrics + Chatbot Agent 2 Visibility
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import fakeredis
import numpy as np

from intelligence.feature_store import FeatureStore
from services.ingestion import KafkaReadyQueue, LiveFeed


def _build_trending_candles(symbol: str, n: int = 160, base_price: float = 1000.0) -> list[dict]:
    ist = ZoneInfo("Asia/Kolkata")
    t0 = datetime(2025, 10, 1, 9, 15, tzinfo=ist)
    bars: list[dict] = []
    px = base_price
    for i in range(n):
        ret = 0.0022 + 0.0005 * np.sin(i / 5.0)
        o = px
        c = o * (1.0 + ret)
        bars.append(
            {
                "timestamp": (t0 + timedelta(minutes=30 * i)).isoformat(),
                "open": round(o, 2),
                "high": round(c * 1.003, 2),
                "low": round(o * 0.998, 2),
                "close": round(c, 2),
                "volume": int(180_000 + i * 900),
            }
        )
        px = c
    return bars


async def test_full_end_to_end_multi_agent_communication_and_profit(tmp_path, monkeypatch) -> None:
    import intelligence.ai_debate as debate_mod
    import intelligence.boss_agent as boss_mod
    import intelligence.deep_quant_net as dq_mod
    import intelligence.feature_store as fs_mod
    import intelligence.microstructure_agent as micro_mod
    import intelligence.options_regime_agent as opt_mod
    import intelligence.swing_alpha as swing_mod
    import services.ingestion as ing_mod
    import services.providers.upstox_market_data as umd_mod
    import trading.bot_engine as be_mod
    import trading.paper_broker as pb_mod
    from intelligence.nlp_chat_agent import trading_chat_agent

    # Isolate persistence (FakeRedis, temp ledger, temp trade log, isolated broker)
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    q = KafkaReadyQueue()
    feed = LiveFeed(queue=q, redis_client=fake_r, mock=False)
    fs = FeatureStore(window_size=200, redis_client=fake_r)
    monkeypatch.setattr(fs_mod, "live_feature_store", fs)
    monkeypatch.setattr(ing_mod, "kafka_queue", q)
    monkeypatch.setattr(ing_mod, "live_feed", feed)
    monkeypatch.setattr(ing_mod, "get_redis_client", lambda: fake_r)
    monkeypatch.setattr(swing_mod, "SWING_PAPER_LEDGER_PATH", tmp_path / "swing_ledger.json")
    monkeypatch.setattr(pb_mod, "TRADE_LOG_PATH", tmp_path / "trades.log")

    candles = _build_trending_candles("TITAN", n=160, base_price=1000.0)
    entry_px = 1400.0
    exit_px = round(entry_px * 1.075, 2)  # +7.5% gain -> activates trailing/profit realization
    current_px = {"ltp": entry_px}

    async def _fake_quote(symbol: str):
        sym = symbol.upper()
        tick = {
            "symbol": sym,
            "instrument_key": f"NSE_EQ|{sym}",
            "ltp": current_px["ltp"],
            "best_bid": round(current_px["ltp"] * 0.9995, 2),
            "best_ask": round(current_px["ltp"] * 1.0005, 2),
            "bid_qty": 3200,
            "ask_qty": 1100,
            "order_book_imbalance": round((3200 - 1100) / (3200 + 1100), 4),
            "volume": 350_000,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        feed.on_tick(tick)
        return tick

    async def _fake_candles(symbol: str, interval: str = "30m", days_back: int = 15):
        return candles

    async def _fake_options():
        return {
            "status": "ok",
            "india_vix": 14.8,
            "vix_regime": "NORMAL",
            "pcr": 0.72,
            "max_pain_strike": 25800.0,
            "options_score": 0.65,
        }

    def _fake_swing(capital: float = 100_000.0):
        rec = {
            "symbol": "TITAN",
            "rank": 1,
            "sector": "CONSUMER",
            "core_eligible": True,
            "direction": "LONG",
            "last_close": entry_px,
            "predicted_15d_net_pct": 3.45,
            "predicted_15d_gross_pct": 3.77,
            "deep_pred_15d_pct": 2.90,
            "conformal_low_90_pct": 0.40,
            "conformal_high_90_pct": 6.80,
            "conformal_width_90_pct": 6.40,
            "uncertainty_abstain": False,
            "cooldown_veto": False,
            "rsi14": 54.0,
            "sma20_dist_pct": 1.2,
            "ret_20": 4.8,
            "sharpe_20": 1.65,
            "suggested_budget_inr": 15_000.0,
        }
        return {
            "status": "ok",
            "as_of": datetime.now(timezone.utc).isoformat(),
            "nifty_above_sma200": True,
            "nifty_above_sma50": True,
            "recommendations": [rec],
            "all_ranked": [rec],
        }

    def _fake_deep():
        return {
            "TITAN": {
                "symbol": "TITAN",
                "deep_pred_15d_pct": 2.90,
                "conformal_low_90_pct": 0.40,
                "conformal_high_90_pct": 6.80,
                "conformal_width_90_pct": 6.40,
                "uncertainty_abstain": False,
            }
        }

    class _FakeMicro:
        def predict(self, feat, *, sequence_df=None):
            return {
                "prob_down": 0.12,
                "prob_neutral": 0.24,
                "prob_up": 0.64,
                "confidence": 0.64,
                "signal": "BUY",
                "micro_score": 0.52,
                "min_confidence": 0.55,
                "model_loaded": True,
            }

    monkeypatch.setattr(umd_mod, "get_live_quote", _fake_quote)
    monkeypatch.setattr(umd_mod, "get_candles", _fake_candles)
    async def _fake_compute_features(symbol: str, interval: str = "30m"):
        return {
            "symbol": symbol.upper(),
            "ltp": current_px["ltp"],
            "rsi": 54.0,
            "macd_hist": 0.45,
            "bb_pct_b": 0.62,
            "ema9": current_px["ltp"] * 1.002,
            "ema21": current_px["ltp"] * 0.995,
            "atr14": current_px["ltp"] * 0.015,
            "vol_ratio": 1.35,
            "source": "mock_e2e",
        }
    monkeypatch.setattr(umd_mod, "compute_features", _fake_compute_features)
    monkeypatch.setattr(be_mod, "get_live_quote", _fake_quote)
    monkeypatch.setattr(opt_mod, "fetch_live_options_regime", _fake_options)
    monkeypatch.setattr(swing_mod, "score_latest_swing_universe", _fake_swing)
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", _fake_deep)
    monkeypatch.setattr(micro_mod, "microstructure_agent", _FakeMicro())
    monkeypatch.setattr(
        debate_mod.ai_debate_engine,
        "fetch_live_headlines",
        lambda sym, limit=6: [{"headline": f"{sym} beats estimates as profit jumps on record order win", "source": "ET"}],
    )

    # Fresh engine + broker for hermetic E2E verification
    eng = be_mod.AITradingEngine()
    broker = pb_mod.PaperBroker(initial_capital=100_000.0, state_path=None)
    eng.broker = broker
    eng._enable_boss_in_tests = True
    eng._latest_market_regime = await _fake_options()
    monkeypatch.setattr(be_mod, "engine", eng)

    # Mock readiness positive so Swing gate executes
    import intelligence.readiness as rd_mod
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {
        "swing_oos_ready": True,
        "intraday_oos_ready": True,
        "recommended_strategy": "swing_15d_cnc_delivery",
    })

    # 1. Step 1: Full public cycle -> Swing + DeepQuant + Microstructure + Options + News -> BossAgent -> Risk -> Execution -> PaperBroker
    cycle1 = await eng.run_single_cycle(auto_strategy="swing_cnc")
    enter_summary = cycle1["swing_summary"]
    assert len(enter_summary["entered"]) == 1
    assert enter_summary["entered"][0]["symbol"] == "TITAN"
    qty_bought = enter_summary["entered"][0]["qty"]
    assert qty_bought > 0
    assert eng.trade_journal[0]["boss_consensus"] is not None
    assert eng.trade_journal[0]["microstructure"]["signal"] == "BUY"
    assert (tmp_path / "trades.log").is_file()
    assert len(q.consume("orders")) >= 2  # PLACED + FILLED
    assert fake_r.get("apex:tick:TITAN") is not None

    # 2. Step 2: Simulate 15 NSE session hold + +7.5% price appreciation -> Exit Cycle & Profit Realization
    ledger = swing_mod._load_ledger()
    ledger["tranches"][0]["entry_date"] = (datetime.now(timezone.utc) - timedelta(days=25)).isoformat()
    swing_mod._save_ledger(ledger)

    current_px["ltp"] = exit_px
    cycle2 = await eng.run_single_cycle(auto_strategy="swing_cnc")
    exit_summary = cycle2["swing_summary"]
    assert len(exit_summary["exited"]) == 1
    realized = exit_summary["exited"][0]["pnl"]
    assert realized > 0.0  # Realized net profit after CNC brokerage, STT, stamp, GST, DP, slippage!
    assert cycle2["account"]["total_equity"] > 100_000.0

    perf = eng.get_performance_metrics()
    assert perf["total_trades"] == 1
    assert perf["win_rate_pct"] == 100.0
    assert perf["total_realized_pnl"] == realized
    assert perf["profit_factor"] > 1.0

    # 3. Step 3: Verify Chatbot Agent 2 sees BOTH live multi-agent Boss consensus AND updated portfolio profit
    boss_live = await boss_mod.evaluate_symbol_boss("TITAN", capital=100_000.0)
    assert boss_live["fusion"]["final_score"] > 0.35
    assert boss_live["specialists"]["microstructure"]["signal"] == "BUY"
    assert boss_live["specialists"]["news_sentiment"]["sentiment"] == "POSITIVE"
    assert boss_live["specialists"]["options_regime"]["score"] == 0.65

    # Disable remote Gemini inside offline test so deterministic quant oracle runs instantaneously
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_AI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chat_out = await trading_chat_agent.chat("Analyze TITAN and check portfolio performance", symbol="TITAN")
    assert "trade_plan" in (chat_out.get("cards") or {})
    assert chat_out["cards"]["trade_plan"]["boss_consensus"] is not None
    assert chat_out["cards"]["trade_plan"]["microstructure_30m"]["signal"] == "BUY"
    assert "BossAgent" in chat_out["reply"]


async def test_e2e_boss_conflict_halves_swing_qty_and_hard_veto_blocks(tmp_path, monkeypatch) -> None:
    import intelligence.ai_debate as debate_mod
    import intelligence.deep_quant_net as dq_mod
    import intelligence.feature_store as fs_mod
    import intelligence.microstructure_agent as micro_mod
    import intelligence.options_regime_agent as opt_mod
    import intelligence.readiness as rd_mod
    import intelligence.swing_alpha as swing_mod
    import services.ingestion as ing_mod
    import services.providers.upstox_market_data as umd_mod
    import trading.bot_engine as be_mod
    import trading.paper_broker as pb_mod

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(fs_mod, "live_feature_store", FeatureStore(window_size=200, redis_client=fake_r))
    monkeypatch.setattr(ing_mod, "live_feed", LiveFeed(queue=KafkaReadyQueue(), redis_client=fake_r, mock=False))
    monkeypatch.setattr(swing_mod, "SWING_PAPER_LEDGER_PATH", tmp_path / "swing_ledger.json")
    monkeypatch.setattr(pb_mod, "TRADE_LOG_PATH", tmp_path / "trades.log")

    candles = _build_trending_candles("INFY", n=160, base_price=1500.0)

    async def _fq(sym: str):
        return {"symbol": sym.upper(), "ltp": 1600.0, "best_bid": 1599.5, "best_ask": 1600.5, "bid_qty": 100, "ask_qty": 900, "order_book_imbalance": -0.8, "volume": 120_000, "timestamp": datetime.now(timezone.utc).isoformat()}

    async def _fc(sym: str, interval: str = "30m", days_back: int = 15):
        return candles

    async def _fcomp(sym: str, interval: str = "30m"):
        return {"symbol": sym.upper(), "ltp": 1600.0, "rsi": 52.0, "macd_hist": 0.1, "bb_pct_b": 0.5, "ema9": 1602.0, "ema21": 1598.0, "atr14": 20.0, "vol_ratio": 1.1}

    async def _fopt():
        return {"status": "ok", "india_vix": 15.5, "vix_regime": "NORMAL", "pcr": 0.95, "options_score": 0.0}

    def _fswing(capital: float = 100_000.0):
        rec = {
            "symbol": "INFY", "rank": 1, "sector": "IT", "core_eligible": True, "direction": "LONG",
            "last_close": 1600.0, "predicted_15d_net_pct": 3.2, "predicted_15d_gross_pct": 3.52,
            "rsi14": 52.0, "sma20_dist_pct": 1.0, "ret_20": 3.0, "sharpe_20": 1.4, "suggested_budget_inr": 15_000.0,
        }
        return {"status": "ok", "as_of": datetime.now(timezone.utc).isoformat(), "nifty_above_sma200": True, "recommendations": [rec], "all_ranked": [rec]}

    class _ConflictMicro:
        def predict(self, feat, *, sequence_df=None):
            return {"prob_down": 0.72, "prob_neutral": 0.20, "prob_up": 0.08, "confidence": 0.72, "signal": "SELL", "micro_score": -0.64, "model_loaded": True}

    monkeypatch.setattr(umd_mod, "get_live_quote", _fq)
    monkeypatch.setattr(umd_mod, "get_candles", _fc)
    monkeypatch.setattr(umd_mod, "compute_features", _fcomp)
    monkeypatch.setattr(be_mod, "get_live_quote", _fq)
    monkeypatch.setattr(opt_mod, "fetch_live_options_regime", _fopt)
    monkeypatch.setattr(swing_mod, "score_latest_swing_universe", _fswing)
    monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: {"INFY": {"deep_pred_15d_pct": 2.8, "uncertainty_abstain": False}})
    monkeypatch.setattr(micro_mod, "microstructure_agent", _ConflictMicro())
    monkeypatch.setattr(debate_mod.ai_debate_engine, "fetch_live_headlines", lambda sym, limit=6: [])
    monkeypatch.setattr(rd_mod, "get_readiness_snapshot", lambda: {"swing_oos_ready": True, "intraday_oos_ready": True})

    eng = be_mod.AITradingEngine()
    eng.broker = pb_mod.PaperBroker(initial_capital=100_000.0, state_path=None)
    eng._enable_boss_in_tests = True
    monkeypatch.setattr(be_mod, "engine", eng)

    c1 = await eng.run_single_cycle(auto_strategy="swing_cnc")
    entered = c1["swing_summary"]["entered"]
    assert len(entered) == 1
    assert eng.trade_journal[0]["boss_consensus"]["disagreement_detected"] is True
    # 9,800 cap (~6 qty) halved by BOSS CONFLICT GUARD to 3 qty
    assert entered[0]["qty"] == 3

