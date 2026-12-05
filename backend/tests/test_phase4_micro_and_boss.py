"""Phase 4 Part A tests: MicrostructureAgent (70% LightGBM + 30% PyTorch LSTM) training & prediction."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from intelligence.feature_store import FeatureStore
from intelligence.microstructure_agent import MicrostructureAgent, build_microstructure_frame


def _synthetic_intraday(n: int = 240, *, seed: int = 11) -> list[dict]:
    rng = np.random.default_rng(seed)
    ist = ZoneInfo("Asia/Kolkata")
    t0 = datetime(2025, 6, 1, 9, 15, tzinfo=ist)
    px = 1200.0
    bars = []
    for i in range(n):
        drift = 0.002 if (i % 40) < 20 else -0.002
        ret = drift + float(rng.normal(0.0, 0.004))
        o = px
        c = max(10.0, px * (1.0 + ret))
        h = max(o, c) * 1.003
        l = min(o, c) * 0.997
        bars.append(
            {
                "timestamp": (t0 + timedelta(minutes=30 * i)).isoformat(),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": int(rng.integers(80_000, 350_000)),
            }
        )
        px = c
    return bars


def test_microstructure_agent_trains_and_gates_low_confidence() -> None:
    agent = MicrostructureAgent(min_confidence=0.60)
    agent.is_loaded = False  # isolate from disk artifacts during unit test
    hist = {
        "RELIANCE": _synthetic_intraday(240, seed=1),
        "TCS": _synthetic_intraday(240, seed=2),
        "INFY": _synthetic_intraday(240, seed=3),
    }
    rep = agent.train(hist, horizon_bars=8, barrier_pct=0.20, lstm_epochs=3, save_artifacts=False)
    assert rep["trained"] is True
    assert rep["holdout_test_metrics"]["samples"] > 0

    fs = FeatureStore(window_size=200)
    fs.load_candles("RELIANCE", hist["RELIANCE"][-200:])
    feat_dict = fs.get_feature_dict("RELIANCE")
    seq_df = fs.get_features("RELIANCE")
    pred = agent.predict(feat_dict, sequence_df=seq_df)

    total_p = pred["prob_up"] + pred["prob_down"] + pred["prob_neutral"]
    assert abs(total_p - 1.0) < 1e-2
    assert -1.0 <= pred["micro_score"] <= 1.0
    assert pred["signal"] in {"BUY", "SELL", "HOLD"}

    # High confidence requirement forces HOLD when threshold is 0.999
    agent.min_confidence = 0.999
    held = agent.predict(feat_dict, sequence_df=seq_df)
    assert held["signal"] == "HOLD"


def test_boss_agent_fusion_weights_clamping_and_disagreement_haircut() -> None:
    from intelligence.boss_agent import fuse_specialist_signals

    bull = fuse_specialist_signals(
        micro_score=0.95,
        trend_score=0.90,
        news_score=0.80,
        options_score=0.80,
        execution_cost=0.10,
        confidence=0.88,
    )
    # 0.40*0.95 + 0.25*0.90 + 0.15*0.80 + 0.10*0.80 - 0.10*0.10 = 0.38 + 0.225 + 0.12 + 0.08 - 0.01 = 0.795
    assert abs(bull["final_score"] - 0.795) < 1e-4
    assert bull["decision"] == "BUY"
    assert bull["disagreement_detected"] is False

    bear = fuse_specialist_signals(
        micro_score=-0.95,
        trend_score=-0.90,
        news_score=-0.80,
        options_score=-0.80,
        execution_cost=0.10,
        confidence=0.88,
    )
    assert bear["final_score"] <= -0.75
    assert bear["decision"] == "SELL"

    # Opposite strong signs (|micro|>0.5 and |trend|>0.5) must halve confidence and gate to HOLD
    conflict = fuse_specialist_signals(
        micro_score=0.90,
        trend_score=-0.90,
        news_score=0.90,
        options_score=0.90,
        execution_cost=0.05,
        confidence=0.90,
    )
    assert conflict["disagreement_detected"] is True
    assert abs(conflict["confidence"] - 0.45) < 1e-4
    assert conflict["decision"] == "HOLD"

    # Active kill switch always forces HOLD
    halted = fuse_specialist_signals(
        micro_score=1.0,
        trend_score=1.0,
        news_score=1.0,
        options_score=1.0,
        execution_cost=0.0,
        confidence=0.95,
        trading_halted=True,
    )
    assert halted["decision"] == "HOLD"


def test_boss_agent_api_endpoint_returns_specialist_breakdown(monkeypatch) -> None:
    from fastapi.testclient import TestClient
    import intelligence.boss_agent as boss_mod
    from main import app

    async def _fake_eval(symbol: str, capital: float = 50_000.0):
        return {
            "symbol": symbol.upper(),
            "ltp": 1350.0,
            "fusion": {
                "final_score": 0.42,
                "confidence": 0.76,
                "decision": "HOLD",
                "disagreement_detected": False,
                "weights": {},
                "reasons": ["Test stub"],
            },
            "specialists": {"microstructure": {"score": 0.1}},
        }

    monkeypatch.setattr(boss_mod, "evaluate_symbol_boss", _fake_eval)

    with TestClient(app) as client:
        resp = client.get("/api/v1/agents/boss/reliance")
        assert resp.status_code == 200
        body = resp.json()
        assert body["symbol"] == "RELIANCE"
        assert body["fusion"]["decision"] == "HOLD"


async def test_paper_broker_vwap_slicing_and_trades_log(tmp_path, monkeypatch) -> None:
    import trading.paper_broker as pb_mod

    trade_log = tmp_path / "trades.log"
    monkeypatch.setattr(pb_mod, "TRADE_LOG_PATH", trade_log)

    broker = pb_mod.PaperBroker(initial_capital=2_000_000.0, state_path=None)
    # qty = 1200 triggers VWAP slicing (ceil(1200/500) = 3 slices)
    order = await broker.place_order(
        ticker="NSE_EQ|RELIANCE",
        direction="BUY",
        quantity=1200,
        order_type="LIMIT",
        price=1000.0,
        tag="SWING",
        product="CNC",
    )
    assert order["status"] == "FILLED"
    assert order["execution_algo"] == "VWAP_SLICED"
    assert order["vwap_slices"] == 3
    assert order["vwap_slice_qty"] == 400.0
    assert trade_log.is_file()

    lines = [line for line in trade_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert '"symbol": "NSE_EQ|RELIANCE"' in lines[0]
    assert '"vwap_slices": 3' in lines[0]


def test_meta_agent_snapshots_microstructure_artifacts(tmp_path) -> None:
    from intelligence.meta_agent import evaluate_agent_drift, snapshot_model_artifacts

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "microstructure_lgbm.joblib").write_bytes(b"lgbm")
    (data_dir / "microstructure_lstm.pt").write_bytes(b"lstm")
    (data_dir / "microstructure_report.json").write_text(
        '{"trained": true, "total_samples": 180000, "holdout_test_metrics": {"accuracy": 0.35, "macro_f1": 0.34, "confident_dir_win_rate_pct": 60.0}}',
        encoding="utf-8",
    )

    snap = snapshot_model_artifacts(
        reason="phase4_check",
        data_dir=data_dir,
        versions_dir=data_dir / "model_versions",
        history_csv_path=data_dir / "model_version_history.csv",
    )
    assert snap["files_backed_up"] == 3

    audit = evaluate_agent_drift(closed_trades=[], data_dir=data_dir)
    micro_info = audit["agents"]["microstructure_30m_agent"]
    assert micro_info["healthy"] is True
    assert micro_info["holdout_confident_dir_win_rate_pct"] == 60.0


def test_news_sentiment_neutral_and_linking_into_readiness_and_oracle() -> None:
    from intelligence.ai_debate import AIDebateEngine
    from intelligence.readiness import get_readiness_snapshot

    eng = AIDebateEngine()
    # Unrecognized generic SEO title must NOT falsely become -1.0 BEARISH in sentiment aggregation
    generic = eng.score_headlines_sentiment([
        {"headline": "Reliance Industries Stock Forecast & Analyst Predictions - Simply Wall St"},
    ])
    assert generic["sentiment"] == "NEUTRAL"
    assert generic["score"] == 0.0
    assert generic["hard_veto"] is False

    # Material positive catalyst + mixed headline must aggregate positively
    bull = eng.score_headlines_sentiment([
        {"headline": "Company beats estimates as profit jumps on order win"},
        {"headline": "Weekly market outlook commentary"},
    ])
    assert bull["sentiment"] == "POSITIVE"
    assert bull["score"] > 0.30

    # Hard risk veto headline must score strongly negative and set hard_veto=True
    veto = eng.score_headlines_sentiment([
        {"headline": "SEBI opens investigation into accounting fraud"},
    ])
    assert veto["sentiment"] == "NEGATIVE"
    assert veto["hard_veto"] is True
    assert veto["score"] < -0.5

    snap = get_readiness_snapshot()
    assert "microstructure_model_trained" in snap["checks"]
    assert "monte_carlo_stress_passed" in snap["checks"]

