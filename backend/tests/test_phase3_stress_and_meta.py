"""Phase 3 tests: Block Monte Carlo drawdown & tail-risk stress validation and MetaAgent drift/versioning."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from intelligence.meta_agent import (
    compute_rolling_live_sharpe,
    evaluate_agent_drift,
    read_version_history,
    snapshot_model_artifacts,
)
from intelligence.monte_carlo_agent import run_block_monte_carlo


def test_block_monte_carlo_approves_consistent_positive_edge() -> None:
    rng = np.random.default_rng(123)
    returns_pct = rng.normal(loc=0.45, scale=1.1, size=240)
    res = run_block_monte_carlo(returns_pct, n_simulations=10_000, horizon_periods=50, block_size=3, seed=7)

    assert res["status"] == "APPROVED"
    assert res["stress_gate_passed"] is True
    assert res["n_simulations"] == 10_000
    assert res["fail_rate_pct"] <= 30.0
    assert res["median_terminal_return_pct"] > 0.0
    assert res["cvar_95_period_pct"] <= res["var_95_period_pct"]


def test_block_monte_carlo_rejects_high_drawdown_or_negative_expectancy() -> None:
    rng = np.random.default_rng(456)
    high_risk_loss = rng.normal(loc=-0.35, scale=4.5, size=200)
    res = run_block_monte_carlo(high_risk_loss, n_simulations=2_000, horizon_periods=50, block_size=3, seed=7)

    assert res["status"] == "REJECTED"
    assert res["stress_gate_passed"] is False
    assert res["fail_rate_pct"] > 30.0


def test_meta_agent_drift_detection_and_snapshot_history(tmp_path) -> None:
    # Seed fake healthy artifacts in tmp_path
    now_iso = datetime.now(timezone.utc).isoformat()
    (tmp_path / "swing_15d_report.json").write_text(
        json.dumps({"swing_oos_ready": True, "generated_at": now_iso, "summary": {"combined_profit_factor": 1.66, "mean_daily_spearman_ic": 0.0321}}),
        encoding="utf-8",
    )
    (tmp_path / "deep_quant_swing_report.json").write_text(
        json.dumps({"passed_blind_holdout": True, "blind_holdout": {"mean_net_profit": 2539.78}}),
        encoding="utf-8",
    )
    (tmp_path / "ml_model_ensemble_upstox_meta.json").write_text(
        json.dumps({"models": ["hgb", "rf", "et", "dnn", "xgb", "lgbm", "pytorch_resnet"], "approval_threshold": 0.46}),
        encoding="utf-8",
    )
    (tmp_path / "system_readiness_report.json").write_text(
        json.dumps({"intraday_oos_ready": True, "walk_forward_oos": {"combined_profit_factor": 4.63}}),
        encoding="utf-8",
    )
    (tmp_path / "monte_carlo_stress_report.json").write_text(
        json.dumps({"stress_gate_passed": True, "blind_holdout_1y_stress": {"fail_rate_pct": 0.0}}),
        encoding="utf-8",
    )

    # 1. Healthy closed trades -> no retrain needed
    good_trades = [{"timestamp": now_iso, "return_pct": r, "pnl": r * 100} for r in (1.5, 2.2, 1.8, 0.9, 2.0)]
    healthy_audit = evaluate_agent_drift(closed_trades=good_trades, data_dir=tmp_path)
    assert healthy_audit["needs_retrain"] is False
    assert healthy_audit["live_7d_performance"]["rolling_sharpe"] > 0.8

    # 2. Poor live streak (Sharpe < 0.8) -> flags drift trigger cleanly
    bad_trades = [{"timestamp": now_iso, "return_pct": r, "pnl": r * 100} for r in (-1.2, -0.8, 0.2, -1.5, -0.9)]
    drift_audit = evaluate_agent_drift(closed_trades=bad_trades, data_dir=tmp_path)
    assert drift_audit["needs_retrain"] is True
    assert any("sharpe" in trig.lower() for trig in drift_audit["retrain_triggers"])

    # 3. Backup snapshot copies existing model artifacts & appends history CSV
    (tmp_path / "swing_15d_candidate.joblib").write_bytes(b"mock-weights")
    snap = snapshot_model_artifacts(
        reason="unit_test_checkpoint",
        metrics=drift_audit["agents"],
        versions_dir=tmp_path / "model_versions",
        history_csv_path=tmp_path / "model_version_history.csv",
        data_dir=tmp_path,
    )
    assert snap["files_backed_up"] >= 4
    rows = read_version_history(history_csv_path=tmp_path / "model_version_history.csv")
    assert len(rows) == 1
    assert rows[0]["reason"] == "unit_test_checkpoint"


def test_phase3_bot_and_specialists_endpoints(monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from intelligence import meta_agent as ma_mod
    from intelligence import monte_carlo_agent as mc_mod
    from intelligence import options_regime_agent as ora_mod
    from main import app

    monkeypatch.setattr(mc_mod, "get_cached_stress_report", lambda: {"status": "APPROVED", "stress_gate_passed": True})
    monkeypatch.setattr(ma_mod, "evaluate_agent_drift", lambda: {"needs_retrain": False, "retrain_triggers": []})
    monkeypatch.setattr(ma_mod, "read_version_history", lambda limit=10: [{"version_tag": "20261205T000000Z"}])

    async def fake_regime():
        return {"status": "ok", "india_vix": 15.06, "pcr": 0.91}

    monkeypatch.setattr(ora_mod, "fetch_live_options_regime", fake_regime)

    with TestClient(app) as client:
        r1 = client.get("/api/v1/bot/stress-test")
        assert r1.status_code == 200 and r1.json()["stress_gate_passed"] is True

        r2 = client.get("/api/v1/bot/meta-audit")
        assert r2.status_code == 200 and r2.json()["drift_audit"]["needs_retrain"] is False

        r3 = client.post("/api/v1/bot/meta-check")
        assert r3.status_code == 200 and r3.json()["retrained"] is False

        r4 = client.get("/api/v1/agents/specialists")
        assert r4.status_code == 200
        body = r4.json()
        assert body["market_regime"]["india_vix"] == 15.06
        assert body["monte_carlo_stress"]["stress_gate_passed"] is True
        assert "risk_telemetry" in body
