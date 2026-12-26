"""Behavioral tests for institutional cost math, triple-barrier labels, HRP sizing, PIT constituents, DSR/CPCV, factors, forward ledger, Champion/Challenger, and live Kill Rule."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from backtesting.historical_constituents import is_pit_constituent
from backtesting.metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from core.config import get_settings
from core.experiment_config import SwingExperimentConfig, log_experiment_run
from core.universe import SYMBOL_SECTORS
from intelligence.champion_challenger import (
    evaluate_challenger_promotion,
    record_shadow_comparison,
    register_candidate_model,
)
from intelligence.indian_factors import (
    compute_quality_value_scores,
    evaluate_calendar_window,
    get_symbol_factor_profile,
)
from intelligence.swing.features import SWING_FEATURE_COLUMNS
from intelligence.swing.labels import compute_triple_barrier_labels
from intelligence.swing.models import (
    LambdaRankCrossSectionalModel,
    MetaLabelGateModel,
    SimpleMomentumQualityBaseline,
)
from intelligence.swing.reporting import (
    compute_psi,
    compute_trade_attribution,
    evaluate_feature_drift,
    run_cpcv_validation,
)
from intelligence.swing.simulator import compute_hrp_weights
from intelligence.swing_alpha import build_swing_panel, compute_swing_trade_cost_inr
from risk.risk_manager import RiskManager
from services.parquet_store import audit_ohlcv_quality
from trading.forward_ledger import (
    record_pre_outcome_entry,
    resolve_forward_entry,
    verify_ledger_integrity,
)


def _make_ohlcv_bars(
    n_days: int = 260,
    base_price: float = 500.0,
    drift: float = 0.0005,
    seed: int = 7,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, 9, 15, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    bars: list[dict] = []
    px = float(base_price)
    d_cur = start
    while len(bars) < n_days:
        if d_cur.weekday() < 5:
            r = drift + rng.normal(0.0, 0.012)
            o = px
            c = max(10.0, px * (1.0 + r))
            h = max(o, c) * (1.0 + abs(rng.normal(0.0, 0.004)))
            l = min(o, c) * max(0.85, 1.0 - abs(rng.normal(0.0, 0.004)))
            bars.append({
                "timestamp": d_cur.isoformat(),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": int(800_000 + rng.integers(0, 300_000)),
            })
            px = c
        d_cur += timedelta(days=1)
    return bars


def test_rupee_cost_scaling_and_stcg_config():
    """Small ₹2,500 trades must experience dramatically higher round-trip fee drag than ₹50,000 positions."""
    small = compute_swing_trade_cost_inr(2_500.0, 2_550.0, slippage_bps=5.0, dp_applicable=True)
    large = compute_swing_trade_cost_inr(50_000.0, 51_000.0, slippage_bps=5.0, dp_applicable=True)
    assert small["dp_charge_inr"] == pytest.approx(23.60, abs=0.05)
    assert small["total_cost_pct"] > large["total_cost_pct"]
    assert small["total_cost_pct"] > 1.2
    assert get_settings().stcg_tax_rate_pct == pytest.approx(20.0, abs=0.01)


def test_triple_barrier_stop_profit_and_trailing_logic():
    """Triple-barrier labels must accurately reflect intraday stop-outs, profit targets, and trailing stops."""
    dates = pd.bdate_range("2025-01-01", periods=10)
    # Stock STOP: enters at day 1 open=100, day 2 low hits 90 (-10% <= -7.5% stop) -> -1
    stop_df = pd.DataFrame({
        "dt": dates,
        "symbol": "STOPTEST",
        "open": [100.0, 100.0, 99.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0],
        "high": [101.0, 101.0, 100.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0],
        "low": [99.0, 99.0, 90.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0],
        "close": [100.0, 100.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0],
    })
    # Stock PROFIT: enters at day 1 open=100, day 2 high hits 110 (+10% >= +8% target) -> +1
    prof_df = pd.DataFrame({
        "dt": dates,
        "symbol": "PROFTEST",
        "open": [100.0] * 10,
        "high": [101.0, 102.0, 110.0, 105.0, 105.0, 105.0, 105.0, 105.0, 105.0, 105.0],
        "low": [99.0, 99.5, 100.0, 102.0, 102.0, 102.0, 102.0, 102.0, 102.0, 102.0],
        "close": [100.0, 101.0, 108.0, 104.0, 104.0, 104.0, 104.0, 104.0, 104.0, 104.0],
    })
    # Stock TRAIL: enters at day 1 open=100, day 2 high=106 (+6% arms trail), day 3 close=101.5 <= 102.2 -> locks trail gain
    trail_df = pd.DataFrame({
        "dt": dates,
        "symbol": "TRAILTEST",
        "open": [100.0, 100.0, 103.0, 103.0, 98.0, 98.0, 98.0, 98.0, 98.0, 98.0],
        "high": [101.0, 101.0, 106.0, 104.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0],
        "low": [99.0, 99.5, 102.5, 102.1, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0],
        "close": [100.0, 100.0, 105.0, 102.1, 98.0, 98.0, 98.0, 98.0, 98.0, 98.0],
    })
    labeled = compute_triple_barrier_labels(
        pd.concat([stop_df, prof_df, trail_df], ignore_index=True),
        horizon_sessions=5,
        profit_take_pct=8.0,
        stop_loss_pct=7.5,
        trail_arm_pct=5.5,
        trail_lock_pct=2.2,
    )
    row_stop = labeled[(labeled["symbol"] == "STOPTEST") & (labeled["dt"] == dates[0])].iloc[0]
    row_prof = labeled[(labeled["symbol"] == "PROFTEST") & (labeled["dt"] == dates[0])].iloc[0]
    row_trail = labeled[(labeled["symbol"] == "TRAILTEST") & (labeled["dt"] == dates[0])].iloc[0]

    assert row_stop["tb_hit_5d"] == -1
    assert row_stop["tb_ret_5d"] < -7.0
    assert row_stop["tb_profitable_5d"] == 0
    assert row_prof["tb_hit_5d"] == 1
    assert row_prof["tb_ret_5d"] > 7.5
    assert row_prof["tb_profitable_5d"] == 1
    assert row_trail["tb_hit_5d"] == 1
    assert 1.5 <= row_trail["tb_ret_5d"] <= 2.5


def test_cross_sectional_features_lambdarank_and_metalabel():
    """Per-date z-scores must be cross-sectionally centered and LambdaRank + MetaLabeler must produce valid outputs."""
    data = {"NIFTY50": _make_ohlcv_bars(280, 24000.0, drift=0.0003, seed=1)}
    syms = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "ITC", "LT"]
    for idx, sym in enumerate(syms):
        data[sym] = _make_ohlcv_bars(280, 400.0 + idx * 120.0, drift=0.0004 * (idx - 3), seed=10 + idx)

    panel = build_swing_panel(data, include_targets=True, horizon_sessions=15)
    panel = compute_triple_barrier_labels(panel, horizon_sessions=15)
    clean = panel.dropna(subset=[*SWING_FEATURE_COLUMNS, "fwd_15d_excess", "tb_profitable_15d"]).copy()
    assert not clean.empty
    assert len(SWING_FEATURE_COLUMNS) == 33
    assert {"mom_12_1_cs_z", "low_vol_quality_cs_z", "ret_20_cs_z"}.issubset(set(panel.columns))

    # Verify per-date z-score centralization (cross-sectional mean ~ 0 across stocks on each date)
    by_dt_mean = clean.groupby("dt")["ret_20_cs_z"].mean().abs().max()
    assert float(by_dt_mean) < 1e-6

    base = SimpleMomentumQualityBaseline().fit(clean)
    base_preds = base.predict(clean)
    assert np.all(np.isfinite(base_preds))

    ranker = LambdaRankCrossSectionalModel(n_estimators=25).fit(clean, target_ret_col="fwd_15d_excess")
    rank_preds = ranker.predict(clean)
    assert rank_preds.shape == (len(clean),)
    assert np.all(np.isfinite(rank_preds))

    meta = MetaLabelGateModel().fit(clean, rank_preds, clean["tb_profitable_15d"].to_numpy(int))
    probs = meta.predict_proba(clean, rank_preds)
    assert np.all((probs >= 0.01) & (probs <= 0.99))


def test_hrp_reduces_weight_of_correlated_duplicates():
    """HRP must allocate less per-name capital to tightly correlated duplicates than to an orthogonal asset."""
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2025-01-01", periods=90)
    f1 = rng.normal(0.0, 0.015, size=len(dates))
    f2 = rng.normal(0.0, 0.015, size=len(dates))
    ret_df = pd.DataFrame({
        "CORR_A": f1 + rng.normal(0.0, 0.001, size=len(dates)),
        "CORR_B": f1 + rng.normal(0.0, 0.001, size=len(dates)),
        "ORTHO_C": f2,
    }, index=dates)
    weights = compute_hrp_weights(ret_df, ["CORR_A", "CORR_B", "ORTHO_C"], [1.5, 1.5, 1.5], max_single_weight=0.70)
    assert pytest.approx(float(weights.sum()), abs=1e-6) == 1.0
    assert weights[2] > weights[0]
    assert weights[2] > weights[1]


def test_ohlcv_quality_audit_catches_splits_bad_ohlc_and_staleness():
    """OHLCV quality audit must catch unadjusted split jumps, stale feeds, and inverted highs/lows."""
    good = _make_ohlcv_bars(40, 1000.0, seed=5)
    split_bars = _make_ohlcv_bars(40, 1000.0, seed=6)
    split_bars[20]["close"] = round(split_bars[19]["close"] * 0.45, 2)  # Unadjusted >2:1 split drop
    split_bars[20]["low"] = min(split_bars[20]["low"], split_bars[20]["close"])

    broken_ohlc = _make_ohlcv_bars(40, 500.0, seed=7)
    broken_ohlc[5]["high"] = 10.0  # high < low/open violation

    stale_bars = good[:25]

    report = audit_ohlcv_quality({
        "CLEAN": good,
        "SPLIT": split_bars,
        "BROKEN": broken_ohlc,
        "STALE": stale_bars,
    })
    assert report["passed"] is False
    assert any(x["symbol"] == "SPLIT" for x in report["flagged_splits"])
    assert any(x["symbol"] == "BROKEN" for x in report["ohlc_violations"])
    assert any(x["symbol"] == "STALE" for x in report["stale_symbols"])


def test_pit_constituents_dsr_cpcv_psi_and_attribution():
    """PIT universe, Deflated Sharpe Ratio multiple-testing penalty, CPCV, PSI, and Trade Attribution must work cleanly."""
    # ADANIENT entered Nifty 50 in Sept 2022 -> excluded in 2020, included in 2024
    assert is_pit_constituent("ADANIENT", "2020-06-15") is False
    assert is_pit_constituent("ADANIENT", "2024-06-15") is True
    assert is_pit_constituent("UPL", "2022-06-15") is True
    assert is_pit_constituent("UPL", "2025-06-15") is False
    # Strict closed-universe PIT must reject non-Nifty-50 pass-through names (e.g. ABB, TORNTPHARM)
    assert is_pit_constituent("ABB", "2022-06-15", strict=True) is False
    assert is_pit_constituent("TORNTPHARM", "2022-06-15", strict=True) is False
    assert is_pit_constituent("SYNTH_TEST_SYM", "2022-06-15", strict=False) is True
    assert is_pit_constituent("SYNTH_TEST_SYM", "2022-06-15", strict=True) is False

    from core.experiment_config import swing_batch_limits
    assert swing_batch_limits(10, 15, 5) == (3, 4)
    assert swing_batch_limits(3, 60, 5) == (3, 1)

    # DSR penalizes many search trials
    rets = np.random.default_rng(42).normal(0.0012, 0.01, size=250)
    dsr_1 = deflated_sharpe_ratio(rets, n_trials=1)
    dsr_50 = deflated_sharpe_ratio(rets, n_trials=50)
    psr = probabilistic_sharpe_ratio(rets)
    assert psr["psr"] > 0.5
    assert dsr_50["expected_max_null_sharpe_annual"] > dsr_1["expected_max_null_sharpe_annual"]
    assert dsr_50["dsr_probability"] < dsr_1["dsr_probability"]

    # PSI drift
    base = np.random.default_rng(1).normal(0.0, 1.0, 300)
    same = np.random.default_rng(2).normal(0.0, 1.0, 150)
    shifted = np.random.default_rng(3).normal(1.8, 1.2, 150)
    assert compute_psi(base, same) < 0.20
    assert compute_psi(base, shifted) >= 0.25

    df_tr = pd.DataFrame({"f1": base, "f2": base})
    df_live = pd.DataFrame({"f1": shifted, "f2": same})
    drift_rep = evaluate_feature_drift(df_tr, df_live, ["f1", "f2"])
    assert drift_rep["drift_detected"] is True

    # Trade attribution additive identity
    attr = compute_trade_attribution(trade_return_pct=5.4, nifty_return_pct=1.2, sector_return_pct=2.7)
    assert pytest.approx(
        attr["market_component_pct"] + attr["sector_component_pct"] + attr["stock_alpha_component_pct"],
        abs=1e-6,
    ) == attr["total_trade_return_pct"]

    # CPCV 15 paths over C(6, 2) (needs >= 180 labeled dates after 200d SMA warmup -> 420 bars)
    data = {"NIFTY50": _make_ohlcv_bars(420, 24000.0, seed=2)}
    for i, sym in enumerate(["INFY", "TCS", "RELIANCE", "HDFCBANK", "ITC"]):
        data[sym] = _make_ohlcv_bars(420, 500.0 + i * 50, seed=20 + i)
    panel = build_swing_panel(data, include_targets=True, horizon_sessions=10).dropna(
        subset=[*SWING_FEATURE_COLUMNS, "fwd_10d"]
    )
    cpcv = run_cpcv_validation(
        panel,
        feature_cols=SWING_FEATURE_COLUMNS,
        target_column="fwd_10d",
        fit_fn=lambda df: SimpleMomentumQualityBaseline().fit(df),
        sim_fn=lambda df: {"sharpe_ratio": 0.4, "return_pct": 1.5},
        n_blocks=6,
        n_test_blocks=2,
        purge_sessions=10,
    )
    assert cpcv["status"] == "ok"
    assert cpcv["paths"] == 15


def test_indian_factors_quality_calendar_and_pledge_risk_veto(monkeypatch, tmp_path):
    """Quality score, 3-day earnings blackout, and promoter-pledge veto must enforce risk discipline (no buy boost)."""
    high_q = compute_quality_value_scores({
        "roe_pct": 24.0, "debt_to_equity": 0.1, "earnings_growth_pct": 20.0,
        "operating_margin_pct": 22.0, "pe_ratio": 18.0, "pb_ratio": 2.5,
    })
    low_q = compute_quality_value_scores({
        "roe_pct": 3.0, "debt_to_equity": 2.1, "earnings_growth_pct": -15.0,
        "operating_margin_pct": 4.0, "pe_ratio": 65.0, "pb_ratio": 9.0,
    })
    assert high_q["quality_score"] is not None and high_q["quality_score"] > 0.4
    assert low_q["quality_score"] is not None and low_q["quality_score"] < -0.4

    # 2 business days before results -> blackout True; 10 days -> blackout False + PEAD
    cal_near = evaluate_calendar_window(
        [{"date": "2026-04-16", "surprise_pct": 12.0}],
        as_of_date=date(2026, 4, 14),
        blackout_sessions=3,
    )
    assert cal_near["earnings_blackout"] is True
    cal_post = evaluate_calendar_window(
        [{"date": "2026-04-06", "surprise_pct": 12.0}],
        as_of_date=date(2026, 4, 14),
        blackout_sessions=3,
        ex_action_date="2026-01-15",  # Past ex-dividend date must NEVER trigger blackout
    )
    assert cal_post["earnings_blackout"] is False
    assert cal_post["corp_action_blackout"] is False
    assert cal_post["post_earnings_drift_signal"] > 0

    cal_ex_upcoming = evaluate_calendar_window(
        [],
        as_of_date=date(2026, 4, 14),
        ex_action_date="2026-04-16",
    )
    assert cal_ex_upcoming["corp_action_blackout"] is True

    # High promoter pledge sets entry_risk_veto=True even if cached
    micro_path = tmp_path / "micro.json"
    cal_path = tmp_path / "cal.json"
    micro_path.write_text(json.dumps({
        "PLEDGEDCO": {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "promoter_pledge_pct": 28.5,
            "net_insider_change_pct": -1.2,
            "risk_veto": True,
            "risk_reasons": ["High promoter pledge 28.5% (>=15% limit)"],
        }
    }), encoding="utf-8")
    cal_path.write_text(json.dumps({}), encoding="utf-8")
    fund_path = tmp_path / "fund.json"
    mkt_path = tmp_path / "mkt.json"
    fund_path.write_text(json.dumps({}), encoding="utf-8")
    mkt_path.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr("intelligence.indian_factors.NSE_MICRO_CACHE_PATH", micro_path)
    monkeypatch.setattr("intelligence.indian_factors.CALENDAR_CACHE_PATH", cal_path)
    monkeypatch.setattr("intelligence.indian_factors.FUNDAMENTALS_CACHE_PATH", fund_path)
    monkeypatch.setattr("intelligence.indian_factors.MARKET_CONTEXT_CACHE_PATH", mkt_path)
    prof = get_symbol_factor_profile("PLEDGEDCO", allow_network=False)
    assert prof["entry_risk_veto"] is True
    assert any("pledge" in r.lower() for r in prof["entry_risk_reasons"])


def test_forward_ledger_sha256_integrity_and_timestamp_guard(tmp_path):
    """Forward paper ledger must SHA-256 commit predictions pre-outcome and detect tampering or time travel."""
    ledger_file = tmp_path / "forward_ledger.json"
    e1 = record_pre_outcome_entry(
        symbol="TCS",
        sector="IT",
        qty=5,
        signal_close_inr=3800.0,
        predicted_gross_pct=2.4,
        estimated_cost_pct=0.4,
        recorded_at_utc="2026-05-01T09:00:00+00:00",
        ledger_path=ledger_file,
    )
    eid = e1["entry_id"]
    assert len(e1["pre_outcome_sha256"]) == 64

    with pytest.raises(ValueError, match="precede"):
        resolve_forward_entry(
            entry_id=eid,
            exit_price_inr=3950.0,
            resolved_at_utc="2026-04-30T10:00:00+00:00",
            ledger_path=ledger_file,
        )

    res = resolve_forward_entry(
        entry_id=eid,
        exit_price_inr=3950.0,
        resolved_at_utc="2026-05-20T10:00:00+00:00",
        ledger_path=ledger_file,
    )
    assert res["stcg_tax_inr"] > 0
    assert verify_ledger_integrity(ledger_file)["valid"] is True

    # Tamper predicted_gross_pct post-hoc -> SHA-256 check fails immediately
    raw = json.loads(ledger_file.read_text(encoding="utf-8"))
    raw["entries"][0]["predicted_gross_pct"] = 9.9
    ledger_file.write_text(json.dumps(raw), encoding="utf-8")
    integrity = verify_ledger_integrity(ledger_file)
    assert integrity["valid"] is False
    assert eid in integrity["tampered_entry_ids"]


def test_champion_challenger_and_automated_kill_rule(tmp_path):
    """Challenger promotes strictly after outperforming Champion in shadow trading; KillRule auto-halts on breakdown."""
    cc_state = tmp_path / "cc_state.json"
    champ_p = tmp_path / "champ.joblib"
    chal_p = tmp_path / "chal.joblib"
    src_a = tmp_path / "a.joblib"
    src_b = tmp_path / "b.joblib"
    src_a.write_bytes(b"champion_bytes")
    src_b.write_bytes(b"challenger_bytes")

    r1 = register_candidate_model(
        version_tag="v1_champ",
        model_path=src_a,
        holdout_metrics={"deflated_sharpe_ratio": 0.4},
        state_path=cc_state,
        champion_path=champ_p,
        challenger_path=chal_p,
    )
    assert r1["assigned_role"] == "champion"

    r2 = register_candidate_model(
        version_tag="v2_chal",
        model_path=src_b,
        holdout_metrics={"deflated_sharpe_ratio": 0.7},
        state_path=cc_state,
        champion_path=champ_p,
        challenger_path=chal_p,
    )
    assert r2["assigned_role"] == "challenger_shadow"

    # Too few shadow trades -> cannot promote
    for _ in range(5):
        record_shadow_comparison(symbol="INFY", champion_pnl_inr=100.0, challenger_pnl_inr=250.0, state_path=cc_state)
    ev_early = evaluate_challenger_promotion(min_shadow_trades=20, auto_promote=True, state_path=cc_state, champion_path=champ_p, challenger_path=chal_p)
    assert ev_early["eligible"] is False
    assert ev_early["promoted"] is False

    # 15 more outperforming shadow trades -> eligible & promotes
    for _ in range(15):
        record_shadow_comparison(symbol="TCS", champion_pnl_inr=100.0, challenger_pnl_inr=250.0, state_path=cc_state)
    ev_promo = evaluate_challenger_promotion(min_shadow_trades=20, auto_promote=True, state_path=cc_state, champion_path=champ_p, challenger_path=chal_p)
    assert ev_promo["eligible"] is True
    assert ev_promo["promoted"] is True
    assert champ_p.read_bytes() == b"challenger_bytes"

    # Automated live KillRule halt on sustained breakdown + manual reset
    rm = RiskManager()
    losing_trades = [{"pnl": -950.0} for _ in range(9)]
    kr = rm.evaluate_kill_rule(losing_trades, initial_capital=50_000.0)
    assert kr["triggered"] is True
    assert kr["status"] == "HALTED"
    dec = rm.evaluate_trade(
        ticker="INFY",
        direction="BUY",
        quantity=5,
        price=1500.0,
        portfolio_equity=50_000.0,
        portfolio_positions={},
        portfolio_cash=50_000.0,
        portfolio_drawdown=0.0,
        sector="IT",
        sector_current_pct=0.0,
        daily_realised_loss_pct=0.0,
        price_age_seconds=1.0,
    )
    assert not dec.approved
    assert any("KILL_RULE" in v for v in dec.reasons)

    rm.reset_kill_rule(operator="pytest_human")
    assert rm.kill_rule_triggered is False


def test_universe_decoupled_and_experiment_config_logs(monkeypatch, tmp_path):
    """Universe constants must live in core.universe without importing trading.bot_engine, and config runs log JSONL."""
    assert isinstance(SYMBOL_SECTORS, dict) and "RELIANCE" in SYMBOL_SECTORS
    cfg = SwingExperimentConfig(horizon_sessions=15, sizing_mode="hrp")
    log_file = tmp_path / "exp_log.jsonl"
    monkeypatch.setattr("core.experiment_config.EXPERIMENT_LOG_PATH", log_file)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:///{(tmp_path / 'mlruns').as_posix()}")
    rec = log_experiment_run("unit_test_run", cfg, {"net_profit": 1234.5})
    assert rec["run_name"] == "unit_test_run"
    assert log_file.is_file()
    parsed = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert parsed["config"]["sizing_mode"] == "hrp"


def test_no_lookahead_future_perturbation_invariant():
    """Perturbing OHLCV bars after cutoff date must leave all features at or before cutoff identical."""
    syms = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ITC"]
    base_data = {"NIFTY50": _make_ohlcv_bars(280, 24000.0, seed=101)}
    for i, sym in enumerate(syms):
        base_data[sym] = _make_ohlcv_bars(280, 500.0 + i * 100.0, seed=200 + i)

    perturbed_data = {}
    cutoff_idx = 250
    for sym, bars in base_data.items():
        copied = [dict(b) for b in bars]
        for b in copied[cutoff_idx + 1:]:
            b["open"] = round(b["open"] * 3.0, 2)
            b["high"] = round(b["high"] * 3.2, 2)
            b["low"] = round(b["low"] * 2.8, 2)
            b["close"] = round(b["close"] * 3.0, 2)
            b["volume"] = int(b["volume"] * 5)
        perturbed_data[sym] = copied

    cutoff_dt = pd.to_datetime(base_data["NIFTY50"][cutoff_idx]["timestamp"], utc=True).tz_convert("Asia/Kolkata").normalize()
    p1 = build_swing_panel(base_data, include_targets=False)
    p2 = build_swing_panel(perturbed_data, include_targets=False)
    s1 = p1[p1["dt"] <= cutoff_dt].sort_values(["dt", "symbol"]).reset_index(drop=True)
    s2 = p2[p2["dt"] <= cutoff_dt].sort_values(["dt", "symbol"]).reset_index(drop=True)

    assert len(s1) == len(s2) and not s1.empty
    for col in [*SWING_FEATURE_COLUMNS, "mom_12_1_cs_z", "ret_20_cs_z"]:
        a = s1[col].to_numpy(dtype=float)
        b = s2[col].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_continuous_volatility_targeting_scales_smoothly():
    """Exposure must scale continuously down with higher volatility and zero out in bear/extreme regimes."""
    from intelligence.swing_alpha import _regime_allocation_pct

    low_v = _regime_allocation_pct(1.0, 14.0, max_allocation_pct=50.0, target_ann_vol_pct=16.0)
    mid_v = _regime_allocation_pct(1.0, 20.0, max_allocation_pct=50.0, target_ann_vol_pct=16.0)
    high_v = _regime_allocation_pct(1.0, 26.0, max_allocation_pct=50.0, target_ann_vol_pct=16.0)
    assert low_v == pytest.approx(50.0, abs=0.01)
    assert low_v > mid_v > high_v > 0.0
    assert _regime_allocation_pct(0.0, 14.0, max_allocation_pct=50.0) == 0.0
    assert _regime_allocation_pct(1.0, 31.0, max_allocation_pct=50.0) == 0.0


def test_validated_parquet_loader_and_roundtrip(tmp_path):
    """Single data layer loader must read validated Parquet snapshots and fall back safely."""
    from services.parquet_store import load_validated_daily_universe, save_versioned_parquet_snapshot

    bars = {"NIFTY50": _make_ohlcv_bars(40, 24000.0, seed=1), "INFY": _make_ohlcv_bars(40, 1500.0, seed=2)}
    manifest = save_versioned_parquet_snapshot(bars, interval="daily", parquet_root=tmp_path)
    assert manifest["symbols_written"] == 2
    assert manifest["quality_audit"]["passed"] is True

    loaded, meta = load_validated_daily_universe(interval="daily", parquet_root=tmp_path)
    assert meta["source"] == "parquet_snapshot"
    assert set(loaded.keys()) == {"NIFTY50", "INFY"}
    assert len(loaded["INFY"]) == 40


def test_event_log_append_and_replay(tmp_path):
    """Replayable append-only event log must persist and filter signal, fill, and exit events."""
    from trading.event_log import record_event_sync, replay_events

    log_file = tmp_path / "events.jsonl"
    record_event_sync("SIGNAL_GENERATED", {"count": 2}, source="signal_service", log_path=log_file)
    record_event_sync("ORDER_FILLED", {"qty": 3, "price": 1500.0}, symbol="INFY", source="execution_service", log_path=log_file)
    record_event_sync("POSITION_CLOSED", {"pnl": 250.0}, symbol="TCS", source="execution_service", log_path=log_file)

    all_evts = replay_events(log_path=log_file)
    assert len(all_evts) == 3
    infy_fills = replay_events(event_type="ORDER_FILLED", symbol="INFY", log_path=log_file)
    assert len(infy_fills) == 1
    assert infy_fills[0]["payload"]["qty"] == 3


def test_signal_service_decoupled_and_readiness_pytorch_optional(monkeypatch, tmp_path):
    """Signal service produces target portfolios with zero execution coupling, and PyTorch does not block live gates."""
    from intelligence.readiness import evaluate_system_readiness
    from services.signal_service import generate_daily_target_portfolio

    monkeypatch.setattr(
        "services.signal_service.score_latest_swing_universe",
        lambda **kw: {
            "status": "ok",
            "as_of": "2026-12-19",
            "data_source": "parquet_snapshot",
            "vol_targeted_allocation_pct": 40.0,
            "sizing_mode": "hrp",
            "fallback_instrument": "NIFTYBEES",
            "recommendations": [{"symbol": "INFY", "suggested_budget_inr": 10000.0, "suggested_qty": 6}],
            "skipped_cost_hurdle": [],
            "skipped_risk_veto": [],
            "skipped_liquidity": [],
            "skipped_unaffordable": [],
        },
    )
    tp = generate_daily_target_portfolio(capital=50_000.0, log_event=False)
    assert tp["service"] == "signal_service"
    assert tp["invested_target_inr"] == 10000.0
    assert tp["idle_fallback_inr"] == 40000.0
    assert tp["sizing_mode"] == "hrp"

    # PyTorch failing holdout must remain advisory (not in blocking_reasons)
    monkeypatch.setattr(
        "intelligence.readiness.get_swing_status",
        lambda: {"swing_oos_ready": True, "summary": {"deflated_sharpe_ratio": 0.4, "dsr_probability": 0.7}, "blind_holdout": {"mean_daily_spearman_ic": 0.04}},
    )
    monkeypatch.setattr(
        "intelligence.readiness.get_deep_quant_status",
        lambda: {"passed_blind_holdout": False, "blind_holdout": {"mean_daily_spearman_ic": 0.01}},
    )
    monkeypatch.setattr("intelligence.readiness.READINESS_REPORT_PATH", tmp_path / "rd.json")
    rd = evaluate_system_readiness(save_report=False)
    assert "deep_quant_blind_holdout_validated" not in rd["blocking_reasons"]
    assert rd["deep_quant_adds_oos_value"] is False


def test_readiness_fails_closed_when_dsr_or_stress_evidence_is_missing(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from intelligence import readiness

    monkeypatch.setattr(
        readiness,
        "get_settings",
        lambda: SimpleNamespace(
            emergency_kill_switch_active=False,
            live_trading_enabled=False,
        ),
    )
    monkeypatch.setattr(
        readiness,
        "get_swing_status",
        lambda: {"swing_oos_ready": True, "summary": {}},
    )
    monkeypatch.setattr(
        readiness,
        "get_deep_quant_status",
        lambda: {"passed_blind_holdout": False},
    )
    monkeypatch.setattr(readiness, "DATA_DIR", tmp_path)

    report = readiness.evaluate_system_readiness(save_report=False)

    assert report["checks"]["deflated_sharpe_non_negative"] is False
    assert report["checks"]["monte_carlo_stress_passed"] is False
    assert report["paper_ready"] is False
    assert report["live_capital_ready"] is False


def test_superseded_zomato_alias_dropped_when_eternal_present():
    """ZOMATO must be dropped from audits/caches whenever ETERNAL is present, and kept otherwise."""
    from core.universe import drop_superseded_aliases

    stale_zomato = [
        {"timestamp": "2026-11-26T00:00:00+05:30", "open": 250.0, "high": 252.0, "low": 248.0, "close": 251.0, "volume": 1000},
        {"timestamp": "2026-11-27T00:00:00+05:30", "open": 251.0, "high": 253.0, "low": 249.0, "close": 252.0, "volume": 1000},
    ]
    fresh_eternal = [
        {"timestamp": "2026-12-17T00:00:00+05:30", "open": 408.0, "high": 412.0, "low": 406.0, "close": 410.0, "volume": 5000},
        {"timestamp": "2026-12-18T00:00:00+05:30", "open": 410.0, "high": 414.0, "low": 407.0, "close": 410.25, "volume": 5000},
    ]
    cleaned = drop_superseded_aliases({"ZOMATO": stale_zomato, "ETERNAL": fresh_eternal})
    assert "ETERNAL" in cleaned and "ZOMATO" not in cleaned
    assert "ZOMATO" in drop_superseded_aliases({"ZOMATO": stale_zomato})

    rep = audit_ohlcv_quality({"ZOMATO": stale_zomato, "ETERNAL": fresh_eternal})
    assert rep["symbols_checked"] == 1
    assert rep["stale_symbols_count"] == 0


def test_order_book_imbalance_neutral_on_onesided_or_closed_market(monkeypatch):
    """One-sided books and closed-market ticks must yield neutral imbalance and skip live feature updates."""
    from intelligence.feature_store import live_feature_store, order_book_imbalance
    from services.ingestion import LiveFeed
    from services.providers.upstox_market_data import _normalize_upstox_quote

    assert order_book_imbalance(0.0, 20844.0) == 0.0
    assert order_book_imbalance(507.0, 0.0) == 0.0
    assert order_book_imbalance(0.0, 0.0) == 0.0
    assert order_book_imbalance(300.0, 100.0) == 0.5

    # Closed-market Sunday tick in non-mock live mode skips FeatureStore and zeroes imbalance
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(
        "core.universe.is_nse_equity_session_open",
        lambda _dt: False,
    )
    q_norm = _normalize_upstox_quote(
        "RELIANCE",
        "NSE_EQ|INE002A01018",
        {
            "last_price": 1246.0,
            "ohlc": {"open": 1247.9, "high": 1261.0, "low": 1239.2, "close": 1246.0},
            "depth": {"buy": [{"price": 1245.5, "quantity": 500}], "sell": [{"price": 1246.0, "quantity": 100}]},
            "volume": 1000,
        },
    )
    assert q_norm["order_book_imbalance"] == 0.0

    called = {"count": 0}
    monkeypatch.setattr(live_feature_store, "update", lambda _t: called.__setitem__("count", called["count"] + 1) or {})
    feed = LiveFeed(mock=False)
    out = feed.on_tick({
        "symbol": "RELIANCE",
        "timestamp": "2026-12-20T11:41:10+00:00",
        "ltp": 1246.0,
        "bid_qty": 500.0,
        "ask_qty": 100.0,
        "order_book_imbalance": 0.66,
    })
    assert out["order_book_imbalance"] == 0.0
    assert called["count"] == 0


@pytest.mark.asyncio
async def test_quote_route_reports_unregistered_supported_sector_symbol():
    """Unregistered sector symbol (TATAMOTORS) gives clear unsupported message; unknown symbol keeps legacy 404."""
    from fastapi import HTTPException
    from api.routes.signals import get_symbol_live_quote

    with pytest.raises(HTTPException) as exc1:
        await get_symbol_live_quote("TATAMOTORS")
    assert exc1.value.status_code == 404
    assert "not supported for live Upstox quotes" in str(exc1.value.detail)

    with pytest.raises(HTTPException) as exc2:
        await get_symbol_live_quote("BOGUSXYZ99")
    assert exc2.value.status_code == 404
    assert "Unknown NSE symbol: BOGUSXYZ99" in str(exc2.value.detail)


@pytest.mark.asyncio
async def test_target_portfolio_and_data_quality_caching_and_invalidation(monkeypatch, tmp_path):
    """Caches target-portfolio by (capital, held) with invalidation, and data-quality by file mtime."""
    from api.routes import bot as bot_routes
    from api.routes import signals as sig_routes
    from trading import bot_engine as be_mod

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    # 1. target-portfolio cache + held_symbols separation + invalidation
    calls = {"tp": 0}
    def _fake_tp(**kw):
        calls["tp"] += 1
        return {
            "status": "ok",
            "capital_inr": kw["capital"],
            "held": sorted(kw["held_symbols"] or ()),
            "call_no": calls["tp"],
        }

    class _FakeBroker:
        def __init__(self, syms):
            self._syms = syms

        async def get_positions(self):
            return [{"symbol": s} for s in self._syms]

    orig_broker = be_mod.engine.broker
    bot_routes.invalidate_target_portfolio_cache()
    monkeypatch.setattr("services.signal_service.generate_daily_target_portfolio", _fake_tp)
    try:
        be_mod.engine.broker = _FakeBroker(["RELIANCE"])
        r1 = await bot_routes.get_daily_target_portfolio(capital=50_000.0)
        r2 = await bot_routes.get_daily_target_portfolio(capital=50_000.0)
        assert r1["call_no"] == 1 and r2["call_no"] == 1

        # Different held symbols produces distinct cache key
        be_mod.engine.broker = _FakeBroker(["TCS"])
        r3 = await bot_routes.get_daily_target_portfolio(capital=50_000.0)
        assert r3["call_no"] == 2 and r3["held"] == ["TCS"]

        # Invalidation forces fresh computation
        bot_routes.invalidate_target_portfolio_cache()
        r4 = await bot_routes.get_daily_target_portfolio(capital=50_000.0)
        assert r4["call_no"] == 3
    finally:
        be_mod.engine.broker = orig_broker
        bot_routes.invalidate_target_portfolio_cache()

    # 2. data-quality cache keyed by file mtime/size
    fake_cache = tmp_path / "daily.json"
    fake_cache.write_text(json.dumps({
        "RELIANCE": [
            {"timestamp": "2026-12-18T00:00:00+05:30", "open": 1240.0, "high": 1250.0, "low": 1235.0, "close": 1246.0, "volume": 1000}
        ]
    }), encoding="utf-8")
    monkeypatch.setattr("intelligence.swing_alpha.DAILY_CACHE_PATH", fake_cache)
    sig_routes._DATA_QUALITY_CACHE.update({"sig": None, "payload": None, "refreshing": False})
    dq_calls = {"n": 0}
    orig_compute = sig_routes._compute_data_quality_audit

    async def _wrapped_compute(path):
        dq_calls["n"] += 1
        return await orig_compute(path)

    monkeypatch.setattr(sig_routes, "_compute_data_quality_audit", _wrapped_compute)
    d1 = await sig_routes.get_data_quality_audit()
    d2 = await sig_routes.get_data_quality_audit()
    assert d1["passed"] is True and d2["passed"] is True
    assert dq_calls["n"] == 1
    sig_routes._DATA_QUALITY_CACHE.update({"sig": None, "payload": None, "refreshing": False})


@pytest.mark.asyncio
async def test_swing_route_overlays_live_quotes_on_skipped_rows(monkeypatch):
    """list_swing_signals must overlay live_ltp/live_change_pct onto skipped_* buckets as well."""
    from api.routes import signals as sig_routes

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics.token.sig")
    sig_routes._SWING_CACHE.clear()

    monkeypatch.setattr(
        "intelligence.swing_alpha.score_latest_swing_universe",
        lambda **kw: {
            "status": "ok",
            "stale_days": 0,
            "all_ranked": [{"symbol": "TATASTEEL", "last_close": 160.0}],
            "recommendations": [],
            "skipped_cost_hurdle": [{"symbol": "TATASTEEL", "last_close": 160.0}],
            "skipped_unaffordable": [{"symbol": "BAJAJ-AUTO", "last_close": 10000.0}],
            "skipped_risk_veto": [{"symbol": "GAIL", "last_close": 188.0}],
            "skipped_liquidity": [],
        },
    )
    monkeypatch.setattr("intelligence.swing_alpha.get_swing_status", lambda: {"swing_oos_ready": False})
    monkeypatch.setattr("services.providers.upstox_market_data.get_market_data_token", lambda: "tok")

    async def _fake_batch(syms):
        return {
            "TATASTEEL": {"ltp": 163.2, "close": 160.0, "timestamp": "2026-12-18T10:00:00+00:00"},
            "BAJAJ-AUTO": {"ltp": 10351.0, "close": 10000.0, "timestamp": "2026-12-18T10:00:00+00:00"},
            "GAIL": {"ltp": 190.0, "close": 188.0, "timestamp": "2026-12-18T10:00:00+00:00"},
        }

    monkeypatch.setattr("services.providers.upstox_market_data.get_live_quotes_batch", _fake_batch)
    try:
        res = await sig_routes.list_swing_signals(capital=50_000.0)
        assert res["skipped_cost_hurdle"][0]["live_ltp"] == 163.2
        assert res["skipped_cost_hurdle"][0]["live_change_pct"] == 2.0
        assert res["skipped_unaffordable"][0]["live_ltp"] == 10351.0
        assert res["skipped_risk_veto"][0]["live_ltp"] == 190.0
    finally:
        sig_routes._SWING_CACHE.clear()


def test_demerged_tata_motors_entities_registered():
    """Post-demerger Tata Motors entities (TMPV, TMCV) are registered while TATAMOTORS stays unmapped."""
    from core.universe import SYMBOL_SECTORS
    from services.providers.upstox_market_data import INSTRUMENT_KEYS

    assert INSTRUMENT_KEYS["TMPV"] == "NSE_EQ|INE155A01022"
    assert INSTRUMENT_KEYS["TMCV"] == "NSE_EQ|INE1TAE01010"
    assert SYMBOL_SECTORS["TMPV"] == "AUTO"
    assert SYMBOL_SECTORS["TMCV"] == "AUTO"
    assert "TATAMOTORS" not in INSTRUMENT_KEYS


def test_allocate_swing_entries_broadest_affordable_basket():
    """Swing allocator picks the widest affordable basket while respecting sector caps and fee hurdle."""
    from intelligence.swing.allocation import EntryCandidate, allocate_swing_entries

    rows = [
        EntryCandidate(0, "B", 200.0, 9.0),
        EntryCandidate(1, "A", 5_100.0, 8.0),
        EntryCandidate(2, "A", 100.0, 2.7),
        EntryCandidate(3, "A", 200.0, 2.6),
        EntryCandidate(4, "C", 200.0, 1.5),
    ]
    budgets, expensive, blocked = allocate_swing_entries(
        rows,
        tranche_budget=25_000 / 3,
        position_cap=5_000,
        slots=4,
        held_sectors=["B", "B", "B"],
        sector_limit=3,
        edge_buffer=0.25,
        slippage_bps=5.0,
    )
    assert budgets == {2: pytest.approx(25_000 / 6), 3: pytest.approx(25_000 / 6)}
    assert expensive == 1
    assert blocked == 1


@pytest.mark.asyncio
async def test_daily_cache_refresh_skips_disk_rewrite_when_bars_unchanged(monkeypatch, tmp_path):
    """Unchanged weekend/closed-session daily refreshes must not rewrite JSON or bust caches."""
    from intelligence.swing import data_cache
    from services.providers import upstox_market_data as umd

    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "test-tok")
    monkeypatch.setattr(umd, "INSTRUMENT_KEYS", {"TCS": "NSE_EQ|INE467B01029"})
    bars = [
        {"timestamp": "2026-12-23T00:00:00+05:30", "open": 4000.0, "high": 4020.0, "low": 3990.0, "close": 4010.0, "volume": 1000},
        {"timestamp": "2026-12-24T00:00:00+05:30", "open": 4010.0, "high": 4030.0, "low": 4005.0, "close": 4025.0, "volume": 1100},
    ]
    cache_path = tmp_path / "daily.json"
    cache_path.write_text(json.dumps({"NIFTY50": bars, "TCS": bars}), encoding="utf-8")
    before_mtime = cache_path.stat().st_mtime_ns

    async def _same_bars(sym: str, days_back: int = 60):
        return [dict(b) for b in bars]

    monkeypatch.setattr(umd, "get_daily_history_v3", _same_bars)
    res = await data_cache.refresh_daily_cache_from_upstox_to(cache_path, days_back=60, full_refresh=False)
    assert res["status"] == "no_updates"
    assert res["updated_symbols"] == 0
    assert cache_path.stat().st_mtime_ns == before_mtime


def test_score_latest_swing_universe_reuses_panel_cache_across_capital(monkeypatch, tmp_path):
    """Changing capital across routes (/signals, /ask, /boss) reuses _LATEST_PANEL_CACHE cleanly."""
    import hashlib
    import io
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.dummy import DummyRegressor
    from intelligence import swing_alpha as sa_mod

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    sa_mod._LATEST_PANEL_CACHE.clear()
    sa_mod._LATEST_SWING_CACHE.clear()

    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "report.json"
    daily_path = tmp_path / "daily.json"
    daily_path.write_text("{}", encoding="utf-8")

    dummy_mdl = DummyRegressor(strategy="constant", constant=2.5).fit([[0.0]], [2.5])
    buf = io.BytesIO()
    joblib.dump({
        "run_id": "run-cache-test",
        "model": dummy_mdl,
        "feature_cols": ["ret_20"],
        "model_configuration": {"horizon_sessions": 15, "sizing_mode": "equal", "regime_throttling": False},
        "eligible_symbols": ["TCS"],
    }, buf)
    payload = buf.getvalue()
    model_path.write_bytes(payload)
    report_path.write_text(json.dumps({
        "schema_version": sa_mod.SWING_SCHEMA_VERSION,
        "run_id": "run-cache-test",
        "model_sha256": hashlib.sha256(payload).hexdigest(),
    }), encoding="utf-8")

    monkeypatch.setattr(sa_mod, "SWING_MODEL_PATH", model_path)
    monkeypatch.setattr(sa_mod, "SWING_REPORT_PATH", report_path)
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", daily_path)
    monkeypatch.setattr(
        "services.parquet_store.load_validated_daily_universe",
        lambda **kw: ({"NIFTY50": [{"close": 24000.0}], "TCS": [{"close": 4000.0}]}, {"source": "mock"}),
    )

    build_calls = {"n": 0}

    def _fake_panel(*a, **kw):
        build_calls["n"] += 1
        return pd.DataFrame([{
            "dt": pd.Timestamp("2026-12-24", tz="Asia/Kolkata"),
            "symbol": "TCS",
            "sector": "IT",
            "close": 4000.0,
            "ret_20": 2.0,
            "vol_20": 1.2,
            "addv_20_inr": 500_000_000.0,
            "mkt_above_sma200": 1.0,
            "mkt_above_sma50": 1.0,
            "mkt_vol_20": 12.0,
            "rsi14": 55.0,
            "sharpe_20": 1.0,
            "sma200_dist": 4.0,
            "sma20_dist": 1.5,
            "dist_20_high": -1.0,
            "dist_60_high": -2.0,
        }])

    monkeypatch.setattr(sa_mod, "build_swing_panel", _fake_panel)
    try:
        r1 = sa_mod.score_latest_swing_universe(capital=50_000.0)
        r2 = sa_mod.score_latest_swing_universe(capital=96_846.06)
        assert r1["status"] == "ok" and r2["status"] == "ok"
        assert build_calls["n"] == 1
        assert r1["capital"] == 50_000.0 and r2["capital"] == 96_846.06
    finally:
        sa_mod._LATEST_PANEL_CACHE.clear()
        sa_mod._LATEST_SWING_CACHE.clear()


@pytest.mark.asyncio
async def test_boss_route_uses_broker_total_equity(monkeypatch):
    from api.routes import agents as agents_route
    from trading import bot_engine as be_mod

    seen = {}

    class _Broker:
        async def get_account(self):
            return {"total_equity": 96846.06, "cash": 77573.06}

    async def _fake_boss(symbol: str, capital: float = 50_000.0, **kw):
        seen["symbol"] = symbol
        seen["capital"] = capital
        return {"symbol": symbol, "decision": "HOLD"}

    orig_broker = be_mod.engine.broker
    be_mod.engine.broker = _Broker()
    monkeypatch.setattr("intelligence.boss_agent.evaluate_symbol_boss", _fake_boss)
    try:
        res = await agents_route.get_boss_symbol_evaluation("RELIANCE")
        assert res["symbol"] == "RELIANCE"
        assert seen == {"symbol": "RELIANCE", "capital": 96846.06}
    finally:
        be_mod.engine.broker = orig_broker


def test_cross_sectional_blend_and_production_config_profile(monkeypatch, tmp_path):
    """cross_sectional_blend zeros mkt_* exposure and PRODUCTION_SWING_CFG validates cleanly."""
    import hashlib
    from core.experiment_config import PRODUCTION_SWING_CFG, get_swing_experiment_config
    from intelligence import swing_alpha as sa

    assert get_swing_experiment_config("production") == PRODUCTION_SWING_CFG
    assert PRODUCTION_SWING_CFG.total_allocation_pct == pytest.approx(90.0)
    assert PRODUCTION_SWING_CFG.max_positions == 5
    assert PRODUCTION_SWING_CFG.rebalance_step == 15
    assert PRODUCTION_SWING_CFG.sizing_mode == "hrp"

    rng = np.random.default_rng(11)
    n_rows = 120
    X = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_rows, len(SWING_FEATURE_COLUMNS))), columns=SWING_FEATURE_COLUMNS)
    y = pd.Series(0.5 - 0.8 * X["sector_rel_mom_60"] + rng.normal(0.0, 1.0, size=n_rows))
    pipe = sa._make_swing_pipeline(
        ridge_alpha=200.0,
        ensemble=True,
        model_family="stock_only_ml",
        target_mode="cross_sectional_excess",
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert np.isfinite(preds).all()

    ridge_est = pipe.named_steps["regressor"].named_estimators_["ridge"]
    mkt_indices = [i for i, c in enumerate(SWING_FEATURE_COLUMNS) if c.startswith("mkt_")]
    assert mkt_indices and all(ridge_est.coef_[i] == 0.0 for i in mkt_indices)
    assert not any(hasattr(pipe.named_steps["regressor"], attr) for attr in ("quality_blend", "bull_drift_cap_pct"))

    model_p = tmp_path / "swing_15d_model.joblib"
    rep_p = tmp_path / "swing_15d_report.json"
    model_p.write_bytes(b"prod-blend-model")
    sha = hashlib.sha256(b"prod-blend-model").hexdigest()
    rep_p.write_text(json.dumps({
        "schema_version": sa.SWING_SCHEMA_VERSION,
        "run_id": "prod-run-1",
        "model_sha256": sha,
        "swing_oos_ready": True,
        "model_configuration": {"config_profile": "production"},
        "experiment_config": PRODUCTION_SWING_CFG.to_dict(),
        "gates": {
            "locked_holdout_available": True, "data_quality_passed": True, "point_in_time_membership": True,
            "combined_oos_net_profit_positive": True, "combined_oos_profit_factor_ge_1_25": True,
            "combined_excess_alpha_95pct_ci_positive": True, "combined_period_pnl_95pct_ci_positive": True,
            "blind_holdout_net_profit_positive": True, "blind_holdout_all_offsets_profitable": True,
            "blind_holdout_excess_alpha_ci_positive": True, "blind_holdout_max_dd_within_10pct": True,
            "beats_nifty50_after_tax": True, "beats_equal_weight_after_tax": True, "deflated_sharpe_positive": True,
        },
        "summary": {},
        "dev_folds": [],
    }), encoding="utf-8")
    monkeypatch.setattr(sa, "SWING_MODEL_PATH", model_p)
    monkeypatch.setattr(sa, "SWING_REPORT_PATH", rep_p)
    status = sa.get_swing_status()
    assert status["state"] == "validated_oos"
    assert status["validation_current"] is True
    assert status["swing_oos_ready"] is True



