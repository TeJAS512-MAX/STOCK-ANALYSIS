"""Tests for PyTorch TemporalAlphaPatchNet, Conformal Uncertainty, Financial NLP, and Multi-Turn Chat."""
from __future__ import annotations

import numpy as np
import torch
from fastapi.testclient import TestClient


def test_pytorch_temporal_alpha_patch_net_and_ic_loss():
    from intelligence.deep_quant_net import (
        CrossSectionalICQuantileLoss,
        SEQ_FEATURE_COLS,
        SEQ_LOOKBACK,
        TemporalAlphaPatchNet,
    )

    net = TemporalAlphaPatchNet(n_features=len(SEQ_FEATURE_COLS))
    x = torch.randn(16, SEQ_LOOKBACK, len(SEQ_FEATURE_COLS))
    y = torch.randn(16) * 2.0
    out = net(x)
    assert out.shape == (16, 3)
    # Monotonic quantiles q10 <= q50 <= q90 strictly enforced
    assert torch.all(out[:, 0] <= out[:, 1] + 1e-6)
    assert torch.all(out[:, 1] <= out[:, 2] + 1e-6)

    loss_fn = CrossSectionalICQuantileLoss()
    loss = loss_fn(out, y)
    assert torch.isfinite(loss)
    loss.backward()


def test_sme_finance_responses_reflect_actual_state_without_hardcoded_companies(monkeypatch):
    from finance.cns import CentralNervousSystem

    cns = CentralNervousSystem()
    cns.reset_user_business(
        company_name="Mehta Components Pvt Ltd",
        bank_cash=20_000.0,
        tax_vault=0.0,
        monthly_burn=150_000.0,
        use_live_date=False,
    )
    cns.add_custom_invoice("Zebra Motors", 500_000.0, gst_rate=0.18, due_days=30)
    monkeypatch.setattr(cns.assistant, "try_answer", lambda msg, history=None: None)

    health_res = cns.process_user_message("General liquidity review")
    assert "Mehta Components Pvt Ltd" in health_res["plain_language_summary"]
    assert "Reliance Infra" not in health_res["causal_explanation"]

    res = cns.process_user_message("activate cash bridge")
    assert "Zebra Motors" in " ".join(res["top_recommended_actions"])
    assert "Reliance" not in " ".join(res["top_recommended_actions"])
    assert res["cash_bridge"] is not None


def test_refresh_daily_cache_repairs_corporate_split_seam(tmp_path, monkeypatch):
    import asyncio
    import json
    from intelligence import swing_alpha as sa_mod
    from services.providers import upstox_market_data as umd

    cache_file = tmp_path / "historical_candles_upstox_daily.json"
    seeded = {
        "TECHM": [
            {"timestamp": "2026-10-28T00:00:00+05:30", "open": 1770.0, "high": 1785.0, "low": 1765.0, "close": 1776.6, "volume": 1000},
            {"timestamp": "2026-10-29T00:00:00+05:30", "open": 1776.0, "high": 1780.0, "low": 1760.0, "close": 1769.6, "volume": 1100},
            {"timestamp": "2026-10-30T00:00:00+05:30", "open": 1772.0, "high": 1795.0, "low": 1768.0, "close": 1790.8, "volume": 1200},
            {"timestamp": "2026-11-02T00:00:00+05:30", "open": 890.0, "high": 898.0, "low": 885.0, "close": 893.4, "volume": 2400},
        ],
        "INFY": [
            {"timestamp": "2026-10-30T00:00:00+05:30", "open": 1495.0, "high": 1505.0, "low": 1490.0, "close": 1500.0, "volume": 1000},
            {"timestamp": "2026-11-02T00:00:00+05:30", "open": 1502.0, "high": 1515.0, "low": 1498.0, "close": 1510.0, "volume": 1050},
        ],
    }
    cache_file.write_text(json.dumps(seeded), encoding="utf-8")
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", cache_file)
    monkeypatch.setattr(umd, "get_market_data_token", lambda: "valid_dummy_token")

    fetch_days_seen: list[tuple[str, int]] = []

    async def fake_history_v3(sym: str, days_back: int = 30):
        fetch_days_seen.append((sym, days_back))
        if sym == "TECHM":
            recent = [
                {"timestamp": "2026-10-28T00:00:00+05:30", "open": 885.0, "high": 892.5, "low": 882.5, "close": 888.3, "volume": 2000},
                {"timestamp": "2026-10-29T00:00:00+05:30", "open": 888.0, "high": 890.0, "low": 880.0, "close": 884.8, "volume": 2200},
                {"timestamp": "2026-10-30T00:00:00+05:30", "open": 886.0, "high": 897.5, "low": 884.0, "close": 895.4, "volume": 2400},
                {"timestamp": "2026-11-02T00:00:00+05:30", "open": 890.0, "high": 898.0, "low": 885.0, "close": 893.4, "volume": 2400},
            ]
            if days_back >= 3650:
                return [
                    {"timestamp": "2026-10-27T00:00:00+05:30", "open": 875.0, "high": 884.0, "low": 872.0, "close": 880.0, "volume": 1900},
                    *recent,
                ]
            return recent
        return seeded["INFY"]

    monkeypatch.setattr(umd, "get_daily_history_v3", fake_history_v3)

    res = asyncio.run(sa_mod.refresh_daily_cache_from_upstox(days_back=30, full_refresh=False))
    assert res["status"] == "ok"
    assert res["repaired_split_symbols"] == ["TECHM"]
    assert ("TECHM", 3650) in fetch_days_seen
    assert ("INFY", 3650) not in fetch_days_seen

    updated = json.loads(cache_file.read_text(encoding="utf-8"))
    techm_by_date = {b["timestamp"][:10]: b["close"] for b in updated["TECHM"]}
    assert techm_by_date["2026-10-30"] == 895.4
    assert techm_by_date["2026-10-27"] == 880.0


def test_bot_train_endpoint(tmp_path, monkeypatch):
    import asyncio
    import json
    from main import app
    from core import config as cfg_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import meta_agent as meta_mod
    from intelligence import monte_carlo_agent as mc_mod
    from intelligence import readiness as r_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from backtesting import historical_fetcher as hf_mod
    from backtesting import metrics as bm_mod
    from services import parquet_store as pq_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    monkeypatch.setattr(cfg_mod.get_settings(), "live_trading_enabled", False)

    cache_file = tmp_path / "daily_cache.json"
    cache_file.write_text(
        json.dumps({"RELIANCE": [{"timestamp": "2026-11-30T00:00:00+05:30", "close": 1400.0}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sa_mod, "DAILY_CACHE_PATH", cache_file)

    async def fake_refresh(days_back: int = 45, full_refresh: bool = False):
        return {"status": "ok", "updated_symbols": 1, "repaired_split_symbols": ["TECHM"]}

    monkeypatch.setattr(sa_mod, "refresh_daily_cache_from_upstox", fake_refresh)
    monkeypatch.setattr(
        sa_mod,
        "train_and_evaluate_swing_alpha",
        lambda historical_data, **kwargs: {
            "swing_oos_ready": True,
            "data_through": "2026-11-30T00:00:00+05:30",
            "symbols_count": 66,
            "labeled_samples": 148000,
            "gates": {"blind_holdout_net_profit_positive": True},
            "summary": {"combined_net_profit": 35100.5, "combined_profit_factor": 1.56, "combined_outperformance_vs_benchmark": 8200.0},
            "blind_holdout": {"mean_net_profit": 1450.25, "min_offset_net_profit": 840.0, "max_offset_net_profit": 1910.0, "mean_daily_spearman_ic": 0.028, "worst_offset_max_drawdown_pct": 8.1},
        },
    )
    monkeypatch.setattr(
        dq_mod,
        "train_and_evaluate_deep_swing_net",
        lambda historical_data, **kwargs: {
            "passed_blind_holdout": True,
            "data_through": "2026-11-30T00:00:00+05:30",
            "symbols_count": 66,
            "total_sequence_samples": 146000,
            "conformal_calibration": {"prod_conformal_q90_pct": 2.75, "blind_holdout_empirical_coverage_pct": 84.5},
            "blind_holdout": {"mean_net_profit": 1180.4, "min_offset_net_profit": 850.0, "max_offset_net_profit": 1620.0, "mean_daily_spearman_ic": 0.011},
        },
    )
    monkeypatch.setattr(
        r_mod,
        "get_readiness_snapshot",
        lambda: {
            "paper_ready": True,
            "swing_oos_ready": True,
            "intraday_oos_ready": False,
            "live_capital_ready": False,
            "live_trading_enabled": False,
            "recommended_strategy": "swing_15d_cnc_delivery",
            "blocking_reasons": ["daily_model_qualified"],
        },
    )
    monkeypatch.setattr(
        sa_mod,
        "score_latest_swing_universe",
        lambda capital=50_000.0: {
            "recommendations": [
                {"rank": 1, "symbol": "INFY", "sector": "IT", "last_close": 1520.0, "predicted_15d_net_pct": 2.1, "predicted_15d_gross_pct": 2.42, "suggested_budget_inr": 4900.0, "suggested_qty": 3},
            ]
        },
    )

    async def fake_fetch_30m(**kwargs):
        return {"RELIANCE": [{"timestamp": "2026-11-30T00:00:00+05:30", "open": 1400.0, "high": 1410.0, "low": 1390.0, "close": 1400.0, "volume": 1000}]}

    monkeypatch.setattr(hf_mod, "fetch_historical_data", fake_fetch_30m)
    monkeypatch.setattr(pq_mod, "save_universe_parquet", lambda *args, **kwargs: 1)
    monkeypatch.setattr(mc_mod, "evaluate_live_swing_stress", lambda **kwargs: {"stress_gate_passed": True})
    monkeypatch.setattr(r_mod, "evaluate_system_readiness", lambda **kwargs: r_mod.get_readiness_snapshot())
    monkeypatch.setattr(bm_mod, "generate_backtest_html_report", lambda **kwargs: "<html>mock</html>")
    monkeypatch.setattr(meta_mod, "snapshot_model_artifacts", lambda **kwargs: {"version_tag": "mock-test", "files_backed_up": 0})

    paper = PaperBroker(initial_capital=50_000.0, state_path=None)

    async def fake_ensure_broker():
        return paper

    async def fake_run_cycle(auto_strategy="swing_cnc"):
        return {
            "cycle": 7,
            "auto_strategy": auto_strategy or "swing_cnc",
            "timestamp": "2026-11-30T04:30:00+00:00",
            "quotes_refreshed": 1,
            "protected_swing_symbols": [],
            "swing_summary": {"status": "evaluated", "orders_placed": 0},
            "account": await paper.get_account(),
        }

    monkeypatch.setattr(be_mod.engine, "_ensure_broker", fake_ensure_broker)
    monkeypatch.setattr(be_mod.engine, "run_single_cycle", fake_run_cycle)

    with TestClient(app) as client:
        train_resp = client.post(
            "/api/v1/bot/train",
            json={"days_back": 45, "epochs": 2, "run_paper_cycle": True, "auto_strategy": "swing_cnc", "target_profit_inr": 1000.0},
        )
        assert train_resp.status_code == 200
        tb = train_resp.json()
        assert tb["status"] == "ok"
        assert tb["cache_refresh"]["repaired_split_symbols"] == ["TECHM"]
        assert tb["swing_model"]["blind_holdout_net_profit_inr"] == 1450.25
        assert tb["pytorch_model"]["blind_holdout_net_profit_inr"] == 1180.4
        assert tb["top_swing_candidates"][0]["symbol"] == "INFY"
        assert tb["paper_cycle"]["cycle"] == 7
        assert tb["paper_cycle"]["target_profit_inr"] == 1000.0
        assert tb["paper_cycle"]["remaining_to_target_inr"] == 1000.0

    # Fail-closed guard: live non-paper broker cannot be executed via paper-trading step
    class _LiveGuardBroker:
        is_paper = False

    async def fake_live_broker():
        return _LiveGuardBroker()

    monkeypatch.setattr(be_mod.engine, "_ensure_broker", fake_live_broker)
    blocked = asyncio.run(tp_mod.run_live_paper_trading_step(auto_strategy="swing_cnc", target_profit_inr=1000.0))
    assert blocked["status"] == "blocked"
