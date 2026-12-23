"""Tests for 15-day CNC swing alpha engine, token JWT expiry checks, and CNC product routing."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _make_jwt(exp_ts: float) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode("ascii").rstrip("=")
    payload_bytes = json.dumps({"sub": "user", "exp": int(exp_ts)}).encode("utf-8")
    payload = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    return f"{header}.{payload}." + ("sig" * 12)


def _make_synthetic_daily_universe(n_days: int = 920) -> dict[str, list[dict]]:
    rng = np.random.default_rng(7)
    dates = []
    from datetime import date, timedelta

    cur = date(2023, 1, 2)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(f"{cur.isoformat()}T00:00:00+05:30")
        cur += timedelta(days=1)

    mkt_ret = rng.normal(0.0004, 0.008, size=n_days)
    mkt_close = 20000.0 * np.cumprod(1.0 + mkt_ret)
    data: dict[str, list[dict]] = {
        "NIFTY50": [
            {
                "timestamp": dates[i],
                "open": float(mkt_close[i] * 0.999),
                "high": float(mkt_close[i] * 1.005),
                "low": float(mkt_close[i] * 0.995),
                "close": float(mkt_close[i]),
                "volume": 1000000,
            }
            for i in range(n_days)
        ]
    }
    symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "ITC", "LT"]
    for s_idx, sym in enumerate(symbols):
        drift = 0.0002 * ((s_idx % 3) + 1)
        rets = rng.normal(drift, 0.013, size=n_days) + 0.5 * mkt_ret
        closes = (1000.0 + s_idx * 250.0) * np.cumprod(1.0 + rets)
        data[sym] = [
            {
                "timestamp": dates[i],
                "open": float(closes[i] * (1.0 + rng.normal(0, 0.002))),
                "high": float(closes[i] * 1.012),
                "low": float(closes[i] * 0.988),
                "close": float(closes[i]),
                "volume": int(500000 + s_idx * 10000 + rng.integers(0, 50000)),
            }
            for i in range(n_days)
        ]
    return data


def test_swing_alpha_trains_evaluates_and_respects_sector_cap(monkeypatch, tmp_path: Path) -> None:
    from intelligence import swing_alpha as sa

    monkeypatch.setattr(sa, "SWING_MODEL_PATH", tmp_path / "swing_15d_candidate.joblib")
    monkeypatch.setattr(sa, "SWING_REPORT_PATH", tmp_path / "swing_15d_report.json")

    hist = _make_synthetic_daily_universe(1050)
    report = sa.train_and_evaluate_swing_alpha(
        hist,
        initial_capital=50_000.0,
        holdout_sessions=120,
        save_artifacts=True,
    )

    assert len(report["dev_folds"]) == 5
    assert report["gates"]["locked_holdout_available"] is False
    assert report["swing_oos_ready"] is False
    assert "blind_holdout" in report
    assert "combined_oos_net_profit_positive" in report["gates"]
    assert "blind_holdout_all_offsets_profitable" in report["gates"]
    assert report["strategy_rules"]["product"] == "D"
    assert sa.SWING_MODEL_PATH.is_file()
    assert sa.SWING_REPORT_PATH.is_file()
    assert sa.get_swing_status()["validation_current"] is True
    for fold in report["dev_folds"]:
        assert fold["training_label_end"] < fold["first_test_date"]
    from intelligence.monte_carlo_agent import evaluate_live_swing_stress
    stress = evaluate_live_swing_stress(n_simulations=50, save_report=False)
    assert stress["run_id"] == report["run_id"]
    assert stress["model_sha256"] == report["model_sha256"]

    scored = sa.score_latest_swing_universe(hist, capital=50_000.0)
    assert scored["status"] == "ok"
    assert len(scored["all_ranked"]) == 8
    assert len(scored["recommendations"]) <= 4
    assert scored["ensemble_weights"]["swing_ensemble"] == 1.0
    assert scored["sizing_mode"] == "equal"
    assert all(r["suggested_budget_inr"] <= 2083.34 for r in scored["all_ranked"])
    assert all(r["meta_win_probability"] is None for r in scored["all_ranked"])
    sector_counts: dict[str, int] = {}
    for rec in scored["recommendations"]:
        sector_counts[rec["sector"]] = sector_counts.get(rec["sector"], 0) + 1
        assert rec["predicted_15d_gross_pct"] > sa.SWING_DELIVERY_RT_COST_PCT
        assert rec["product"] == "D"
    assert all(c <= sa.SWING_MAX_PER_SECTOR for c in sector_counts.values())
    manifest = json.loads(sa.SWING_REPORT_PATH.read_text())
    manifest["swing_oos_ready"] = True
    manifest["gates"] = dict.fromkeys(manifest["gates"], True)
    manifest["gates"]["beats_nifty50_after_tax"] = "false"
    sa.SWING_REPORT_PATH.write_text(json.dumps(manifest))
    assert sa.get_swing_status()["swing_oos_ready"] is False
    sa.SWING_MODEL_PATH.write_bytes(b"wrong model")
    assert not sa.get_swing_status()["validation_current"]
    assert sa.score_latest_swing_universe(hist)["status"] == "stale_or_mismatched_artifact"


def test_future_member_cannot_change_past_features(monkeypatch):
    import pandas as pd
    from backtesting.historical_constituents import NIFTY50_CONSTITUENT_WINDOWS
    from intelligence.swing_alpha import build_swing_panel
    hist = _make_synthetic_daily_universe(260)
    monkeypatch.setitem(NIFTY50_CONSTITUENT_WINDOWS, "TCS", ("2099-01-01", None))
    before = build_swing_panel(hist, include_targets=False, pit_filter=True)
    del hist["TCS"]
    after = build_swing_panel(hist, include_targets=False, pit_filter=True)
    assert not before.empty
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))


@pytest.mark.asyncio
async def test_token_status_and_update_detect_jwt_expiry(monkeypatch, client) -> None:
    from api.routes import token as token_mod

    expired_jwt = _make_jwt(time.time() - 3600)
    valid_jwt = _make_jwt(time.time() + 7200)
    analytics_jwt = _make_jwt(time.time() + 86400 * 30)

    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", expired_jwt)
    monkeypatch.delenv("UPSTOX_ANALYTICS_TOKEN", raising=False)

    res = await client.get("/api/v1/token/status")
    assert res.status_code == 200
    body = res.json()
    assert body["token_set"] is True
    assert body["token_valid"] is False
    assert body["token_expired"] is True
    assert body["analytics_token_valid"] is False

    saved_env: dict[str, str] = {}
    monkeypatch.setattr(token_mod, "_update_env_var", lambda k, v: saved_env.__setitem__(k, v))

    bad_upd = await client.post("/api/v1/token/update", json={"access_token": expired_jwt})
    assert bad_upd.status_code == 200
    assert bad_upd.json()["success"] is False
    assert "expired" in bad_upd.json()["error"].lower()

    ok_upd = await client.post(
        "/api/v1/token/update",
        json={"access_token": valid_jwt, "analytics_token": analytics_jwt},
    )
    assert ok_upd.status_code == 200
    assert ok_upd.json()["success"] is True
    assert saved_env["UPSTOX_ACCESS_TOKEN"] == valid_jwt
    assert saved_env["UPSTOX_ANALYTICS_TOKEN"] == analytics_jwt

    res2 = await client.get("/api/v1/token/status")
    b2 = res2.json()
    assert b2["token_valid"] is True
    assert b2["token_expired"] is False
    assert b2["analytics_token_valid"] is True
    assert b2["valid_remaining_hours"] is not None and b2["valid_remaining_hours"] > 1.5

    one_year_jwt = _make_jwt(time.time() + 86400 * 365)
    long_upd = await client.post("/api/v1/token/update", json={"access_token": one_year_jwt})
    assert long_upd.status_code == 200
    assert long_upd.json()["success"] is True
    b3 = (await client.get("/api/v1/token/status")).json()
    assert b3["token_valid"] is True
    assert b3["token_expired"] is False
    assert b3["valid_remaining_days"] >= 364.9


@pytest.mark.asyncio
async def test_swing_signals_and_paper_scan_endpoints(monkeypatch, client) -> None:
    from api.routes import bot as bot_mod
    from intelligence import swing_alpha as sa
    from trading.paper_broker import PaperBroker

    fake_scored = {
        "status": "ok",
        "data_source": "cached_upstox_daily",
        "as_of": "2026-11-27T00:00:00+05:30",
        "stale_days": 1,
        "nifty_above_sma200": True,
        "nifty_above_sma50": True,
        "capital": 50000.0,
        "tranche_slot_pct": 3.33,
        "recommendations": [
            {
                "rank": 1,
                "symbol": "INFY",
                "sector": "IT",
                "direction": "LONG",
                "product": "D",
                "horizon_sessions": 15,
                "last_close": 1500.0,
                "predicted_15d_gross_pct": 2.1,
                "predicted_15d_net_pct": 1.78,
                "suggested_tranche_pct": 3.33,
                "suggested_budget_inr": 1665.0,
                "suggested_qty": 1,
            }
        ],
        "all_ranked": [],
    }
    monkeypatch.setattr(
        sa,
        "score_latest_swing_universe",
        lambda capital=50_000.0, **_kwargs: dict(fake_scored),
    )
    monkeypatch.setattr(bot_mod.engine, "broker", PaperBroker(initial_capital=50_000.0))

    sig_resp = await client.get("/api/v1/signals/swing")
    assert sig_resp.status_code == 200
    assert sig_resp.json()["recommendations"][0]["symbol"] == "INFY"

    async def fake_quote(sym):
        from datetime import datetime, timezone
        return {"symbol": sym, "ltp": 1500.0, "timestamp": datetime.now(timezone.utc).isoformat(),
                "best_bid": 1499.9, "best_ask": 1500.1, "bid_qty": 50, "ask_qty": 50}

    monkeypatch.setattr("services.providers.upstox_market_data.get_live_quote", fake_quote)
    from services.quote_validation import prior_weekday
    fake_scored["as_of"] = "2010-01-01T00:00:00+05:30"
    blocked = await client.post("/api/v1/bot/swing/paper-scan?execute=true")
    assert blocked.json()["reason"] == "STALE_OR_MISSING_DAILY_SCORE"
    assert await bot_mod.engine.broker.get_positions() == []
    fake_scored["as_of"] = f"{prior_weekday()}T00:00:00+05:30"
    scan_resp = await client.post("/api/v1/bot/swing/paper-scan?execute=true")
    assert scan_resp.status_code == 200
    scan_body = scan_resp.json()
    assert scan_body["executed"] is True
    assert len(scan_body["orders"]) == 1
    assert scan_body["orders"][0]["result"]["status"] == "FILLED"


@pytest.mark.asyncio
async def test_live_broker_supports_cnc_delivery_product(monkeypatch) -> None:
    from trading import live_broker as lb_mod

    captured_payloads = []

    class _Resp:
        def raise_for_status(self): return None
        def json(self): return {"data": {"order_id": "CNC-1"}}

    class _Client:
        def __init__(self, timeout: float = 8.0): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return None
        async def post(self, url: str, headers=None, json=None):
            captured_payloads.append(json)
            return _Resp()

    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "dummy-rest-token")
    safe_cfg = SimpleNamespace(live_trading_enabled=True, emergency_kill_switch_active=False)
    monkeypatch.setattr("intelligence.readiness.get_readiness_snapshot", lambda: {"live_capital_ready": True})
    monkeypatch.setattr(lb_mod, "get_settings", lambda: safe_cfg)
    monkeypatch.setattr(lb_mod, "settings", safe_cfg)
    monkeypatch.setattr(lb_mod.httpx, "AsyncClient", _Client)
    from trading.live_state import get_live_safety_store
    get_live_safety_store().set_cash_baseline(42000.0, operator="test", reason="verified test account baseline")

    broker = lb_mod.LiveBroker("k", "s", "https://127.0.0.1")
    res = await broker.place_order("NSE_EQ|INE009A01021", "BUY", 1, "MARKET", price=1500.0, product="D")
    assert res["status"] == "EXCHANGE_PENDING"
    assert captured_payloads[0]["product"] == "D"


def test_winsorizer_clips_outliers_and_sectors_prevent_unmapped_collapse() -> None:
    from intelligence.swing_alpha import _QuantileWinsorizer, build_swing_panel
    from trading.bot_engine import SYMBOL_SECTORS

    X_tr = np.vstack([np.linspace(-2.0, 2.0, 100), np.linspace(0.0, 10.0, 100)]).T
    w = _QuantileWinsorizer(0.01, 0.99).fit(X_tr)
    clipped = w.transform(np.array([[-999.0, 999.0]]))
    assert clipped[0, 0] > -2.1
    assert clipped[0, 1] < 10.1

    for next50_sym in ("HAL", "INDIGO", "COFORGE", "VBL", "DLF", "SHRIRAMFIN"):
        assert next50_sym in SYMBOL_SECTORS

    synth = _make_synthetic_daily_universe(240)
    base_candles = synth["RELIANCE"]
    custom = {
        "NIFTY50": synth["NIFTY50"],
        "CUSTOM_ALPHA": base_candles,
        "CUSTOM_BETA": base_candles,
        "CUSTOM_GAMMA": base_candles,
    }
    panel = build_swing_panel(custom, include_targets=False)
    sectors = set(panel["sector"].unique())
    assert sectors == {"UNMAPPED:CUSTOM_ALPHA", "UNMAPPED:CUSTOM_BETA", "UNMAPPED:CUSTOM_GAMMA"}


def test_swing_panel_deduplicates_renamed_isin_and_builds_excess_target() -> None:
    from intelligence.swing_alpha import build_swing_panel

    history = _make_synthetic_daily_universe(260)
    history["ETERNAL"] = history["RELIANCE"]
    history["ZOMATO"] = history["RELIANCE"]
    panel = build_swing_panel(history, include_targets=True)

    assert "ZOMATO" not in set(panel["symbol"])
    assert "ETERNAL" in set(panel["symbol"])
    valid = panel.dropna(subset=["fwd_15d", "fwd_15d_excess"])
    centered = valid.groupby("dt")["fwd_15d_excess"].mean()
    assert np.allclose(centered.to_numpy(), 0.0, atol=1e-10)


def test_swing_regime_allocation_is_bounded_and_volatility_aware() -> None:
    from intelligence.swing_alpha import _regime_allocation_pct

    assert _regime_allocation_pct(0.0, 10.0) == 0.0
    assert _regime_allocation_pct(1.0, 15.0) == 50.0
    assert _regime_allocation_pct(1.0, 25.0) == 32.0  # continuous vol target: 50 * (16 / 25)
    assert _regime_allocation_pct(1.0, 30.0) == 0.0


def test_block_bootstrap_keeps_rebalance_offsets_as_separate_series() -> None:
    from intelligence.swing_alpha import block_bootstrap_mean_ci

    offsets = [[1.0, 1.0, 100.0, 100.0], [100.0, 100.0, 1.0, 1.0]]
    result = block_bootstrap_mean_ci(offsets, block_size=2)

    assert result is not None
    assert result == block_bootstrap_mean_ci(offsets, block_size=2)


def test_excess_return_training_uses_one_combined_cross_section() -> None:
    from intelligence.swing_alpha import train_and_evaluate_swing_alpha

    core = _make_synthetic_daily_universe(1050)
    extra = {
        "EXTRA_ALPHA": core["RELIANCE"],
        "EXTRA_BETA": core["TCS"],
    }
    report = train_and_evaluate_swing_alpha(
        core,
        holdout_sessions=120,
        save_artifacts=False,
        extra_training_data=extra,
        target_mode="cross_sectional_excess",
        ridge_alpha=500.0,
        regime_throttling=True,
        inverse_volatility=True,
    )

    assert report["model_configuration"]["target_column"] == "fwd_15d_excess"
    assert report["training_symbols_count"] == 10
    assert report["symbols_count"] == 8
    assert report["training_samples"] > report["labeled_samples"]
    assert report["model_configuration"]["regime_throttling"] is True
    assert report["model_configuration"]["inverse_volatility"] is True


def test_swing_trailing_stop_uses_shared_execution_config() -> None:
    from trading.bot_engine import (
        _is_swing_entry_gap_acceptable,
        _update_swing_trailing_stop,
        SWING_TRAILING_ACTIVATION_PCT,
        SWING_TRAILING_LOCK_PCT,
        SWING_ENTRY_MAX_GAP_PCT,
    )
    from core.experiment_config import SwingExperimentConfig

    cfg = SwingExperimentConfig()
    assert SWING_TRAILING_ACTIVATION_PCT == cfg.trail_arm_pct
    assert SWING_TRAILING_LOCK_PCT == cfg.trail_lock_pct
    assert SWING_ENTRY_MAX_GAP_PCT == cfg.entry_max_gap_pct
    position: dict = {}
    assert _update_swing_trailing_stop(position, 100.0, 105.4) is True
    assert position["trailing_stop_active"] is False
    assert _update_swing_trailing_stop(position, 100.0, 105.5) is True
    assert position["trailing_stop_active"] is True
    expected_stop = round(100.0 * (1.0 + SWING_TRAILING_LOCK_PCT / 100.0), 4)
    assert position["trailing_stop_price"] == expected_stop
    assert _update_swing_trailing_stop(position, 100.0, 103.0) is False
    assert position["highest_price"] == 105.5
    assert position["trailing_stop_price"] == 102.2


def test_swing_research_and_runtime_share_directional_entry_gap_rules() -> None:
    from core.experiment_config import SwingExperimentConfig
    from intelligence.swing.backtest import SWING_ENTRY_MAX_GAP_PCT, SWING_ENTRY_MIN_GAP_PCT
    from trading.bot_engine import _is_swing_entry_gap_acceptable

    cfg = SwingExperimentConfig()
    assert (SWING_ENTRY_MIN_GAP_PCT, SWING_ENTRY_MAX_GAP_PCT) == (
        cfg.entry_min_gap_pct,
        cfg.entry_max_gap_pct,
    )
    assert _is_swing_entry_gap_acceptable(102.0, 100.0)
    assert _is_swing_entry_gap_acceptable(96.0, 100.0)
    assert not _is_swing_entry_gap_acceptable(106.0, 100.0)
    assert not _is_swing_entry_gap_acceptable(94.0, 100.0)
    assert not _is_swing_entry_gap_acceptable(float("nan"), 100.0)


def test_swing_status_rejects_validation_from_old_execution_schema(monkeypatch, tmp_path: Path) -> None:
    from core.experiment_config import SwingExperimentConfig
    from intelligence import swing_alpha as sa

    monkeypatch.setattr(sa, "SWING_MODEL_PATH", tmp_path / "candidate.joblib")
    monkeypatch.setattr(sa, "SWING_REPORT_PATH", tmp_path / "report.json")
    sa.SWING_MODEL_PATH.write_bytes(b"research-only-placeholder")
    old_report = {
        "schema_version": sa.SWING_SCHEMA_VERSION - 1,
        "swing_oos_ready": True,
        "experiment_config": SwingExperimentConfig().to_dict(),
    }
    sa.SWING_REPORT_PATH.write_text(json.dumps(old_report), encoding="utf-8")

    status = sa.get_swing_status()

    assert status["state"] == "stale_validation"
    assert status["validation_current"] is False
    assert status["swing_oos_ready"] is False


@pytest.mark.asyncio
async def test_daily_oauth_exchange_and_access_update_preserve_permanent_keys(monkeypatch, client) -> None:
    from api.routes import token as token_mod
    from trading import bot_engine

    expired_access = _make_jwt(time.time() - 3600)
    fresh_access = _make_jwt(time.time() + 43200)
    annual_analytics = _make_jwt(time.time() + 86400 * 360)

    monkeypatch.setenv("UPSTOX_API_KEY", "perm_key_12345678")
    monkeypatch.setenv("UPSTOX_API_SECRET", "perm_secret_99")
    monkeypatch.setenv("UPSTOX_REDIRECT_URI", "https://127.0.0.1")
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", annual_analytics)
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", expired_access)

    status_resp = await client.get("/api/v1/token/status")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["permanent_credentials_ready"] is True
    assert status_body["token_expired"] is True
    assert status_body["analytics_token_valid"] is True

    written_env: dict[str, str] = {}
    monkeypatch.setattr(token_mod, "_update_env_var", lambda k, v: written_env.__setitem__(k, v))

    class _FakeResp:
        status_code = 200
        text = '{"access_token": "ok"}'

        def json(self) -> dict[str, str]:
            return {"access_token": fresh_access}

    class _FakeClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def post(self, url: str, headers=None, data=None):
            assert data["client_id"] == "perm_key_12345678"
            assert data["client_secret"] == "perm_secret_99"
            assert data["code"] == "DAILY_CODE_42"
            return _FakeResp()

    monkeypatch.setattr(token_mod.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(bot_engine.engine, "broker", object())

    ex_resp = await client.post("/api/v1/token/exchange", json={"code": "https://127.0.0.1/?code=DAILY_CODE_42&state=x"})
    assert ex_resp.status_code == 200
    ex_body = ex_resp.json()
    assert ex_body["success"] is True
    assert ex_body["permanent_credentials_preserved"] is True
    # Daily exchange only rewrote UPSTOX_ACCESS_TOKEN; permanent keys/analytics remained untouched.
    assert list(written_env.keys()) == ["UPSTOX_ACCESS_TOKEN"]
    assert written_env["UPSTOX_ACCESS_TOKEN"] == fresh_access
    assert os.environ["UPSTOX_API_KEY"] == "perm_key_12345678"
    assert os.environ["UPSTOX_API_SECRET"] == "perm_secret_99"
    assert os.environ["UPSTOX_ANALYTICS_TOKEN"] == annual_analytics
    assert bot_engine.engine.broker is None

    # Direct daily token paste likewise updates only UPSTOX_ACCESS_TOKEN.
    written_env.clear()
    fresh_access_2 = _make_jwt(time.time() + 50000)
    upd_resp = await client.post("/api/v1/token/update", json={"access_token": fresh_access_2})
    assert upd_resp.status_code == 200
    assert upd_resp.json()["permanent_credentials_preserved"] is True
    assert list(written_env.keys()) == ["UPSTOX_ACCESS_TOKEN"]
    assert written_env["UPSTOX_ACCESS_TOKEN"] == fresh_access_2


def test_update_env_var_and_upstox_login_preserve_permanent_env(monkeypatch, tmp_path) -> None:
    import runpy
    import dotenv
    import requests
    from api.routes import token as token_mod

    env_file = tmp_path / ".env"
    env_file.write_text(
        "UPSTOX_API_KEY=perm_key_9999\n"
        "UPSTOX_API_SECRET=perm_sec_88\n"
        "UPSTOX_ANALYTICS_TOKEN=perm_analytics_tok\n",
        encoding="utf-8",
    )

    fake_token_file = tmp_path / "backend" / "api" / "routes" / "token.py"
    fake_token_file.parent.mkdir(parents=True, exist_ok=True)
    fake_token_file.write_text("", encoding="utf-8")

    monkeypatch.setattr(token_mod, "__file__", str(fake_token_file))
    token_mod._update_env_var("UPSTOX_ACCESS_TOKEN", "fresh_daily_tok\nignored_second_line")
    written = env_file.read_text(encoding="utf-8")
    assert "UPSTOX_API_KEY=perm_key_9999" in written
    assert "UPSTOX_API_SECRET=perm_sec_88" in written
    assert "UPSTOX_ANALYTICS_TOKEN=perm_analytics_tok" in written
    assert "UPSTOX_ACCESS_TOKEN=fresh_daily_tok" in written

    # Verify CLI upstox_login.py updates only UPSTOX_ACCESS_TOKEN in .env
    saved_cli: list[tuple[str, str]] = []
    monkeypatch.setenv("UPSTOX_API_KEY", "perm_key_9999")
    monkeypatch.setenv("UPSTOX_API_SECRET", "perm_sec_88")
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: True)
    monkeypatch.setattr(token_mod, "_update_env_var", lambda k, v: saved_cli.append((k, v)))
    monkeypatch.setattr("builtins.input", lambda _prompt="": "https://127.0.0.1/?code=CLI_CODE_7")

    class _CliResp:
        def raise_for_status(self): return None
        def json(self): return {"access_token": "cli_daily_" + ("x" * 55)}

    monkeypatch.setattr(requests, "post", lambda *a, **k: _CliResp())
    login_path = str(Path(__file__).resolve().parent.parent / "upstox_login.py")
    runpy.run_path(login_path, run_name="test_cli_save")
    assert len(saved_cli) == 1 and saved_cli[0][0] == "UPSTOX_ACCESS_TOKEN"
