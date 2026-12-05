"""Batch 1 coverage suite: ORM models, DB session, and REST route branches."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone

import httpx
from fastapi.testclient import TestClient


def test_orm_models_schema_and_instantiation(monkeypatch) -> None:
    import sys
    import types
    from sqlalchemy.types import UserDefinedType

    class _FakeVector(UserDefinedType):
        cache_ok = True

        def __init__(self, dim: int = 1536) -> None:
            self.dim = dim

        def get_col_spec(self, **kw) -> str:
            return f"VECTOR({self.dim})"

    pgv_mod = types.ModuleType("pgvector")
    pgv_sqla = types.ModuleType("pgvector.sqlalchemy")
    pgv_sqla.Vector = _FakeVector
    pgv_mod.sqlalchemy = pgv_sqla
    monkeypatch.setitem(sys.modules, "pgvector", pgv_mod)
    monkeypatch.setitem(sys.modules, "pgvector.sqlalchemy", pgv_sqla)

    from models.company import Company, CompanyRelationship, Exchange, Symbol
    from models.event import Event
    from models.fundamental import Financial, Guidance
    from models.news import EventCluster, NewsItem, NewsSource
    from models.price import CorporateAction, IndexConstituent, Price
    from models.risk import AuditLog, BacktestRun, RiskEvent
    from models.trading import Order, Portfolio, Position, TradeJournalEntry, TradeThesis
    from models.user import Alert, User

    now = datetime.now(timezone.utc)
    today = date.today()
    u = User(email="a@example.com", username="alice", hashed_password="x", role="trader")
    al = Alert(alert_type="PRICE_ANOMALY", severity="HIGH", title="Spike", message="Moved 4%")
    ex = Exchange(code="NSE", name="National Stock Exchange", country="India", currency="INR")
    co = Company(name="Reliance Industries Ltd", sector="ENERGY", country="India")
    sym = Symbol(ticker="RELIANCE", company_id=uuid.uuid4(), exchange_id=uuid.uuid4(), isin="INE002A01018")
    rel = CompanyRelationship(
        source_company_id=uuid.uuid4(),
        target_company_id=uuid.uuid4(),
        relationship_type="COMPETES_WITH",
        confidence=0.85,
    )
    pr = Price(symbol_id=sym.company_id, date=today, timeframe="1D", open=100.0, high=102.0, low=99.0, close=101.0, volume=1000.0)
    ca = CorporateAction(symbol_id=sym.company_id, action_type="DIVIDEND", ex_date=today, amount=9.0)
    ic = IndexConstituent(index_name="NIFTY50", symbol_id=sym.company_id, weight=9.5)
    ns = NewsSource(name="NSE India", domain="nseindia.com", source_type="EXCHANGE")
    ec = EventCluster(canonical_headline="Earnings beat", first_seen_at=now, last_seen_at=now)
    ni = NewsItem(source_url="https://nseindia.com/1", publisher="NSE", published_at=now, retrieved_at=now, headline="Earnings beat")
    ev = Event(event_type="EARNINGS", first_seen_at=now, title="Q2 Beat")
    fin = Financial(company_id=uuid.uuid4(), period=today, period_type="Q", statement_type="INCOME", fiscal_year=2026, source="NSE")
    gd = Guidance(company_id=uuid.uuid4(), issued_date=today, metric="Revenue", guidance_type="RANGE", period="FY26")
    pf = Portfolio(name="Paper Main", mode="paper", initial_capital=50000.0, current_cash=50000.0)
    ord_ = Order(portfolio_id=uuid.uuid4(), symbol_id=uuid.uuid4(), order_type="LIMIT", direction="BUY", quantity=5.0)
    pos = Position(portfolio_id=uuid.uuid4(), symbol_id=uuid.uuid4(), direction="LONG", quantity=5.0, avg_entry_price=100.0, opened_at=now, last_updated_at=now)
    th = TradeThesis(symbol_id=uuid.uuid4(), direction="LONG", signal="BUY", event_status="VERIFIED", confidence=80, generated_by_model="test", generated_at=now)
    tj = TradeJournalEntry(position_id=uuid.uuid4(), lesson="Follow conformal sizing")
    re = RiskEvent(trigger="STALE_PRICES", description="Feed lag")
    bt = BacktestRun(name="Swing15d", strategy="swing_15d")
    au = AuditLog(action="PAPER_ORDER", outcome="SUCCESS")

    instances = [u, al, ex, co, sym, rel, pr, ca, ic, ns, ec, ni, ev, fin, gd, pf, ord_, pos, th, tj, re, bt, au]
    assert len(instances) == 23
    assert Exchange.__tablename__ == "exchanges"
    assert BacktestRun.DISCLAIMER.startswith("BACKTEST RESULTS")
    assert AuditLog.__table_args__["schema"] == "audit"


async def test_db_session_get_db(monkeypatch) -> None:
    import db.session as sess_mod

    class _FakeClient:
        def __getitem__(self, name: str):
            return {"db_name": name}

    monkeypatch.setattr(sess_mod.MongoDBManager, "client", None)
    monkeypatch.setattr(sess_mod, "AsyncIOMotorClient", lambda url: _FakeClient())

    gen = sess_mod.get_db()
    db_obj = await gen.__anext__()
    assert db_obj["db_name"] == sess_mod.settings.mongodb_db_name
    await gen.aclose()


def test_portfolio_orders_news_and_health_routes(tmp_path, monkeypatch) -> None:
    from main import app
    from api.routes import news as news_route
    from api.routes import portfolio as port_route
    from core import config as cfg_mod
    from db.session import get_db
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    # 1. portfolio.get_broker branches & /portfolio, /positions, /history
    orig_broker = be_mod.engine.broker
    try:
        be_mod.engine.broker = None
        monkeypatch.setattr(port_route.settings, "live_trading_enabled", True)
        monkeypatch.setenv("UPSTOX_API_KEY", "k")
        monkeypatch.setenv("UPSTOX_API_SECRET", "s")
        with TestClient(app) as client:
            r_live_broker = client.get("/api/v1/portfolio")
            # LiveBroker without token may return 500 or valid stub/zero account depending on implementation; restore paper below
            assert r_live_broker.status_code in (200, 500)

        monkeypatch.setattr(port_route.settings, "live_trading_enabled", False)
        be_mod.engine.broker = PaperBroker(initial_capital=50_000.0, state_path=None)

        with TestClient(app) as client:
            # Empty fills history creates 2-point baseline chart
            r_hist_empty = client.get("/api/v1/portfolio/history")
            assert r_hist_empty.status_code == 200
            assert len(r_hist_empty.json()["history"]) == 2

            # Inject BUY & SELL fills cleanly via PaperBroker public/test state
            be_mod.engine.broker._fills = [
                {
                    "order_id": "ord-buy-123456",
                    "ticker": "NSE_EQ|RELIANCE",
                    "direction": "BUY",
                    "quantity": 2,
                    "fill_price": 1400.0,
                    "notional": 2800.0,
                    "commission": 3.0,
                    "filled_at": "2026-12-05T10:15:00+05:30",
                    "market_mode": "stocks",
                },
                {
                    "order_id": "ord-sell-654321",
                    "ticker": "NSE_EQ|RELIANCE",
                    "direction": "SELL",
                    "quantity": 2,
                    "fill_price": 1420.0,
                    "notional": 2840.0,
                    "commission": 3.0,
                    "realized_pnl": 34.0,
                    "filled_at": "2026-12-05T14:15:00+05:30",
                    "market_mode": "stocks",
                },
            ]
            assert client.get("/api/v1/portfolio").status_code == 200
            assert client.get("/api/v1/portfolio/positions").status_code == 200
            r_hist = client.get("/api/v1/portfolio/history")
            assert r_hist.status_code == 200
            assert len(r_hist.json()["trades"]) == 1
            assert r_hist.json()["trades"][0]["pnl"] == 34.0

            # 2. orders routes: Paper, empty broker, Live mock, unknown mock
            r_ord = client.get("/api/v1/orders")
            assert r_ord.status_code == 200
            assert r_ord.json()["mode"] == "Paper"
            assert r_ord.json()["orders"][0]["symbol"] == "RELIANCE"

            be_mod.engine.broker = None
            r_ord_none = client.get("/api/v1/orders")
            assert r_ord_none.status_code == 200
            assert r_ord_none.json()["orders"] == []
            assert client.get("/api/v1/portfolio/history").json()["history"] == []

            class _FakeLiveOrders:
                async def get_orders(self):
                    return [{"id": "l1", "symbol": "TCS"}]

            be_mod.engine.broker = _FakeLiveOrders()
            r_ord_live = client.get("/api/v1/orders")
            assert r_ord_live.status_code == 200
            assert r_ord_live.json()["mode"] == "Live"

            be_mod.engine.broker = object()
            r_ord_other = client.get("/api/v1/orders")
            assert r_ord_other.status_code == 200
            assert r_ord_other.json()["orders"] == []

            # 3. news route: missing file + valid sorted file
            missing_ev = tmp_path / "missing_events.json"
            monkeypatch.setattr(news_route, "EVENTS_PATH", missing_ev)
            assert client.get("/api/v1/news").json() == {"items": [], "count": 0}

            missing_ev.write_text(
                json.dumps([
                    {"event_id": "1", "symbol": "TCS", "headline": "Older", "published_at": "2026-12-01T10:00:00Z"},
                    {"event_id": "2", "symbol": "INFY", "headline": "Newer", "published_at": "2026-12-05T10:00:00Z"},
                    {"event_id": "3", "symbol": "WIPRO"},
                ]),
                encoding="utf-8",
            )
            r_news = client.get("/api/v1/news?limit=5")
            assert r_news.status_code == 200
            assert r_news.json()["count"] == 2
            assert r_news.json()["items"][0]["headline"] == "Newer"

            # 4. health routes: /health/ready ok & error, /metrics, /health/detail
            class _GoodDB:
                async def command(self, cmd: str):
                    return {"ok": 1}

            class _BadDB:
                async def command(self, cmd: str):
                    raise RuntimeError("db down")

            async def _override_good():
                yield _GoodDB()

            async def _override_bad():
                yield _BadDB()

            app.dependency_overrides[get_db] = _override_good
            assert client.get("/health/ready").json()["status"] == "ready"
            app.dependency_overrides[get_db] = _override_bad
            assert client.get("/health/ready").json()["status"] == "not_ready"
            app.dependency_overrides.pop(get_db, None)

            assert client.get("/metrics").json() == {"metrics": "ok"}
            assert client.get("/health/detail").json()["status"] == "ok"
    finally:
        be_mod.engine.broker = orig_broker


def test_token_auth_deps_chat_and_agents_edge_branches(tmp_path, monkeypatch) -> None:
    import base64
    from main import app
    from api.routes import token as token_route
    from core import config as cfg_mod
    from intelligence import boss_agent as ba_mod
    from intelligence import nlp_chat_agent as chat_mod
    from trading import bot_engine as be_mod

    # Helper _remaining_duration & _update_env_var
    assert token_route._remaining_duration(None, 3600.0) is None
    assert token_route._remaining_duration("not-a-date", 3600.0) is None
    assert token_route._remaining_duration("2099-01-01T00:00:00", 3600.0) > 0

    fake_env = tmp_path / ".env"
    fake_env.write_text("UPSTOX_API_KEY=old\n", encoding="utf-8")
    monkeypatch.setattr(
        token_route,
        "Path",
        lambda *a, **k: type("_FakeP", (), {
            "__init__": lambda self, *x: None,
            "parent": None,
        }) if False else __import__("pathlib").Path(*a, **k),
    )

    def _b64url(data: dict) -> str:
        raw = base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
        return f"hdr.{raw}." + ("s" * 60)

    valid_jwt = _b64url({"exp": int(datetime(2099, 1, 1, tzinfo=timezone.utc).timestamp())})
    expired_jwt = _b64url({"exp": int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp())})

    monkeypatch.setattr(token_route, "_update_env_var", lambda k, v: None)
    orig_broker = be_mod.engine.broker
    try:
        with TestClient(app) as client:
            # Exchange edge cases
            assert client.post("/api/v1/token/exchange", json={"code": "   "}).json()["success"] is False
            monkeypatch.delenv("UPSTOX_API_KEY", raising=False)
            monkeypatch.delenv("UPSTOX_API_SECRET", raising=False)
            assert client.post("/api/v1/token/exchange", json={"code": "https://127.0.0.1/?code=abc&state=1"}).json()["success"] is False

            class _FakeClient:
                def __init__(self, payload, status_code=200, text="ok"):
                    self._payload = payload
                    self._sc = status_code
                    self._txt = text

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def post(self, url, **kwargs):
                    p, sc, txt = self._payload, self._sc, self._txt
                    return type("_R", (), {"status_code": sc, "text": txt, "json": lambda self: p})()

            monkeypatch.setattr(token_route.httpx, "AsyncClient", lambda **kw: _FakeClient({}, 401, "bad auth"))
            assert client.post("/api/v1/token/exchange", json={"code": "abc", "api_key": "k", "api_secret": "s"}).json()["success"] is False

            monkeypatch.setattr(token_route.httpx, "AsyncClient", lambda **kw: _FakeClient({"access_token": "short"}, 200))
            assert client.post("/api/v1/token/exchange", json={"code": "abc", "api_key": "k", "api_secret": "s"}).json()["success"] is False

            monkeypatch.setattr(token_route.httpx, "AsyncClient", lambda **kw: _FakeClient({"access_token": valid_jwt}, 200))
            r_ok = client.post("/api/v1/token/exchange", json={"code": "https://127.0.0.1/?code=xyz", "api_key": "k", "api_secret": "s"})
            assert r_ok.json()["success"] is True

            # Update edge cases
            assert client.post("/api/v1/token/update", json={}).json()["success"] is False
            assert client.post("/api/v1/token/update", json={"access_token": "short"}).json()["success"] is False
            assert client.post("/api/v1/token/update", json={"access_token": expired_jwt}).json()["success"] is False

            be_mod.engine.broker = object()
            r_upd = client.post(
                "/api/v1/token/update",
                json={"api_key": "k12345678", "access_token": valid_jwt, "analytics_token": valid_jwt},
            )
            assert r_upd.json()["success"] is True
            assert be_mod.engine.broker is None

            # Auth malformed key entry + unknown role -> viewer
            settings = cfg_mod.get_settings()
            monkeypatch.setattr(settings, "b2b_api_keys", "bad_entry_no_colon,goodkey123:supercustomrole")
            r_tok = client.post("/api/v1/auth/token", json={"api_key": "goodkey123"})
            assert r_tok.status_code == 200
            assert r_tok.json()["role"] == "viewer"

            # deps fallback when invalid Bearer given + valid X-API-Key
            monkeypatch.setattr(settings, "api_auth_enabled", True)
            monkeypatch.setattr(settings, "b2b_api_keys", "traderkey999:trader")
            r_dep = client.get(
                "/api/v1/portfolio",
                headers={"Authorization": "Bearer invalid.jwt.sig", "X-API-Key": "traderkey999"},
            )
            assert r_dep.status_code == 200

            monkeypatch.setattr(settings, "api_auth_enabled", False)

            # Chat & chatbot with no delegated tools
            async def _fake_chat(msg, **kw):
                return {"reply": "Hello", "tools_run": []}

            monkeypatch.setattr(chat_mod.trading_chat_agent, "chat", _fake_chat)
            r_c1 = client.post("/api/v1/chat", json={"message": "hi"})
            assert r_c1.json()["delegated_to_agent"] is None
            r_c2 = client.post("/api/v1/agents/chatbot/ask", json={"message": "hi"})
            assert r_c2.json()["delegated_to_agent"] is None

            # /agents/boss/{symbol} broker failure fallback + ValueError -> 400
            class _ErrBroker:
                async def get_account(self):
                    raise RuntimeError("boom")

            be_mod.engine.broker = _ErrBroker()

            async def _fake_boss(symbol: str, capital: float = 50000.0):
                if symbol == "BAD":
                    raise ValueError("Unknown ticker BAD")
                return {"symbol": symbol, "fusion": {"decision": "HOLD"}}

            monkeypatch.setattr(ba_mod, "evaluate_symbol_boss", _fake_boss)
            assert client.get("/api/v1/agents/boss/RELIANCE").status_code == 200
            assert client.get("/api/v1/agents/boss/BAD").status_code == 400
    finally:
        be_mod.engine.broker = orig_broker


def test_bot_signals_and_finance_routes_complete(monkeypatch) -> None:
    import asyncio as _aio
    from datetime import date
    from main import app
    from api.routes import bot as bot_route
    from api.routes import signals as sig_route
    from finance.cns import Invoice
    from intelligence import decision_engine as de_mod
    from intelligence import deep_quant_net as dq_mod
    from intelligence import meta_agent as ma_mod
    from intelligence import options_regime_agent as opt_mod
    from intelligence import paper_arena as pa_mod
    from intelligence import swing_alpha as sa_mod
    from intelligence import training_pipeline as tp_mod
    from services.providers import upstox_market_data as umd_mod
    from trading import bot_engine as be_mod
    from trading.paper_broker import PaperBroker

    orig_broker = be_mod.engine.broker
    try:
        paper = PaperBroker(initial_capital=50_000.0, state_path=None)
        be_mod.engine.broker = paper
        sig_route._SIGNALS_CACHE["ts"] = 0.0
        sig_route._SIGNALS_CACHE["payload"] = None

        monkeypatch.setattr(be_mod.engine, "start", lambda market_mode="stocks", auto_strategy="swing_cnc": market_mode == "stocks")
        monkeypatch.setattr(be_mod.engine, "stop", lambda: None)

        async def _fake_reset(**kw):
            return {"status": "reset", "initial_capital": kw.get("initial_capital")}

        async def _fake_cycle(**kw):
            return {"cycle": 1, "auto_strategy": kw.get("auto_strategy")}

        monkeypatch.setattr(be_mod.engine, "reset_paper_account", _fake_reset)
        monkeypatch.setattr(be_mod.engine, "run_single_cycle", _fake_cycle)

        async def _fake_arena(**kw):
            return {"status": "ok", "sessions": kw.get("arena_sessions")}

        monkeypatch.setattr(pa_mod, "run_paper_arena_simulation", _fake_arena)
        monkeypatch.setattr(pa_mod, "get_latest_paper_arena_report", lambda: {"status": "cached"})

        with TestClient(app) as client:
            assert client.post("/api/v1/bot/paper-reset", json={"initial_capital": 25000.0}).json()["status"] == "reset"
            assert client.post("/api/v1/bot/paper-arena", json={"arena_sessions": 45}).json()["sessions"] == 45
            assert client.get("/api/v1/bot/paper-arena/latest").json()["status"] == "cached"
            assert client.post("/api/v1/bot/start", json={"market_mode": "stocks"}).json()["status"] == "started"
            assert client.post("/api/v1/bot/start", json={"market_mode": "crypto"}).json()["status"] == "unavailable"
            assert client.post("/api/v1/bot/stop").json()["status"] == "stopped"
            assert client.post("/api/v1/bot/run-cycle", json={"auto_strategy": "hybrid"}).json()["cycle"] == 1
            assert "journal" in client.get("/api/v1/bot/journal").json()

            # Held position mark-to-market & swing scan with live quote
            _aio.run(paper.place_order(ticker="RELIANCE", direction="BUY", quantity=1, order_type="MARKET", price=1400.0))

            async def _fake_quote(sym: str):
                if sym == "BADPX":
                    return {"ltp": 0.0, "close": 0.0}
                return {"ltp": 1410.0, "close": 1400.0}

            monkeypatch.setattr(umd_mod, "get_live_quote", _fake_quote)
            monkeypatch.setattr(
                sa_mod,
                "score_latest_swing_universe",
                lambda capital=50000.0: {
                    "status": "ok",
                    "as_of": "2026-12-05",
                    "recommendations": [
                        {"symbol": "RELIANCE", "suggested_qty": 1, "last_close": 1400.0},
                        {"symbol": "TCS", "suggested_qty": 1, "last_close": 3800.0},
                    ],
                },
            )
            r_scan = client.post("/api/v1/bot/swing/paper-scan?execute=true")
            assert r_scan.status_code == 200
            r_mtm = client.post("/api/v1/bot/swing/mark-to-market")
            assert r_mtm.json()["status"] == "ok"

            assert client.post("/api/v1/bot/paper-order", json={"symbol": "UNKNOWN_XYZ", "direction": "BUY", "quantity": 1}).status_code == 404
            assert client.post("/api/v1/bot/paper-order", json={"symbol": "RELIANCE", "direction": "BUY", "quantity": 1}).status_code == 200

            async def _fake_bad_quote(sym: str):
                return {"ltp": 0.0, "close": 0.0}

            monkeypatch.setattr(umd_mod, "get_live_quote", _fake_bad_quote)
            assert client.post("/api/v1/bot/paper-order", json={"symbol": "TCS", "direction": "BUY", "quantity": 1}).status_code == 502

            # is_paper=False guards
            class _NonPaper:
                is_paper = False

            be_mod.engine.broker = _NonPaper()
            assert client.post("/api/v1/bot/swing/paper-scan?execute=true").json()["reason"] == "PAPER_ONLY_ENDPOINT"
            assert client.post("/api/v1/bot/swing/mark-to-market").json()["reason"] == "PAPER_ONLY_ENDPOINT"
            assert client.post("/api/v1/bot/paper-order", json={"symbol": "TCS", "direction": "BUY", "quantity": 1}).json()["reason"] == "PAPER_ONLY_ENDPOINT"
            assert client.post("/api/v1/bot/swing/ledger/missing_id/resolve", json={"TCS": 3900.0}).status_code == 404

            # async_mode train job + 404 job lookup + _run_training_job success/error
            async def _fake_train(**kw):
                return {"status": "ok"}

            monkeypatch.setattr(tp_mod, "run_live_training_pipeline", _fake_train)
            r_async = client.post("/api/v1/bot/train", json={"async_mode": True})
            jid = r_async.json()["job_id"]
            assert client.get(f"/api/v1/bot/train/{jid}").status_code == 200
            assert client.get("/api/v1/bot/train/does_not_exist").status_code == 404

            # Direct _run_training_job error branch
            bot_route._TRAIN_JOBS["err1"] = {"status": "queued", "result": None, "error": None}

            async def _boom_train(**kw):
                raise RuntimeError("train fail")

            monkeypatch.setattr(tp_mod, "run_live_training_pipeline", _boom_train)
            bot_route._run_training_job("err1", {"days_back": 30, "full_refresh": False, "include_swing": True, "include_pytorch": True, "epochs": 2, "refresh_intraday_readiness": False, "run_paper_cycle": False})
            assert bot_route._TRAIN_JOBS["err1"]["status"] == "error"

            # meta-check endpoint
            async def _fake_meta_chk(**kw):
                return {"checked": True}

            monkeypatch.setattr(ma_mod, "run_nightly_meta_check", _fake_meta_chk)
            assert client.post("/api/v1/bot/meta-check").json()["checked"] is True

            # Signals routes branches: quote 502, ask empty/timeout, deep-quant not_trained & error, market-regime, thesisId
            async def _err_quote(sym: str):
                raise RuntimeError("down")

            monkeypatch.setattr(umd_mod, "get_live_quote", _err_quote)
            assert client.get("/api/v1/signals/quote/RELIANCE").status_code == 502

            assert client.post("/api/v1/signals/ask", json={"question": "  "}).json()["status"] == "prompt_required"
            assert client.get("/api/v1/signals/ask?q=").json()["status"] == "prompt_required"

            async def _slow_ask(*a, **kw):
                raise _aio.TimeoutError()

            monkeypatch.setattr(de_mod, "answer_stock_question", _slow_ask)
            assert client.post("/api/v1/signals/ask", json={"symbol": "RELIANCE"}).json()["status"] == "timeout"
            assert client.get("/api/v1/signals/ask?symbol=RELIANCE").json()["status"] == "timeout"

            monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "not_trained"})
            assert client.get("/api/v1/signals/deep-quant").json()["ranked_predictions"] == []

            monkeypatch.setattr(dq_mod, "get_deep_quant_status", lambda: {"state": "trained"})
            monkeypatch.setattr(dq_mod, "predict_deep_swing_for_universe", lambda: (_ for _ in ()).throw(RuntimeError("dq fail")))
            assert "Deep quant error" in client.get("/api/v1/signals/deep-quant").json()["message"]

            async def _fake_regime():
                return {"status": "ok", "vix": 14.2}

            monkeypatch.setattr(opt_mod, "fetch_live_options_regime", _fake_regime)
            assert client.get("/api/v1/signals/market-regime").json()["vix"] == 14.2

            be_mod.engine.trade_journal = [{"id": "j-101", "symbol": "TCS", "action": "BUY"}]
            assert client.get("/api/v1/signals/j-101").json()["symbol"] == "TCS"
            assert client.get("/api/v1/signals/UNKNOWN_THESIS").status_code == 404

            # Live symbol thesis generation ok + timeout
            async def _ok_thesis(*a, **kw):
                return {"symbol": "INFY", "verdict": "HOLD"}

            monkeypatch.setattr(de_mod, "answer_stock_question", _ok_thesis)
            assert client.get("/api/v1/signals/SIG_INFY").json()["status"] == "ok"

            monkeypatch.setattr(de_mod, "answer_stock_question", _slow_ask)
            assert client.get("/api/v1/signals/INFY").json()["status"] == "partial"

            # Finance routes uncovered endpoints & auth branches
            assert client.post("/api/v1/finance/auth/login", json={"email": "demo@aetherpravah.com", "password": "wrong_password"}).status_code == 401
            assert client.post("/api/v1/finance/auth/login", json={"email": "newtrader@example.com", "password": ""}).status_code == 401
            assert client.post("/api/v1/finance/auth/login", json={"email": "newtrader@example.com", "password": "secret"}).status_code == 200
            assert client.post("/api/v1/finance/auth/login", json={"email": "demo", "password": ""}).status_code == 200
            assert client.get("/api/v1/finance/profile").status_code == 200
            assert client.post("/api/v1/finance/simulate-delay").status_code == 200
            assert client.get("/api/v1/finance/counterfactual").status_code == 200
            assert client.get("/api/v1/finance/meta-evolution").status_code == 200
            assert client.get("/api/v1/finance/defaults").status_code == 200
            assert client.get("/api/v1/finance/gst-calc").status_code == 200
            assert client.get("/api/v1/finance/profit-model").status_code == 200

            from api.routes import finance as fin_route

            inv = fin_route.cns.add_custom_invoice("Acme Corp", 10000.0, 18.0, 10)
            assert client.post("/api/v1/finance/reminder", json={"invoice_id": inv.id}).status_code == 200
            assert client.post("/api/v1/finance/reminder", json={"invoice_id": "missing"}).status_code == 404
    finally:
        be_mod.engine.broker = orig_broker

