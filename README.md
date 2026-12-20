# Market Intelligence AI

> A production-quality AI-powered market intelligence and algorithmic trading **research** platform for Indian equities (NSE/BSE).

---

## ⚠️ Important Disclaimers

- This system is a **research and paper-trading tool only**.
- **Live trading is disabled by default** and requires explicit multi-step configuration.
- The system uses only **legally and publicly available information**.
- This is **NOT** financial advice. Past performance does not guarantee future results.
- Confidence scores are **NOT** profit probabilities.
- The system is designed to frequently decide **NO TRADE** when evidence is weak.

---

## Project Overview

```
Market Intelligence AI
├── Data Ingestion Layer        → OHLCV, financials, news, filings
├── Intelligence Engines        → Event detection, impact analysis, sentiment
├── Knowledge Graph             → Company relationships and dependencies
├── AI Analysis Layer           → Bull/Bear/Judge agents, thesis generation
├── Risk Management             → Hard limits that AI cannot override
├── Paper Trading Engine        → Virtual execution with realistic simulation
├── Backtesting Engine          → Event-driven, no look-ahead bias
├── Portfolio Intelligence      → Regime-aware capital allocation
└── Dashboard                   → Professional financial terminal UI
```

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.12, FastAPI, Pydantic v2 |
| Database | MongoDB (runtime) + Redis |
| Live Market Data | Zerodha Kite Connect WebSocket + historical candles |
| Historical / Backtesting Data | Yahoo Finance |
| Cache / Queue | Redis 7, Celery |
| ML / AI | PyTorch, scikit-learn, XGBoost, LightGBM, MLflow |
| NLP | Modular LLM provider, embeddings, RAG |
| Frontend | Next.js 14, TypeScript, Tailwind CSS, Recharts |
| Infrastructure | Docker, Docker Compose |

> Live market data is sourced from a broker/API such as Zerodha Kite Connect. Yahoo Finance is used only for historical and backtesting data, not for the live market feed.

---

## Project Structure

```
market-intelligence-ai/
├── backend/
│   ├── api/            # FastAPI routes (market signals, paper bot, forward ledger, SME finance)
│   ├── core/           # Config, shared NSE universe/sectors, experiment config, security
│   ├── db/             # MongoDB connection/session
│   ├── schemas/        # Pydantic schemas (incl. SME finance schemas)
│   ├── services/       # Upstox V2/V3 & Yahoo Finance providers + versioned Parquet quality store
│   ├── data/           # Local gitignored caches, model checkpoints, and paper ledgers
│   ├── finance/        # Integrated SME Finance Engine (CNS, GST horizon, cash bridge, ledger)
│   ├── intelligence/   # Swing CNC quant suite (swing/ submodules, indian_factors, champion_challenger)
│   ├── trading/        # Paper broker (INR + CDSL DP + STCG), forward SHA-256 ledger, execution engine
│   ├── risk/           # Hard risk limits + automated live-vs-backtest Kill Rule
│   ├── backtesting/    # Point-in-time Nifty 50 schedule, Deflated Sharpe Ratio, walk-forward ablations
│   ├── notifications/  # Alert system + providers
│   ├── security/       # Audit logs, RBAC
│   ├── tests/          # Behavioral pytest suite (rupee costs, PIT windows, triple-barrier, forward ledger)
│   ├── main.py         # FastAPI entry point
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app/            # Next.js 14 app router pages
│   ├── components/     # Reusable React components (incl. components/finance/)
│   ├── lib/            # API client, utils, and lib/finance/ state & API
│   ├── types/          # TypeScript types
│   ├── services/       # Frontend API service layer
│   ├── package.json
│   └── Dockerfile
├── portfolio_intelligence/   # Advanced portfolio intelligence modules
│   ├── models.py             # Shared dataclasses/enums
│   ├── information_decay.py  # Item 51: Information Decay
│   ├── expectation_reality.py # Item 52: Expectation vs Reality
│   ├── counterfactual.py     # Item 53: Counterfactual Analysis
│   ├── regime_strategy.py    # Item 54: Regime-Switching Strategies
│   ├── capital_allocation.py # Item 55: Capital Allocation
│   ├── emergency_kill.py     # Item 56: Emergency Kill Switch
│   ├── backtest_report.py    # Item 57: Research Integrity
│   └── live_trading_safety.py # Item 58: Live Trading Safety
├── infrastructure/
│   └── docker-compose.yml
├── scripts/
│   ├── init_db.py
│   └── seed_data.py
├── docs/
│   ├── architecture.md
│   ├── api.md
│   └── data_sources.md
├── .env.example
├── .gitignore
└── README.md
```

The running API connects to MongoDB through Motor. The SQLAlchemy models and
Alembic migrations are retained legacy PostgreSQL artifacts; they are not
connected to the current runtime or Compose services. No Alembic migration step
is required to start the application.

---

## Development Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Project skeleton, Docker, DB, FastAPI, Next.js | ✅ |
| 2 | Market data ingestion, company DB | 🔄 |
| 3 | News ingestion, credibility, deduplication | 🔄 |
| 4 | Company knowledge graph | 🔄 |
| 5 | Fundamental + technical analysis | 🔄 |
| 6 | AI thesis engine, Bull/Bear/Judge | 🔄 |
| 7 | Backtesting engine | 🔄 |
| 8 | Paper trading | 🔄 |
| 9 | Risk engine | 🔄 |
| 10 | Full dashboard | 🔄 |
| 11 | AI trade journal | 🔄 |
| 12 | Model evaluation | 🔄 |
| 13 | Optional broker integration | ⏳ |
| 14 | Business Finance Phase (SME Finance Hub under AI Analysis) | ✅ |

---

## Getting Started

### Prerequisites

- Docker 24+
- Docker Compose 2.20+
- (Optional for local dev) Python 3.12+, Node 20+

### 1. Clone and configure

```bash
git clone <repo>
cd market-intelligence-ai
cp .env.example .env
# Edit .env — fill in your API keys
# Set REDIS_PASSWORD to a unique 64-character hexadecimal secret before Docker Compose.
# For a remote deployment, set NEXT_PUBLIC_API_URL and NEXT_PUBLIC_WS_URL to your HTTPS/WSS proxy origin.
```

### 2. Start all services

```bash
docker compose -f infrastructure/docker-compose.yml up -d
```

### 3. Open the dashboard

- Frontend & SME Finance Hub: http://localhost:3000 (select **SME Finance Hub** under **BUSINESS FINANCE** in the dashboard sidebar)
- Unified API docs (Market Intelligence + `/api/v1/finance/*`): http://localhost:8000/docs
- MLflow: http://localhost:5000

On Windows, `start.bat` starts the unified FastAPI backend on port 8000 and the unified Next.js dashboard on port 3000.
Before running it, close any existing app using ports 3000 or 8000.

The Compose stack is configured for a production build: Uvicorn runs without `--reload`,
Next.js uses its production image target, and both application ports bind to loopback for
a host reverse proxy. MongoDB remains available to local tools such as Compass on
`127.0.0.1:27020`; Redis is only reachable on the Compose network. Compose intentionally
refuses to start until `REDIS_PASSWORD` is non-empty. Use a unique 64-character hexadecimal
secret so the Redis URL values remain valid without URL-escaping. The live-safety SQLite
database is stored in a named Docker volume so pending orders and the kill switch survive
container replacement.

---

## Key Design Principles

1. **NO look-ahead bias** — every feature respects its actual timestamp
2. **NO guaranteed returns** — confidence ≠ profit probability
3. **NO insider information** — only legally public data
4. **Risk controls override AI** — hard limits cannot be disabled by models
5. **Paper trading by default** — `LIVE_TRADING_ENABLED=false`
6. **Explainability mandatory** — every decision traces to its sources
7. **NO TRADE is valid** — the system frequently selects no-trade
8. **Modular providers** — market data, LLM, broker, notifications are swappable

---

## Environment Variables

See [.env.example](.env.example) for all configuration options.

Critical safety variables:

```
LIVE_TRADING_ENABLED=false          # MUST stay false for paper/research
EMERGENCY_KILL_SWITCH_ACTIVE=false  # Set to true to halt all activity
PAPER_TRADING_INITIAL_CAPITAL=50000 # Virtual INR starting balance
MAX_PORTFOLIO_RISK_PCT=2.0          # Maximum % of portfolio per trade
MAX_DAILY_LOSS_PCT=5.0              # Daily loss circuit breaker
```

---

## API Documentation

Auto-generated OpenAPI docs available at: `http://localhost:8000/docs`

---

## Testing

```bash
# All tests
docker compose -f infrastructure/docker-compose.yml exec backend pytest

# Specific suites
docker compose -f infrastructure/docker-compose.yml exec backend pytest tests/test_risk.py -v
docker compose -f infrastructure/docker-compose.yml exec backend pytest tests/test_paper_trading.py -v

# Critical: verify live trading cannot be activated accidentally
docker compose -f infrastructure/docker-compose.yml exec backend pytest tests/test_live_trading_safety.py -v
```

## CNC Delivery Swing Research & Validation Architecture

The production strategy evaluates point-in-time Nifty 50 historical constituents (`backend/backtesting/historical_constituents.py`) with:

- **Realistic Rupee Cost & Tax Model**: Exact Upstox CNC delivery brokerage (`min(2.5%, ₹20)` per order), STT, stamp duty, exchange/SEBI fees, GST, **`₹23.60` CDSL DP fee per sell**, slippage (`5 bps`), and **20% India Short-Term Capital Gains (STCG)** tax, benchmarked across account sizes (`₹50k`, `₹100k`, `₹200k`, `₹500k`) to measure fixed-fee breakeven scale.
- **Zero-Leakage Discipline**: Immutable 2026 final calendar holdout (`>= 2026-01-01`), inner nested walk-forward tuning strictly on pre-2026 development data, Combinatorial Purged Cross-Validation (CPCV, 15 paths), Deflated Sharpe Ratio (DSR), daily intraday-low mark-to-market drawdown, and next-session OPEN execution.
- **Alpha & Portfolio Engineering**: Triple-Barrier labeling + Out-of-Fold Meta-Labeler, LightGBM LambdaRank objective, Hierarchical Risk Parity (HRP) + volatility targeting + turnover hysteresis, Nifty 50 ETF fallback comparison, and real Indian fundamentals, earnings blackout, NSE delivery %, F&O rollover/PCR, FII/DII flows, and promoter-pledge governance risk vetoes (`backend/intelligence/indian_factors.py`).
- **Operational Safeguards**: Cryptographic SHA-256 pre-outcome Forward Paper Ledger (`/api/v1/bot/forward-ledger`), PSI feature drift & live hit-rate alerts, Champion/Challenger prospective promotion gating (`/api/v1/bot/champion-challenger`), and automated Kill Rule halt (`/api/v1/bot/kill-rule`).

Run the survivorship-free benchmark from `backend/`:

```powershell
Set-Location .\backend
.\.venv\Scripts\python.exe -m backtesting.benchmark_swing_alpha
```

For Upstox connectivity, generate an annual `UPSTOX_ANALYTICS_TOKEN` for read-only historical/market data and keep daily OAuth `UPSTOX_ACCESS_TOKEN` in local `.env` (never commit secrets or local JSON artifacts to Git).

---

## Legal & Compliance

- This system only uses **publicly available** information
- All data sources are documented
- No broker credentials stored in frontend code
- All API keys managed via environment variables
- Full audit log of every decision and action
- Users are responsible for compliance with applicable laws and regulations

---

## License

Research and educational use only. See LICENSE for details.
