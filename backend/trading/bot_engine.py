import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
import zoneinfo

from intelligence.decision_engine import evaluate_ensemble_consensus
from risk.risk_manager import RiskManager
from services.providers.upstox_market_data import get_live_quote

AutoStrategyMode = Literal["swing_cnc", "hybrid", "intraday"]
BOT_RUNTIME_STATE_PATH = Path(__file__).parent.parent / "data" / "bot_runtime_state.json"
SWING_PROTECTIVE_STOP_PCT = -8.0
SWING_TRAILING_ACTIVATION_PCT = 6.0
SWING_TRAILING_LOCK_PCT = 0.5
SWING_ENTRY_MAX_GAP_PCT = 2.0
SWING_ENTRY_MIN_GAP_PCT = -4.0
SWING_MAX_SPREAD_PCT = 0.8
MAX_SWING_ENTRY_GAP_PCT = SWING_ENTRY_MAX_GAP_PCT
SWING_TRAILING_ARM_PCT = SWING_TRAILING_ACTIVATION_PCT

SYMBOL_SECTORS: Dict[str, str] = {
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
    "LTIM": "IT", "PERSISTENT": "IT", "COFORGE": "IT",
    "SBIN": "BANKING_FINANCE", "ICICIBANK": "BANKING_FINANCE", "HDFCBANK": "BANKING_FINANCE",
    "BAJFINANCE": "BANKING_FINANCE", "AXISBANK": "BANKING_FINANCE", "KOTAKBANK": "BANKING_FINANCE",
    "BAJAJFINSV": "BANKING_FINANCE", "CHOLAFIN": "BANKING_FINANCE", "SHRIRAMFIN": "BANKING_FINANCE",
    "BANKBARODA": "BANKING_FINANCE", "PNB": "BANKING_FINANCE",
    "RELIANCE": "ENERGY_POWER", "NTPC": "ENERGY_POWER", "POWERGRID": "ENERGY_POWER",
    "COALINDIA": "ENERGY_POWER", "ONGC": "ENERGY_POWER", "TATAPOWER": "ENERGY_POWER", "GAIL": "ENERGY_POWER",
    "MARUTI": "AUTO", "M&M": "AUTO", "EICHERMOT": "AUTO", "BAJAJ-AUTO": "AUTO",
    "HEROMOTOCO": "AUTO", "TVSMOTOR": "AUTO",
    "ITC": "CONSUMER", "TITAN": "CONSUMER", "ASIANPAINT": "CONSUMER",
    "HINDUNILVR": "CONSUMER", "NESTLEIND": "CONSUMER", "ZOMATO": "CONSUMER", "TRENT": "CONSUMER",
    "BRITANNIA": "CONSUMER", "GODREJCP": "CONSUMER", "DABUR": "CONSUMER", "VBL": "CONSUMER", "COLPAL": "CONSUMER",
    "SUNPHARMA": "PHARMA", "DRREDDY": "PHARMA", "CIPLA": "PHARMA",
    "DIVISLAB": "PHARMA", "APOLLOHOSP": "PHARMA", "TORNTPHARM": "PHARMA", "LUPIN": "PHARMA",
    "LT": "METALS_IND", "ULTRACEMCO": "METALS_IND", "TATASTEEL": "METALS_IND",
    "JSWSTEEL": "METALS_IND", "ADANIPORTS": "METALS_IND", "GRASIM": "METALS_IND", "BEL": "METALS_IND",
    "HAL": "INDUSTRIALS", "SIEMENS": "INDUSTRIALS", "ABB": "INDUSTRIALS", "BHEL": "INDUSTRIALS",
    "PIDILITIND": "INDUSTRIALS", "HAVELLS": "INDUSTRIALS", "DLF": "REALTY", "INDIGO": "AVIATION",
    "BHARTIARTL": "TELECOM",
    "ETERNAL": "CONSUMER",
}

IST_ZONE = zoneinfo.ZoneInfo("Asia/Kolkata")


def _trading_sessions_elapsed(entry_iso: str, now_dt: datetime) -> int:
    """Count weekday trading sessions elapsed between an entry timestamp and now (IST)."""
    if not entry_iso:
        return 0
    try:
        parsed = datetime.fromisoformat(entry_iso.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        start_d = parsed.astimezone(IST_ZONE).date()
        end_d = now_dt.astimezone(IST_ZONE).date()
        if end_d <= start_d:
            return 0
        # Walk calendar days excluding Saturday/Sunday
        sessions = 0
        cursor = start_d
        while cursor < end_d:
            cursor = cursor.fromordinal(cursor.toordinal() + 1)
            if cursor.weekday() < 5:
                sessions += 1
        return sessions
    except Exception:
        return 0


def _is_nse_intraday_open(now_dt: datetime) -> bool:
    """Return True during NSE continuous equities session (Mon-Fri, 09:15-15:15 IST)."""
    ist = now_dt.astimezone(IST_ZONE)
    if ist.weekday() >= 5:
        return False
    hm = ist.hour * 60 + ist.minute
    return (9 * 60 + 15) <= hm < (15 * 60 + 15)


def _is_nse_swing_session_open(now_dt: datetime) -> bool:
    """Return True during NSE equity CNC delivery session (Mon-Fri, 09:15-15:30 IST)."""
    ist = now_dt.astimezone(IST_ZONE)
    if ist.weekday() >= 5:
        return False
    hm = ist.hour * 60 + ist.minute
    return (9 * 60 + 15) <= hm < (15 * 60 + 30)


def _is_quote_from_today_ist(quote_ts: Any, now_dt: datetime) -> bool:
    """Return True when quote timestamp falls on the current IST calendar date (holiday guard)."""
    if not quote_ts:
        return False
    try:
        parsed = datetime.fromisoformat(str(quote_ts).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(IST_ZONE).date() == now_dt.astimezone(IST_ZONE).date()
    except Exception:
        return False


def _save_bot_runtime_state(should_run: bool, market_mode: str, auto_strategy: str) -> None:
    """Persist desired autonomous mode outside pytest so server restarts preserve Swing paper tracking."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        BOT_RUNTIME_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = BOT_RUNTIME_STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "should_run": bool(should_run),
                    "market_mode": market_mode,
                    "auto_strategy": auto_strategy,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp.replace(BOT_RUNTIME_STATE_PATH)
    except OSError:
        pass


def load_bot_runtime_state() -> Dict[str, Any]:
    """Load persisted autonomous mode config (defaults to stopped outside pytest)."""
    if os.environ.get("PYTEST_CURRENT_TEST") or not BOT_RUNTIME_STATE_PATH.is_file():
        return {"should_run": False, "market_mode": "stocks", "auto_strategy": "swing_cnc"}
    try:
        raw = json.loads(BOT_RUNTIME_STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                "should_run": bool(raw.get("should_run", False)),
                "market_mode": str(raw.get("market_mode", "stocks")),
                "auto_strategy": str(raw.get("auto_strategy", "swing_cnc")),
            }
    except (OSError, json.JSONDecodeError):
        pass
    return {"should_run": False, "market_mode": "stocks", "auto_strategy": "swing_cnc"}


def _update_swing_trailing_stop(
    position: Dict[str, Any],
    entry_price: float,
    current_price: float,
) -> bool:
    """Persist the peak and activate a breakeven-plus stop after a +6% run-up."""
    if entry_price <= 0 or current_price <= 0:
        return False
    highest_price = round(
        max(float(position.get("highest_price") or entry_price), current_price),
        4,
    )
    trailing_active = bool(position.get("trailing_stop_active", False)) or (
        highest_price >= entry_price * (1.0 + SWING_TRAILING_ACTIVATION_PCT / 100.0)
    )
    changed = (
        position.get("highest_price") != highest_price
        or position.get("trailing_stop_active") != trailing_active
    )
    position["highest_price"] = highest_price
    position["trailing_stop_active"] = trailing_active
    if trailing_active:
        stop_price = round(entry_price * (1.0 + SWING_TRAILING_LOCK_PCT / 100.0), 4)
        changed = changed or position.get("trailing_stop_price") != stop_price
        position["trailing_stop_price"] = stop_price
    return changed


def _is_swing_entry_gap_acceptable(current_price: float, reference_close: float) -> bool:
    if current_price <= 0 or reference_close <= 0:
        return False
    gap_pct = (current_price / reference_close - 1.0) * 100.0
    return (SWING_ENTRY_MIN_GAP_PCT - 1e-9) <= gap_pct <= (SWING_ENTRY_MAX_GAP_PCT + 1e-9)


class AITradingEngine:
    def __init__(self):
        self.is_running = False
        self.logs: List[Dict[str, Any]] = []
        self.trade_journal: List[Dict[str, Any]] = []
        self.task = None
        self.broker = None
        self.market_mode = "stocks"
        self.auto_strategy: AutoStrategyMode = "swing_cnc"
        self.cycle_count = 0
        self.last_cycle_at: Optional[str] = None
        self._last_cache_refresh: float = 0.0
        self._last_news_sync: float = 0.0
        self._last_offhours_log: float = 0.0
        self._latest_quote_ts: Dict[str, Any] = {}
        self.enforce_cnc_cost_hurdle: bool = "PYTEST_CURRENT_TEST" not in os.environ
        self._exit_plans: Dict[str, Dict] = {}
        self._entry_times: Dict[str, datetime] = {}
        self._entry_contexts: Dict[str, Dict[str, Any]] = {}
        self._closed_trades: List[Dict[str, Any]] = []
        self._adaptive_size_multiplier: float = 1.0
        self._latest_market_regime: Dict[str, Any] = {}
        self.manifest = self._load_manifest()
        self.risk_manager = RiskManager()
        self.consecutive_losses = 0
        self.risk_manager.reset_consecutive_losses()
        self.daily_realised_loss = 0.0
        self.trading_date = None
        self.kill_switches = {
            "LIVE_TRADING_ENABLED": False,
            "PAPER_TRADING_ENABLED": True,
            "PIT_VIOLATION_KILL": True,
            "STALE_DATA_KILL": True,
            "MISSING_EVENT_TIMESTAMP_KILL": False,
            "INVALID_MODEL_VERSION_KILL": True,
        }
        self.regime_stats = {
            "trending": {"trades": 0, "wins": 0, "pnl": 0.0, "expectancy": 0.0, "win_rate_pct": 0.0},
            "ranging": {"trades": 0, "wins": 0, "pnl": 0.0, "expectancy": 0.0, "win_rate_pct": 0.0},
            "high_volatility": {"trades": 0, "wins": 0, "pnl": 0.0, "expectancy": 0.0, "win_rate_pct": 0.0},
            "low_volatility": {"trades": 0, "wins": 0, "pnl": 0.0, "expectancy": 0.0, "win_rate_pct": 0.0},
        }

    def _record_closed_trade_learning(
        self,
        *,
        symbol: str,
        regime: str,
        realized_pnl: float,
        notional: float = 0.0,
        commission: float = 0.0,
        reason: str = "",
        strategy: str = "swing_cnc",
        entry_price: float = 0.0,
        exit_price: float = 0.0,
        predicted_swing_pct: float | None = None,
        predicted_deep_pct: float | None = None,
        ml_probability: float | None = None,
        entry_features: Dict[str, Any] | None = None,
    ) -> None:
        """Update regime telemetry, persistent fast online learner, adaptive sizing, and LLM post-mortem."""
        reg_key = regime if regime in self.regime_stats else "trending"
        stats = self.regime_stats[reg_key]
        stats["trades"] += 1
        if realized_pnl > 0:
            stats["wins"] += 1
        stats["pnl"] = round(float(stats["pnl"]) + float(realized_pnl), 2)
        stats["expectancy"] = round(stats["pnl"] / stats["trades"], 2)
        stats["win_rate_pct"] = round(stats["wins"] / stats["trades"] * 100.0, 2)

        ret_pct = (realized_pnl / notional * 100.0) if notional > 0 else 0.0
        if strategy == "swing_cnc":
            self.risk_manager.record_trade_outcome(realized_pnl)
            self.consecutive_losses = self.risk_manager.consecutive_losses
        else:
            self.risk_manager.consecutive_losses = self.consecutive_losses
        self._closed_trades.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "regime": reg_key,
            "pnl": round(float(realized_pnl), 2),
            "notional": round(float(notional), 2),
            "commission": round(float(commission), 2),
            "return_pct": round(float(ret_pct), 4),
            "reason": reason,
        })
        if len(self._closed_trades) > 500:
            self._closed_trades = self._closed_trades[-500:]

        # Persist outcome & immediately adapt weights/biases in OnlineLearner
        try:
            from intelligence.online_learner import online_learner

            ctx = self._entry_contexts.pop(symbol.upper(), {}) if not entry_features else {}
            pred_sw = predicted_swing_pct if predicted_swing_pct is not None else ctx.get("predicted_swing_pct")
            pred_dp = predicted_deep_pct if predicted_deep_pct is not None else ctx.get("predicted_deep_pct")
            ml_p = ml_probability if ml_probability is not None else ctx.get("ml_probability")
            feats = entry_features or ctx.get("features")
            outcome_rec = online_learner.record_outcome(
                symbol=symbol,
                strategy=strategy,
                sector=SYMBOL_SECTORS.get(symbol.upper(), "OTHER"),
                regime=reg_key,
                entry_price=entry_price,
                exit_price=exit_price,
                realized_pnl=realized_pnl,
                realized_pct=ret_pct,
                predicted_swing_pct=pred_sw,
                predicted_deep_pct=pred_dp,
                ml_probability=ml_p,
                reason=reason,
                entry_features=feats,
            )
            adj = online_learner.adjust_prediction(
                symbol=symbol,
                sector=SYMBOL_SECTORS.get(symbol.upper(), "OTHER"),
                regime=reg_key,
                features=feats,
            )
            self._adaptive_size_multiplier = float(adj.get("size_multiplier", 1.0))
            if realized_pnl < 0 and "PYTEST_CURRENT_TEST" not in os.environ:
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(online_learner.run_llm_post_mortem(outcome_rec, feats))
                except RuntimeError:
                    pass
                self.add_log(
                    "INFO",
                    f"[AI LEARN] Recorded loss on {symbol} ({ret_pct:+.2f}%, {outcome_rec.get('mistake_type')}): "
                    f"weights={online_learner.get_ensemble_weights()}, size={self._adaptive_size_multiplier:.2f}x",
                )
        except Exception:
            recent = self._closed_trades[-8:]
            if len(recent) >= 4:
                gw = sum(t["pnl"] for t in recent if t["pnl"] > 0)
                gl = abs(sum(t["pnl"] for t in recent if t["pnl"] <= 0))
                pf = (gw / gl) if gl > 0 else (2.0 if gw > 0 else 1.0)
                exp = sum(t["pnl"] for t in recent) / len(recent)
                new_mult = 0.65 if (exp < 0.0 or pf < 0.90) else 1.0
                if new_mult != self._adaptive_size_multiplier:
                    self._adaptive_size_multiplier = new_mult
                    self.add_log(
                        "INFO",
                        f"[AI LEARN] Adjusted adaptive sizing -> {new_mult:.2f}x (rolling Expectancy=Rs.{exp:.2f}, PF={pf:.2f}).",
                    )

    async def reset_paper_account(
        self,
        *,
        initial_capital: float = 20_000.0,
        clear_ledger: bool = True,
        reset_learning: bool = False,
    ) -> Dict[str, Any]:
        """Reset PaperBroker capital, open positions, and optional swing ledger for a clean paper session."""
        from trading.paper_broker import PaperBroker, default_paper_state_path
        from intelligence.swing_alpha import _save_ledger

        cap = max(1_000.0, float(initial_capital))
        if self.broker is not None and not getattr(self.broker, "is_paper", True):
            return {"status": "blocked", "reason": "Cannot reset live real-money broker."}

        self.stop()
        state_path = default_paper_state_path()
        if state_path is not None and state_path.exists():
            state_path.unlink(missing_ok=True)
        self.broker = PaperBroker(
            initial_capital=cap,
            market_mode=self.market_mode,
            state_path=state_path,
        )
        self.broker._save_state()
        self._exit_plans.clear()
        self._entry_times.clear()
        self._entry_contexts.clear()
        self._closed_trades.clear()
        self.trade_journal.clear()
        self.consecutive_losses = 0
        self.risk_manager.reset_consecutive_losses()
        self.daily_realised_loss = 0.0
        self.cycle_count = 0

        if clear_ledger and os.environ.get("PYTEST_CURRENT_TEST") is None:
            _save_ledger({"schema_version": 1, "tranches": []})
        if reset_learning:
            try:
                from intelligence.online_learner import online_learner

                online_learner.reset(keep_llm_lessons=True)
            except Exception:
                pass
        try:
            from intelligence.training_pipeline import _clear_inference_caches

            _clear_inference_caches()
        except Exception:
            pass

        self.add_log("INFO", f"[PAPER RESET] Reset PaperBroker to Rs.{cap:,.2f} (ledger_cleared={clear_ledger}).")
        acct = await self.broker.get_account()
        return {"status": "ok", "account": acct, "ledger_cleared": clear_ledger}

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Compute institutional evaluation metrics from closed-loop realized trades."""
        import math

        trades = list(self._closed_trades)
        n = len(trades)
        if n == 0:
            return {
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "expectancy_inr": 0.0,
                "max_drawdown_pct": 0.0,
                "sharpe_ratio": 0.0,
                "total_realized_pnl": 0.0,
                "total_costs_inr": 0.0,
                "adaptive_size_multiplier": self._adaptive_size_multiplier,
                "regime_stats": self.regime_stats,
                "risk_telemetry": self.risk_manager.get_metrics_summary(),
                "market_regime": self._latest_market_regime or None,
            }

        pnls = [float(t["pnl"]) for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gw = sum(wins)
        gl = abs(sum(losses))
        pf = round(gw / gl, 2) if gl > 0 else round(gw, 2)
        expectancy = round(sum(pnls) / n, 2)
        win_rate = round(len(wins) / n * 100.0, 2)

        # Equity trajectory peak-to-trough drawdown over closed trades
        from core.config import get_settings

        base_cap = float(
            getattr(self.broker, "_initial_capital", 0.0)
            or get_settings().paper_trading_initial_capital
        )
        eq = base_cap
        peak = base_cap
        max_dd_pct = 0.0
        for p in pnls:
            eq += p
            peak = max(peak, eq)
            if peak > 0:
                max_dd_pct = max(max_dd_pct, (peak - eq) / peak * 100.0)

        rets = [float(t["return_pct"]) for t in trades if abs(float(t.get("notional", 0.0))) > 0]
        sharpe = 0.0
        if len(rets) >= 2:
            mean_r = sum(rets) / len(rets)
            var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
            std_r = math.sqrt(max(0.0, var_r))
            if std_r > 1e-9:
                sharpe = round((mean_r / std_r) * math.sqrt(len(rets)), 2)

        total_costs = round(sum(float(t.get("commission", 0.0)) for t in trades), 2)
        return {
            "total_trades": n,
            "win_rate_pct": win_rate,
            "profit_factor": pf,
            "expectancy_inr": expectancy,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_ratio": sharpe,
            "total_realized_pnl": round(sum(pnls), 2),
            "total_costs_inr": total_costs,
            "adaptive_size_multiplier": self._adaptive_size_multiplier,
            "regime_stats": self.regime_stats,
            "risk_telemetry": self.risk_manager.get_metrics_summary(),
            "market_regime": self._latest_market_regime or None,
        }

    def _load_manifest(self):
        manifest_path = os.path.join(os.path.dirname(__file__), "..", "core", "freeze_manifest.json")
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"model_version": "UNKNOWN", "strategy_parameters": {"ml_probability_threshold": 0.6}}

    def add_log(self, level: str, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        safe_message = message.encode("ascii", errors="replace").decode("ascii")
        self.logs.append({"time": timestamp, "level": level, "message": safe_message})
        if len(self.logs) > 250:
            self.logs = self.logs[-250:]
        if len(self.logs) > 250:
            self.logs = self.logs[-250:]

    def set_auto_strategy(self, auto_strategy: AutoStrategyMode) -> AutoStrategyMode:
        if auto_strategy not in ("swing_cnc", "hybrid", "intraday"):
            raise ValueError("auto_strategy must be 'swing_cnc', 'hybrid', or 'intraday'")
        self.auto_strategy = auto_strategy
        self.add_log("INFO", f"[AI MODE] Auto strategy set to: {auto_strategy.upper()}")
        return self.auto_strategy

    def get_protected_swing_symbols(self) -> set[str]:
        """Return uppercase symbols currently held in open 15-day CNC swing tranches."""
        from intelligence.swing_alpha import _load_ledger

        ledger = _load_ledger()
        syms: set[str] = set()
        for tranche in ledger.get("tranches", []):
            if tranche.get("status") != "open":
                continue
            for pos in tranche.get("positions", []):
                if pos.get("result") is None and pos.get("symbol"):
                    syms.add(str(pos["symbol"]).upper())
        return syms

    async def _ensure_broker(self):
        """Initialize or reuse the persistent PaperBroker / LiveBroker singleton."""
        from core.config import get_settings

        settings = get_settings()
        if self.broker is not None:
            return self.broker

        if settings.live_trading_enabled:
            from trading.live_broker import LiveBroker

            self.broker = LiveBroker(
                api_key=os.environ.get("UPSTOX_API_KEY", ""),
                api_secret=os.environ.get("UPSTOX_API_SECRET", ""),
                redirect_uri=os.environ.get("UPSTOX_REDIRECT_URI", "https://127.0.0.1"),
            )
            self.add_log("WARN", "[LIVE] LIVE TRADING ENABLED. Using real Upstox account.")
        else:
            from trading.paper_broker import PaperBroker, default_paper_state_path

            self.broker = PaperBroker(
                initial_capital=settings.paper_trading_initial_capital,
                market_mode=self.market_mode,
                state_path=default_paper_state_path(),
            )
            self.add_log(
                "INFO",
                f"[PAPER] Paper trading active. Capital: Rs.{settings.paper_trading_initial_capital:,.2f}",
            )
        try:
            from trading.execution_agent import execution_agent
            execution_agent.attach_broker(self.broker)
        except Exception:
            pass
        return self.broker

    def start(self, market_mode: str = "stocks", auto_strategy: AutoStrategyMode | None = None):
        if market_mode not in {"stocks", "crypto"}:
            raise ValueError("market_mode must be 'stocks' or 'crypto'")
        if auto_strategy is not None:
            self.set_auto_strategy(auto_strategy)

        if not self.is_running:
            self.market_mode = market_mode
            if market_mode == "crypto":
                self.add_log("WARN", "[CRYPTO] CoinDCX adapter is not configured. Stock engine remains unchanged.")
                return False

            model_ver = self.manifest.get("model_version", "Phase-1")
            ml_thresh = self.manifest.get("strategy_parameters", {}).get("ml_probability_threshold", 0.6)
            if self.kill_switches["INVALID_MODEL_VERSION_KILL"] and model_ver == "UNKNOWN":
                self.add_log("ERROR", "[FATAL] Invalid Model Version in manifest. Refusing start.")
                self.is_running = False
                return False

            self.is_running = True
            _save_bot_runtime_state(True, self.market_mode, self.auto_strategy)
            mode_note = (
                " | Swing-only paper mode (Intraday & Daily disabled; CNC brokerage+DP enabled)"
                if self.auto_strategy == "swing_cnc"
                else ""
            )
            self.add_log(
                "INFO",
                f"[START] Autonomous AI Engine started | mode={self.auto_strategy.upper()} | model={model_ver} | th={ml_thresh}{mode_note}",
            )
            self.task = asyncio.create_task(self._trade_loop())
            return True
        return False

    def stop(self):
        if self.is_running:
            self.is_running = False
            _save_bot_runtime_state(False, self.market_mode, self.auto_strategy)
            self.add_log("WARN", "[STOP] Autonomous AI Engine stopped.")
            if self.task:
                self.task.cancel()
                self.task = None

    async def _mark_positions_to_live(self, broker, instruments: Dict[str, str]) -> Dict[str, float]:
        """Refresh open positions with live Upstox LTPs and publish ticks to LiveFeed."""
        quotes: Dict[str, float] = {}
        positions = await broker.get_positions()
        if not positions:
            return quotes

        pos_pairs: list[tuple[str, str]] = []
        for pos in positions:
            raw_ticker = pos.get("ticker", pos.get("symbol", ""))
            sym = str(pos.get("symbol") or raw_ticker.split("|")[-1]).upper()
            if sym in instruments:
                pos_pairs.append((raw_ticker, sym))

        if not pos_pairs:
            return quotes

        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from services.ingestion import live_feed
                from services.providers.upstox_market_data import get_live_quotes_batch

                batch = await get_live_quotes_batch([sym for _, sym in pos_pairs])
                for raw_ticker, sym in pos_pairs:
                    q = batch.get(sym)
                    if not q:
                        continue
                    ltp = float(q.get("ltp") or 0.0)
                    if ltp > 0:
                        quotes[sym] = ltp
                        if q.get("timestamp"):
                            self._latest_quote_ts[sym] = q.get("timestamp")
                        if hasattr(broker, "update_price"):
                            broker.update_price(raw_ticker, ltp)
                        try:
                            live_feed.on_tick(q)
                        except Exception:
                            pass
                if quotes:
                    return quotes
            except Exception:
                pass

        for raw_ticker, sym in pos_pairs:
            try:
                q = await get_live_quote(sym)
                ltp = float(q.get("ltp") or 0.0)
                if ltp > 0:
                    quotes[sym] = ltp
                    if q.get("timestamp"):
                        self._latest_quote_ts[sym] = q.get("timestamp")
                    if hasattr(broker, "update_price"):
                        broker.update_price(raw_ticker, ltp)
            except Exception:
                continue
        return quotes

    async def _run_swing_cycle(self, broker, instruments: Dict[str, str], live_quotes: Dict[str, float]) -> Dict[str, Any]:
        """Autonomous 15-Day CNC Swing AI: refresh daily data, manage tranche exits, and enter scheduled tranches."""
        from core.config import get_settings
        from intelligence.readiness import get_readiness_snapshot
        from intelligence.swing_alpha import (
            SWING_CONVICTION_ENTRY_PCT,
            SWING_DELIVERY_RT_COST_PCT,
            SWING_HORIZON_SESSIONS,
            SWING_MAX_ENTRY_RSI,
            SWING_MAX_PER_SECTOR,
            SWING_MAX_POSITIONS,
            SWING_MAX_SMA20_DIST_PCT,
            SWING_REBALANCE_STEP,
            SWING_TOTAL_ALLOCATION_PCT,
            _load_ledger,
            _save_ledger,
            record_swing_paper_tranche,
            refresh_daily_cache_from_upstox,
            resolve_swing_paper_tranche,
            score_latest_swing_universe,
        )

        settings = get_settings()
        readiness = get_readiness_snapshot()
        now_dt = datetime.now(timezone.utc)
        summary: Dict[str, Any] = {
            "entered": [],
            "exited": [],
            "skipped_gap": [],
            "skipped_veto": [],
            "skipped_reason": None,
        }

        if not readiness.get("swing_oos_ready"):
            summary["skipped_reason"] = "swing_oos_not_ready"
            self.add_log("WARN", "[SWING AI] OOS validation gate blocked — holding cash.")
            return summary

        # Refresh daily Upstox V3 cache at most once every 30 minutes outside pytest
        now_mono = asyncio.get_running_loop().time()
        if not os.environ.get("PYTEST_CURRENT_TEST") and (now_mono - self._last_cache_refresh) > 1800:
            self._last_cache_refresh = now_mono
            try:
                ref_res = await refresh_daily_cache_from_upstox(days_back=30)
                if ref_res.get("updated_symbols", 0) > 0:
                    self.add_log("INFO", f"[SWING AI] Synced {ref_res['updated_symbols']} NSE daily V3 histories from Upstox.")
            except Exception as exc:
                self.add_log("WARN", f"[SWING AI] Daily cache sync skipped: {exc}")

        if "PYTEST_CURRENT_TEST" not in os.environ and not _is_nse_swing_session_open(now_dt):
            summary["skipped_reason"] = "nse_market_closed"
            if (now_mono - self._last_offhours_log) > 1800 or self.cycle_count <= 1:
                self._last_offhours_log = now_mono
                self.add_log(
                    "INFO",
                    "[SWING AI] Outside live NSE session (09:15-15:30 IST) — MTM synced; waiting for live market hours.",
                )
            return summary

        account = await broker.get_account()
        equity = float(account.get("total_equity") or settings.paper_trading_initial_capital)
        cash = float(account.get("cash") or 0.0)

        # ── Step A: Manage open Swing CNC Tranches (15-session horizon or -8% protective stop) ──
        positions = await broker.get_positions()
        pos_by_sym = {str(p.get("symbol", "")).upper(): p for p in positions}
        ledger = _load_ledger()
        open_tranches = [t for t in ledger.get("tranches", []) if t.get("status") == "open"]
        ledger_changed = False

        for tranche in open_tranches:
            sessions_held = _trading_sessions_elapsed(str(tranche.get("entry_date", "")), now_dt)
            exit_prices: Dict[str, float] = {}
            exit_realized_pnls: Dict[str, float] = {}
            exit_reasons: Dict[str, str] = {}

            for tpos in tranche.get("positions", []):
                if tpos.get("result") is not None:
                    continue
                sym = str(tpos.get("symbol", "")).upper()
                broker_pos = pos_by_sym.get(sym)
                if not broker_pos or abs(float(broker_pos.get("quantity", 0))) <= 0:
                    continue

                ltp = live_quotes.get(sym)
                quote_ts = self._latest_quote_ts.get(sym)
                if not ltp or ltp <= 0 or (quote_ts is None and "PYTEST_CURRENT_TEST" not in os.environ):
                    try:
                        q = await get_live_quote(sym)
                        ltp = float(q.get("ltp") or 0.0)
                        quote_ts = q.get("timestamp")
                        if quote_ts:
                            self._latest_quote_ts[sym] = quote_ts
                    except Exception:
                        ltp = float(broker_pos.get("current_price") or broker_pos.get("avg_price") or 0.0)

                if "PYTEST_CURRENT_TEST" not in os.environ and not _is_quote_from_today_ist(quote_ts, now_dt):
                    continue

                entry_px = float(broker_pos.get("avg_price") or tpos.get("entry_close") or ltp)
                pnl_pct = ((ltp - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0
                ledger_changed = _update_swing_trailing_stop(tpos, entry_px, ltp) or ledger_changed
                trailing_active = bool(tpos.get("trailing_stop_active", False))

                reason = None
                if sessions_held >= SWING_HORIZON_SESSIONS:
                    reason = f"15D_HORIZON_MATURED ({sessions_held} sessions)"
                elif trailing_active and ltp <= float(tpos.get("trailing_stop_price", 0.0)):
                    reason = (
                        f"SWING_TRAILING_STOP (locked +{SWING_TRAILING_LOCK_PCT:.1f}% "
                        f"after +{SWING_TRAILING_ACTIVATION_PCT:.1f}% peak)"
                    )
                elif pnl_pct <= SWING_PROTECTIVE_STOP_PCT:
                    reason = f"SWING_STOP_LOSS ({pnl_pct:.2f}% <= {SWING_PROTECTIVE_STOP_PCT:.1f}%)"

                if reason:
                    qty_to_sell = min(int(tpos.get("suggested_qty") or 0), int(abs(float(broker_pos.get("quantity", 0)))))
                    if qty_to_sell <= 0:
                        continue
                    sell_ticker = broker_pos.get("ticker", sym)
                    sell_res = await broker.place_order(
                        ticker=sell_ticker,
                        direction="SELL",
                        quantity=qty_to_sell,
                        order_type="MARKET",
                        price=ltp,
                        tag="swing_15d_cnc_exit",
                    )
                    if sell_res.get("status") in ("FILLED", "COMPLETE", "EXCHANGE_PENDING"):
                        exit_prices[sym] = ltp
                        exit_reasons[sym] = reason
                        realized = float(sell_res.get("realized_pnl", 0.0))
                        exit_realized_pnls[sym] = realized
                        self.daily_realised_loss += min(0.0, realized)
                        self._record_closed_trade_learning(
                            symbol=sym,
                            regime="trending" if pnl_pct >= 0 else "ranging",
                            realized_pnl=realized,
                            notional=float(sell_res.get("notional") or ltp * qty_to_sell),
                            commission=float(sell_res.get("commission") or 0.0),
                            reason=reason,
                            strategy="swing_cnc",
                            entry_price=entry_px,
                            exit_price=ltp,
                            predicted_swing_pct=tpos.get("predicted_15d_pct"),
                            predicted_deep_pct=tpos.get("deep_pred_15d_pct"),
                            ml_probability=tpos.get("ml_probability"),
                        )
                        fees_paid = float(sell_res.get("commission") or 0.0)
                        dp_paid = float(sell_res.get("dp_charge") or 0.0)
                        summary["exited"].append({"symbol": sym, "qty": qty_to_sell, "price": ltp, "reason": reason, "pnl": realized, "fees": fees_paid, "dp_charge": dp_paid})
                        self.add_log("INFO", f"[SWING EXIT] {sym} x{qty_to_sell} @ Rs.{ltp:.2f} | {reason} | Net PnL: Rs.{realized:.2f} (Exit fees Rs.{fees_paid:.2f}, DP Rs.{dp_paid:.2f})")

            if ledger_changed:
                _save_ledger(ledger)
                ledger_changed = False

            if exit_prices:
                updated_tranche = resolve_swing_paper_tranche(
                    tranche["tranche_id"],
                    exit_prices,
                    realized_pnls=exit_realized_pnls,
                )
                tranche.update(updated_tranche)

        # Recompute open tranches after exits
        ledger = _load_ledger()
        open_tranches = [t for t in ledger.get("tranches", []) if t.get("status") == "open"]
        max_tranches = max(1, SWING_HORIZON_SESSIONS // SWING_REBALANCE_STEP)

        if len(open_tranches) >= max_tranches:
            summary["skipped_reason"] = f"max_tranches_active ({len(open_tranches)}/{max_tranches})"
            self.add_log("INFO", f"[SWING AI] Holding {len(open_tranches)}/{max_tranches} active staggered tranches.")
            return summary

        if open_tranches:
            latest_entry = max(str(t.get("entry_date", "")) for t in open_tranches)
            sessions_since_last = _trading_sessions_elapsed(latest_entry, now_dt)
            if sessions_since_last < SWING_REBALANCE_STEP:
                summary["skipped_reason"] = f"waiting_rebalance_cadence ({sessions_since_last}/{SWING_REBALANCE_STEP} sessions)"
                self.add_log(
                    "INFO",
                    f"[SWING AI] Holding {len(open_tranches)}/{max_tranches} tranches | next scheduled tranche in {SWING_REBALANCE_STEP - sessions_since_last} session(s).",
                )
                return summary

        # ── Step B: Stress Gate + Score Universe & Allocate Scheduled Tranche ─────
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                stress_rep_p = Path(__file__).parent.parent / "data" / "monte_carlo_stress_report.json"
                if stress_rep_p.is_file():
                    stress_rep = json.loads(stress_rep_p.read_text(encoding="utf-8"))
                    if stress_rep.get("stress_gate_passed") is False:
                        summary["skipped_reason"] = "monte_carlo_stress_gate_failed"
                        self.add_log("WARN", "[STRESS GATE VETO] 10k Monte Carlo P(>20% DD) failed; halting new Swing allocations.")
                        return summary
            except Exception:
                pass

        scored = await asyncio.to_thread(score_latest_swing_universe, capital=equity)
        if scored.get("status") != "ok":
            summary["skipped_reason"] = f"score_status={scored.get('status')}"
            self.add_log("WARN", f"[SWING AI] Scoring unavailable ({scored.get('status')}).")
            return summary

        account = await broker.get_account()
        equity = float(account.get("total_equity") or equity)
        cash = float(account.get("cash") or cash)
        deployed_pct = (float(account.get("total_market_value") or 0.0) / equity * 100.0) if equity > 0 else 0.0
        if deployed_pct >= SWING_TOTAL_ALLOCATION_PCT:
            summary["skipped_reason"] = f"capital_cap_reached ({deployed_pct:.1f}% >= {SWING_TOTAL_ALLOCATION_PCT}%)"
            self.add_log("INFO", f"[SWING AI] Deployed exposure {deployed_pct:.1f}% reached {SWING_TOTAL_ALLOCATION_PCT}% cap.")
            return summary

        current_positions = await broker.get_positions()
        existing_syms = {str(p.get("symbol", "")).upper() for p in current_positions}
        positions_map = {p.get("ticker", p.get("symbol")): p for p in current_positions}
        accepted_recs: List[dict] = []
        accepted_sector_counts: Dict[str, int] = {}

        from intelligence.event_radar import event_radar
        from intelligence.ai_debate import ai_debate_engine

        macro_events = event_radar.fetch_recent_events("NIFTY50", include_simulated=False)
        macro_veto = next(
            (ai_debate_engine._hard_veto_reason(str(e.get("headline", ""))) for e in macro_events if ai_debate_engine._hard_veto_reason(str(e.get("headline", "")))),
            None,
        )
        if macro_veto:
            summary["skipped_reason"] = "macro_event_veto"
            self.add_log("WARN", f"[SWING MACRO VETO] Halted new Swing entries: {macro_veto}")
            return summary

        candidates = scored.get("all_ranked") or scored.get("recommendations", [])
        for rec in candidates[: max(SWING_MAX_POSITIONS * 3, 20)]:
            if len(accepted_recs) >= SWING_MAX_POSITIONS:
                break
            sym = str(rec.get("symbol", "")).upper()
            pred_net = float(rec.get("predicted_15d_net_pct", 0.0))
            pred_gross = float(
                rec.get("predicted_15d_gross_pct")
                or (pred_net + SWING_DELIVERY_RT_COST_PCT)
            )
            if (
                not sym
                or sym == "NIFTY50"
                or sym in existing_syms
                or not rec.get("core_eligible", True)
                or rec.get("direction") != "LONG"
                or pred_net <= 0.0
                or pred_gross < SWING_CONVICTION_ENTRY_PCT
                or float(rec.get("rsi14") or 50.0) > SWING_MAX_ENTRY_RSI
                or float(rec.get("sma20_dist_pct") or rec.get("sma20_dist") or 0.0) > SWING_MAX_SMA20_DIST_PCT
            ):
                continue

            sym_events = event_radar.fetch_recent_events(sym, include_simulated=False)
            sym_veto = next(
                (ai_debate_engine._hard_veto_reason(str(e.get("headline", ""))) for e in sym_events if ai_debate_engine._hard_veto_reason(str(e.get("headline", "")))),
                None,
            )
            if sym_veto:
                summary["skipped_veto"].append(sym)
                self.add_log("WARN", f"[SWING EVENT VETO] Skipped {sym}: {sym_veto}; checking next rank.")
                continue

            sector = str(rec.get("sector") or SYMBOL_SECTORS.get(sym, "OTHER"))
            held_in_sector = sum(
                1
                for position in current_positions
                if SYMBOL_SECTORS.get(str(position.get("symbol", "")).upper(), "OTHER")
                == sector
            )
            if held_in_sector + accepted_sector_counts.get(sector, 0) >= SWING_MAX_PER_SECTOR:
                continue

            last_close = float(rec.get("last_close") or 0.0)
            if last_close <= 0:
                self.add_log("WARN", f"[SWING ENTRY] Skipped {sym}: reference close is missing.")
                continue
            try:
                q = await get_live_quote(sym)
                exec_price = float(q.get("ltp") or 0.0)
                if exec_price <= 0:
                    self.add_log("WARN", f"[SWING ENTRY] Skipped {sym}: live quote is unavailable.")
                    continue
                bid_px = float(q.get("bid") or 0.0)
                ask_px = float(q.get("ask") or 0.0)
                if bid_px > 0 and ask_px > bid_px:
                    spread_pct = (ask_px - bid_px) / exec_price * 100.0
                    if spread_pct > SWING_MAX_SPREAD_PCT:
                        self.add_log("WARN", f"[SWING LIQUIDITY GUARD] Skipped {sym}: wide bid-ask spread {spread_pct:.2f}% > {SWING_MAX_SPREAD_PCT:.1f}%.")
                        continue
                if q.get("timestamp"):
                    q_ts = datetime.fromisoformat(str(q["timestamp"]).replace("Z", "+00:00"))
                    price_age = max(0.0, (datetime.now(timezone.utc) - q_ts).total_seconds())
                else:
                    price_age = float("inf")
            except Exception as quote_exc:
                self.add_log("WARN", f"[SWING ENTRY] Skipped {sym}: live quote failed ({quote_exc}).")
                continue

            opening_gap_pct = (exec_price / last_close - 1.0) * 100.0
            if "PYTEST_CURRENT_TEST" not in os.environ and not _is_quote_from_today_ist(q.get("timestamp"), now_dt):
                self.add_log(
                    "INFO",
                    f"[SWING HOLIDAY/STALE GUARD] Skipped {sym}: quote timestamp ({q.get('timestamp')}) is not from today's NSE session.",
                )
                continue
            if not _is_swing_entry_gap_acceptable(exec_price, last_close):
                summary["skipped_gap"].append({"symbol": sym, "gap_pct": round(opening_gap_pct, 2)})
                self.add_log(
                    "INFO",
                    f"[SWING ENTRY] Skipped {sym}: live gap {opening_gap_pct:+.2f}% outside "
                    f"[{SWING_ENTRY_MIN_GAP_PCT:.1f}%, +{SWING_ENTRY_MAX_GAP_PCT:.1f}%]; checking next rank.",
                )
                continue

            from trading.paper_broker import estimate_cnc_round_trip_cost

            sector_notional = sum(
                abs(float(p.get("quantity", 0)) * float(p.get("current_price") or p.get("avg_price") or 0.0))
                for p in current_positions
                if SYMBOL_SECTORS.get(str(p.get("symbol", "")).upper(), "OTHER") == sector
            )
            sector_pct = (sector_notional / equity * 100.0) if equity > 0 else 0.0
            budget = float(rec.get("suggested_budget_inr") or (equity * (SWING_TOTAL_ALLOCATION_PCT / SWING_MAX_POSITIONS / max_tranches) / 100.0))
            budget *= float(getattr(self, "_adaptive_size_multiplier", 1.0))
            qty = int(budget / exec_price) if exec_price > 0 else 0
            max_cap_qty = int((equity * (settings.max_position_size_pct / 100.0)) / exec_price) if exec_price > 0 else 0
            if max_cap_qty > 0:
                qty = min(qty, max_cap_qty)
            elif 0 < exec_price <= equity * (settings.max_position_size_pct / 100.0):
                qty = 1

            pred_gross_pct = float(
                rec.get("predicted_15d_gross_pct")
                or (float(rec.get("predicted_15d_net_pct", 0.0)) + SWING_DELIVERY_RT_COST_PCT)
            )
            est_cost = estimate_cnc_round_trip_cost(qty * exec_price) if qty > 0 else {"total_pct": 999.0, "total_inr": 0.0}
            if qty > 0 and max_cap_qty > qty and est_cost["total_pct"] >= pred_gross_pct:
                viable_cap_qty = min(max_cap_qty, int(max(0.0, cash * 0.97) / exec_price)) if exec_price > 0 else qty
                if viable_cap_qty > qty:
                    qty = viable_cap_qty
                    est_cost = estimate_cnc_round_trip_cost(qty * exec_price)

            if qty <= 0:
                continue

            if getattr(self, "enforce_cnc_cost_hurdle", True) and est_cost["total_pct"] >= pred_gross_pct:
                summary.setdefault("skipped_cost", []).append(
                    {"symbol": sym, "est_rt_cost_pct": est_cost["total_pct"], "pred_gross_pct": round(pred_gross_pct, 2)}
                )
                self.add_log(
                    "INFO",
                    f"[SWING COST GUARD] Skipped {sym} x{qty} (Rs.{qty * exec_price:.0f}): "
                    f"est CNC brokerage+DP+STT {est_cost['total_pct']:.2f}% (Rs.{est_cost['total_inr']:.2f}) >= gross pred +{pred_gross_pct:.2f}%.",
                )
                continue

            vix_val = (
                float(self._latest_market_regime["india_vix"])
                if self._latest_market_regime.get("india_vix") is not None
                else None
            )
            try:
                risk_dec = self.risk_manager.evaluate_trade(
                    ticker=sym,
                    direction="BUY",
                    quantity=qty,
                    price=exec_price,
                    portfolio_equity=equity,
                    portfolio_positions=positions_map,
                    portfolio_cash=cash,
                    portfolio_drawdown=float(account.get("drawdown_pct", 0.0)),
                    sector=sector,
                    sector_current_pct=sector_pct,
                    daily_realised_loss_pct=(abs(self.daily_realised_loss) / equity * 100.0) if equity > 0 else 0.0,
                    price_age_seconds=price_age,
                    is_live=not getattr(broker, "is_paper", False),
                    india_vix=vix_val,
                )
            except Exception as risk_exc:
                self.add_log("ERROR", f"[RISK HALT] {risk_exc}")
                self.is_running = False
                summary["skipped_reason"] = str(risk_exc)
                return summary

            if not risk_dec.approved and int(risk_dec.approved_quantity) > 0:
                reduced_qty = int(risk_dec.approved_quantity)
                try:
                    risk_dec = self.risk_manager.evaluate_trade(
                        ticker=sym,
                        direction="BUY",
                        quantity=reduced_qty,
                        price=exec_price,
                        portfolio_equity=equity,
                        portfolio_positions=positions_map,
                        portfolio_cash=cash,
                        portfolio_drawdown=float(account.get("drawdown_pct", 0.0)),
                        sector=sector,
                        sector_current_pct=sector_pct,
                        daily_realised_loss_pct=(abs(self.daily_realised_loss) / equity * 100.0) if equity > 0 else 0.0,
                        price_age_seconds=price_age,
                        is_live=not getattr(broker, "is_paper", False),
                        india_vix=vix_val,
                    )
                    if risk_dec.approved:
                        qty = int(risk_dec.approved_quantity)
                except Exception as risk_exc:
                    self.add_log("ERROR", f"[RISK HALT] {risk_exc}")
                    self.is_running = False
                    summary["skipped_reason"] = str(risk_exc)
                    return summary

            if not risk_dec.approved:
                self.add_log("WARN", f"[SWING RISK] Skipped {sym}: {', '.join(risk_dec.reasons)}")
                continue
            qty = int(risk_dec.approved_quantity or qty)

            swing_tech_score = round(min(99.0, 60.0 + float(rec.get("predicted_15d_net_pct", 0)) * 10.0), 1)

            # Evaluate real 7-Model ML Tribunal + Online Mistake Learner + Live News & LLM Arbiter
            real_ml_prob: float | None = None
            sym_features: Dict[str, Any] = {
                "symbol": sym,
                "ltp": exec_price,
                "close": exec_price,
                "rsi": float(rec.get("rsi14") or 50.0),
                "rsi14": float(rec.get("rsi14") or 50.0),
                "ret_20": float(rec.get("ret_20") or 0.0),
                "return_20": float(rec.get("ret_20") or 0.0),
                "candidate_direction": "LONG",
                "predicted_15d_net_pct": rec.get("predicted_15d_net_pct"),
                "deep_pred_15d_pct": rec.get("deep_pred_15d_pct"),
                "conformal_low_90_pct": rec.get("conformal_low_90_pct"),
                "conformal_high_90_pct": rec.get("conformal_high_90_pct"),
                "conformal_width_90_pct": rec.get("conformal_width_90_pct"),
            }
            if "PYTEST_CURRENT_TEST" not in os.environ:
                try:
                    import pandas as pd
                    from intelligence.feature_store import live_feature_store
                    from intelligence.ml_filter import ml_filter
                    from services.providers.upstox_market_data import compute_features

                    live_f = await compute_features(sym, interval="30m")
                    sym_features = {**live_f, **sym_features}
                    from services.ingestion import live_feed
                    live_feed.on_tick({
                        "symbol": sym,
                        "timestamp": str(q.get("timestamp") or now_dt.isoformat()),
                        "ltp": exec_price,
                        "bid": float(q.get("best_bid") or exec_price),
                        "ask": float(q.get("best_ask") or exec_price),
                        "bid_qty": float(q.get("bid_qty") or 0.0),
                        "ask_qty": float(q.get("ask_qty") or 0.0),
                        "order_book_imbalance": float(q.get("order_book_imbalance") or 0.0),
                        "volume": float(q.get("volume") or 0.0),
                    })
                    if getattr(ml_filter, "is_loaded", False):
                        probs = ml_filter.predict_batch(pd.DataFrame([{**live_f, "direction": 1.0}]))
                        if len(probs):
                            real_ml_prob = round(float(probs[0]), 4)
                except Exception:
                    pass

                # Fast Online Learner cooldown & mistake veto check
                try:
                    from intelligence.online_learner import online_learner

                    ol_adj = online_learner.adjust_prediction(
                        symbol=sym,
                        sector=sector,
                        regime="trending" if scored.get("nifty_above_sma200") else "ranging",
                        features=sym_features,
                    )
                    if ol_adj.get("cooldown_veto"):
                        self.add_log("WARN", f"[AI LEARN VETO] {ol_adj.get('veto_reason')}")
                        continue
                except Exception:
                    pass

            # Real Live News + LLM Arbiter Reasoning (no hardcoded thesis text)
            ev_swing = sym_events[0] if sym_events else {"headline": "NO_CATALYST", "symbol": sym, "event_type": "NONE", "source": "NONE"}
            if not sym_events and "PYTEST_CURRENT_TEST" not in os.environ:
                try:
                    hl_live = await asyncio.to_thread(ai_debate_engine.fetch_live_news, sym)
                    if hl_live and hl_live != "NO_CATALYST":
                        ev_swing = {"headline": hl_live, "symbol": sym, "event_type": "LIVE_NEWS", "source": "YahooFinanceLive"}
                except Exception:
                    pass

            macro_hl = str(macro_events[0].get("headline", "") if macro_events else "")
            if "PYTEST_CURRENT_TEST" not in os.environ:
                swing_debate = await asyncio.to_thread(
                    ai_debate_engine.analyze_event,
                    ev_swing,
                    {**sym_features, "macro_headline": macro_hl},
                    ml_probability=float(real_ml_prob or 0.52),
                    allow_llm_without_headline=True,
                )
            else:
                swing_debate = None

            active_swing_debate = (
                swing_debate
                if (
                    swing_debate is not None
                    and (
                        ev_swing.get("headline", "NO_CATALYST") != "NO_CATALYST"
                        or swing_debate.get("final_decision") == "NO_TRADE"
                        or swing_debate.get("final_decision") == "TRADE"
                    )
                )
                else None
            )

            swing_consensus = evaluate_ensemble_consensus(
                technical_score=swing_tech_score,
                candidate_direction="LONG",
                ml_probability=None,
                quant_net_return_pct=float(rec.get("predicted_15d_net_pct", 0.0)),
                debate_analysis=active_swing_debate,
                macd_hist=sym_features.get("macd_hist"),
                bb_pct_b=sym_features.get("bb_pct_b"),
            )
            if not swing_consensus["approved"]:
                self.add_log("INFO", f"[SWING ENSEMBLE/LLM] Skipped {sym}: {'; '.join(swing_consensus['reasons']) or 'NO_TRADE'}")
                continue

            boss_res: Dict[str, Any] = {}
            if "PYTEST_CURRENT_TEST" not in os.environ or getattr(self, "_enable_boss_in_tests", False):
                try:
                    from intelligence.boss_agent import evaluate_symbol_boss

                    boss_res = await asyncio.wait_for(
                        evaluate_symbol_boss(
                            sym,
                            capital=equity,
                            preloaded={
                                "quote": q,
                                "swing_data": scored,
                                "options_data": self._latest_market_regime,
                            },
                        ),
                        timeout=6.0,
                    )
                    b_news = (boss_res.get("specialists") or {}).get("news_sentiment") or {}
                    b_micro = (boss_res.get("specialists") or {}).get("microstructure") or {}
                    b_fusion = boss_res.get("fusion") or {}
                    if b_news.get("hard_veto"):
                        summary["skipped_veto"].append(sym)
                        self.add_log("WARN", f"[BOSS NEWS VETO] Skipped {sym}: adverse news catalyst flagged.")
                        continue
                    if b_fusion.get("disagreement_detected") and b_micro.get("signal") == "SELL" and qty > 1:
                        qty = max(1, qty // 2)
                        self.add_log(
                            "INFO",
                            f"[BOSS CONFLICT GUARD] {sym}: Micro30m SELL disagrees with Swing LONG; halved qty to {qty}.",
                        )
                except Exception:
                    boss_res = {}

            if "PYTEST_CURRENT_TEST" not in os.environ or getattr(self, "_enable_boss_in_tests", False):
                from trading.execution_agent import execution_agent
                execution_agent.attach_broker(broker)
                exec_res = await execution_agent.execute_order(
                    symbol=sym,
                    side="BUY",
                    qty=qty,
                    price=exec_price,
                    order_type="MARKET",
                    tag="swing_15d_cnc_auto",
                    slice_delay_sec=0.0,
                )
                order_res = {
                    "status": exec_res.get("status", "REJECTED"),
                    "fill_price": exec_res.get("avg_fill_price", exec_price),
                    "notional": exec_res.get("filled_qty", 0) * exec_res.get("avg_fill_price", exec_price),
                    "commission": exec_res.get("total_commission", 0.0),
                    "dp_charge": exec_res.get("total_dp_charge", 0.0),
                    "execution_algo": exec_res.get("execution_algo", "SINGLE_LIMIT"),
                    "vwap_slices": exec_res.get("vwap_slices", 1),
                }
            else:
                order_res = await broker.place_order(
                    ticker=sym,
                    direction="BUY",
                    quantity=qty,
                    order_type="MARKET",
                    price=exec_price,
                    tag="swing_15d_cnc_auto",
                )
            if order_res.get("status") in ("FILLED", "COMPLETE", "EXCHANGE_PENDING"):
                cash -= float(order_res.get("notional", exec_price * qty)) + float(order_res.get("commission", 0.0))
                existing_syms.add(sym)
                filled_rec = {
                    **rec,
                    "last_close": exec_price,
                    "suggested_qty": qty,
                    "suggested_budget_inr": round(float(order_res.get("notional") or exec_price * qty), 2),
                    "ml_probability": real_ml_prob,
                    "boss_fusion": boss_res.get("fusion") if boss_res else None,
                    "microstructure": (boss_res.get("specialists") or {}).get("microstructure") if boss_res else None,
                }
                self._entry_contexts[sym] = {
                    "predicted_swing_pct": rec.get("predicted_15d_net_pct"),
                    "predicted_deep_pct": rec.get("deep_pred_15d_pct"),
                    "ml_probability": real_ml_prob,
                    "features": sym_features,
                }
                accepted_recs.append(filled_rec)
                summary["entered"].append({"symbol": sym, "qty": qty, "price": exec_price})
                self.add_log(
                    "INFO",
                    f"[SWING BUY] {sym} x{qty} @ Rs.{exec_price:.2f} | Est 15d net: +{rec['predicted_15d_net_pct']}% | ML={real_ml_prob} | RSI {rec['rsi14']}",
                )
                accepted_sector_counts[sector] = accepted_sector_counts.get(sector, 0) + 1
                journal_analysis = swing_debate or {
                    "what_changed": f"15d Swing CNC Ridge+PyTorch alpha +{rec['predicted_15d_net_pct']}% (Rank #{rec['rank']})",
                    "expectation_gap": "QUANT_SIGNAL_ONLY",
                    "priced_in": "EVALUATED",
                    "bull_case": f"Sharpe20={rec.get('sharpe_20')}, RSI14={rec.get('rsi14')}, Deep15d={rec.get('deep_pred_15d_pct')}%",
                    "bear_case": "Protected by -8.0% swing stop-loss & position limits.",
                    "edge_exceeds_costs": True,
                    "final_decision": "TRADE",
                }
                self.trade_journal.insert(0, {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "market_mode": self.market_mode,
                    "symbol": sym,
                    "technical_score": swing_tech_score,
                    "ml_probability": real_ml_prob,
                    "event_headline": ev_swing.get("headline", "NO_CATALYST"),
                    "event_source": ev_swing.get("source", "swing_alpha_v3"),
                    "analysis": journal_analysis,
                    "ensemble": swing_consensus,
                    "boss_consensus": boss_res.get("fusion") if boss_res else None,
                    "microstructure": (boss_res.get("specialists") or {}).get("microstructure") if boss_res else None,
                    "execution_algo": order_res.get("execution_algo", "SINGLE_LIMIT"),
                    "final_decision": "TRADE",
                    "decision_price": exec_price,
                    "simulated_fill_price": order_res.get("fill_price", exec_price),
                })
                self.trade_journal = self.trade_journal[:50]

        if accepted_recs:
            record_swing_paper_tranche(
                recommendations=accepted_recs,
                as_of=str(scored.get("as_of") or datetime.now(timezone.utc).isoformat()),
                capital=equity,
            )

        return summary

    async def _run_intraday_cycle(
        self,
        broker,
        instruments: Dict[str, str],
        protected_swing_symbols: set[str],
    ) -> None:
        """Evaluate 30m intraday Phase-2A + Event Radar pipeline without touching protected CNC swing positions."""
        from core.config import get_settings
        from services.providers.upstox_market_data import compute_features
        from intelligence import strategy_v1, opportunity_ranker, exit_engine
        from intelligence.ml_filter import ml_filter
        from intelligence.event_radar import event_radar
        from intelligence.ai_debate import ai_debate_engine
        from intelligence.readiness import get_readiness_snapshot
        from intelligence.rss_ingester import ingest_public_news

        settings = get_settings()
        readiness = get_readiness_snapshot()
        now_utc = datetime.now(timezone.utc)

        if not _is_nse_intraday_open(now_utc):
            self.add_log("INFO", "[INTRADAY] Outside NSE session (09:15-15:15 IST) — skipping 30m scan.")
            return

        if not getattr(broker, "is_paper", False) and not readiness.get("intraday_oos_ready"):
            self.add_log("WARN", "[INTRADAY] Live intraday withheld — failed multi-fold OOS gate.")
            return

        try:
            await ingest_public_news()
        except Exception as e:
            self.add_log("WARN", f"  RSS Ingestion failed: {e}")

        processing_start_time = datetime.now(timezone.utc)
        sem = asyncio.Semaphore(6)

        async def fetch(sym):
            async with sem:
                try:
                    return await compute_features(sym, interval="30m")
                except Exception as e:
                    if "No candle data returned" in str(e):
                        return None
                    return None

        fetch_symbols = list(instruments.keys())
        if "NIFTY50" not in instruments:
            fetch_symbols.append("NIFTY50")
        raw_results = await asyncio.gather(*[fetch(s) for s in fetch_symbols])
        all_features = [r for r in raw_results if r is not None]
        if not all_features:
            self.add_log("WARN", "[INTRADAY] No 30m candles returned yet.")
            return

        valid_features = []
        for f in all_features:
            candle_ts = f.get("timestamp")
            if not candle_ts and self.kill_switches.get("STALE_DATA_KILL"):
                continue
            if candle_ts and candle_ts > processing_start_time.isoformat() and self.kill_switches.get("PIT_VIOLATION_KILL"):
                continue
            valid_features.append(f)

        nifty_feat = next((f for f in valid_features if str(f.get("symbol", "")).upper() == "NIFTY50"), None)
        equity_features = [f for f in valid_features if str(f.get("symbol", "")).upper() != "NIFTY50"]
        if not equity_features:
            self.add_log("WARN", "[INTRADAY] No valid equity 30m features available.")
            return

        v1_decisions = {feat["symbol"]: strategy_v1.evaluate(feat) for feat in equity_features}
        scored = [opportunity_ranker.score(f) for f in equity_features]
        ranked = opportunity_ranker.rank(scored)
        max_positions = min(2, max(1, int(self.manifest.get("strategy_parameters", {}).get("max_positions", 2))))

        best = opportunity_ranker.best_candidate(ranked, min_score=40.0)
        min_ml_floor = 0.40 if getattr(ml_filter, "training_mode", "standard") == "aggressive" else 0.45
        cal_thresh = max(min_ml_floor, float(getattr(ml_filter, "approval_threshold", 0.52)))
        if best is None and getattr(ml_filter, "is_loaded", False):
            ml_screened = []
            for f in equity_features:
                if f["close"] == f["open"] and f.get("vol_ratio", 1.0) <= 1.0:
                    continue
                for cdir in ("LONG", "SHORT"):
                    cand = {**f, "candidate_direction": cdir, "direction": cdir}
                    p = ml_filter.predict(cand)
                    if p >= cal_thresh:
                        ml_screened.append({**cand, "opportunity_score": round(p * 100, 1), "_ml_prob": p})
            if ml_screened:
                ml_screened.sort(key=lambda x: x["_ml_prob"], reverse=True)
                best = ml_screened[0]

        open_tokens = set(self._exit_plans.keys())
        if best and (instruments.get(best["symbol"], best["symbol"]) in open_tokens or best["symbol"].upper() in protected_swing_symbols):
            best = None
        if best and len(open_tokens) >= max_positions:
            best = None
        if self.consecutive_losses >= 3:
            self.add_log("ERROR", "CIRCUIT BREAKER: 3 consecutive intraday losses.")
            best = None
        if best and best["candidate_direction"] == "SHORT" and getattr(broker, "is_paper", False):
            best = None

        long_breadth = sum(1 for f in equity_features if f.get("ema9", 0) > f.get("ema21", 0)) / max(1, len(equity_features))
        nifty_uptrend = (
            float(nifty_feat.get("ema9", 0.0)) > float(nifty_feat.get("ema21", 0.0))
            if nifty_feat is not None
            else long_breadth >= 0.50
        )
        if best and best.get("candidate_direction") == "LONG" and (not nifty_uptrend or long_breadth < 0.45):
            self.add_log(
                "WARN",
                f"[INTRADAY NIFTY/BREADTH VETO] {best['symbol']} LONG vetoed "
                f"(nifty_uptrend={nifty_uptrend}, breadth={long_breadth:.1%}).",
            )
            best = None
        elif best and best.get("candidate_direction") == "SHORT" and (nifty_uptrend or long_breadth > 0.55):
            self.add_log(
                "WARN",
                f"[INTRADAY NIFTY/BREADTH VETO] {best['symbol']} SHORT vetoed "
                f"(nifty_uptrend={nifty_uptrend}, breadth={long_breadth:.1%}).",
            )
            best = None

        if best and best["candidate_direction"] in ("LONG", "SHORT") and len(open_tokens) < max_positions:
            prob = ml_filter.predict(best)
            ml_threshold = max(min_ml_floor, float(getattr(ml_filter, "approval_threshold", 0.52)))
            if prob >= ml_threshold:
                events = event_radar.fetch_recent_events(best["symbol"], include_simulated=False)
                macro_events = event_radar.fetch_recent_events("NIFTY50", include_simulated=False)
                macro_hl = macro_events[0].get("headline", "") if macro_events else ""
                ev_to_analyze = events[0] if events else {"headline": "NO_CATALYST", "symbol": best["symbol"], "event_type": "NONE", "source": "NONE"}
                analysis = ai_debate_engine.analyze_event(
                    ev_to_analyze,
                    {**best, "macro_headline": macro_hl, "ml_threshold": ml_threshold},
                    ml_probability=prob,
                    allow_llm_without_headline=("PYTEST_CURRENT_TEST" not in os.environ),
                )
                consensus = evaluate_ensemble_consensus(
                    technical_score=float(best.get("opportunity_score", 0.0)),
                    candidate_direction=best["candidate_direction"],
                    ml_probability=prob,
                    ml_threshold=ml_threshold,
                    debate_analysis=analysis,
                    macd_hist=best.get("macd_hist"),
                    bb_pct_b=best.get("bb_pct_b"),
                )
                processing_end_time = datetime.now(timezone.utc)
                decision_price = best.get("ltp", 0)
                simulated_fill_price = decision_price * (1.0005 if best["candidate_direction"] == "LONG" else 0.9995)

                # Phase 1 FeatureStore + Phase 4A Microstructure + Phase 4B BossAgent intraday cross-check
                intraday_boss: Dict[str, Any] = {}
                try:
                    from intelligence.boss_agent import fuse_specialist_signals
                    from intelligence.feature_store import live_feature_store
                    from intelligence.microstructure_agent import microstructure_agent

                    sym_i = best["symbol"]
                    if "PYTEST_CURRENT_TEST" not in os.environ:
                        live_feature_store.update({
                            "symbol": sym_i,
                            "timestamp": processing_end_time.isoformat(),
                            "ltp": float(decision_price or 0.0),
                            "volume": float(best.get("volume") or 0.0),
                        })
                    micro_feat_i = live_feature_store.get_feature_dict(sym_i) or best
                    seq_df_i = live_feature_store.get_features(sym_i)
                    micro_i = microstructure_agent.predict(micro_feat_i, sequence_df=seq_df_i if not seq_df_i.empty else None)
                    t_sign = 1.0 if best["candidate_direction"] == "LONG" else -1.0
                    opt_s = float((self._latest_market_regime or {}).get("options_score") or 0.0)
                    news_s = float(analysis.get("impact_score") or 0.0) * (1.0 if analysis.get("sentiment_label") == "POSITIVE" else (-1.0 if analysis.get("sentiment_label") == "NEGATIVE" else 0.0))
                    intraday_boss = {
                        "microstructure": micro_i,
                        "fusion": fuse_specialist_signals(
                            micro_score=float(micro_i.get("micro_score", 0.0)),
                            trend_score=t_sign * min(1.0, float(best.get("opportunity_score", 50.0)) / 100.0),
                            news_score=news_s,
                            options_score=opt_s,
                            execution_cost=0.15,
                            confidence=max(0.5, float(prob)),
                        ),
                    }
                except Exception:
                    intraday_boss = {}

                effective_decision = analysis["final_decision"] if consensus["approved"] else "NO_TRADE"
                if (
                    effective_decision != "NO_TRADE"
                    and intraday_boss
                    and best["candidate_direction"] == "LONG"
                    and intraday_boss["microstructure"].get("signal") == "SELL"
                    and float(intraday_boss["microstructure"].get("confidence", 0.0)) >= 0.56
                ):
                    effective_decision = "NO_TRADE"
                    self.add_log("WARN", f"[INTRADAY MICRO VETO] {best['symbol']} LONG vetoed by Microstructure SELL.")

                self.trade_journal.insert(0, {
                    "timestamp": processing_end_time.isoformat(),
                    "market_mode": self.market_mode,
                    "symbol": best["symbol"],
                    "technical_score": best.get("opportunity_score", 0),
                    "ml_probability": prob,
                    "boss_consensus": intraday_boss.get("fusion") if intraday_boss else None,
                    "microstructure": intraday_boss.get("microstructure") if intraday_boss else None,
                    "event_headline": ev_to_analyze.get("headline", "NO_CATALYST"),
                    "event_source": ev_to_analyze.get("source", "NONE"),
                    "analysis": analysis,
                    "ensemble": consensus,
                    "final_decision": effective_decision,
                    "v1_decision": v1_decisions.get(best["symbol"], {}).get("direction", "NO_TRADE"),
                    "phase1_decision": best["candidate_direction"],
                    "phase2_decision": "TRADE" if prob >= ml_threshold else "NO_TRADE",
                    "decision_price": decision_price,
                    "simulated_fill_price": simulated_fill_price,
                    "decision_to_fill_latency_ms": (processing_end_time - processing_start_time).total_seconds() * 1000,
                    "slippage": abs(simulated_fill_price - decision_price),
                })
                self.trade_journal = self.trade_journal[:50]

                if effective_decision != "NO_TRADE":
                    sym = best["symbol"]
                    try:
                        live_q = await get_live_quote(sym)
                        ltp = float(live_q.get("ltp") or best["ltp"])
                    except Exception:
                        ltp = float(best["ltp"])

                    direction = best["candidate_direction"]
                    token = instruments.get(sym, sym)
                    exit_plan = exit_engine.compute_exits(
                        entry_price=ltp,
                        atr14=best.get("atr14", 0.0),
                        direction=direction,
                        max_hold_minutes=exit_engine.MAX_HOLD_MINUTES,
                        ema_trend_aligned=(best.get("ema9", 0) > best.get("ema21", 0)) if direction == "LONG" else (best.get("ema9", 0) < best.get("ema21", 0)),
                    )
                    account = await broker.get_account()
                    buying_power = account.get("cash", 0)
                    total_equity = account.get("total_equity", buying_power)
                    sl_distance = abs(ltp - exit_plan["stop_loss"])
                    qty_risk = int((total_equity * 0.005) / sl_distance) if sl_distance > 0 else 0
                    max_qty = int(min(buying_power, total_equity * settings.max_position_size_pct / 100) / (ltp * 1.001)) if ltp > 0 else 0
                    qty = min(qty_risk, max_qty)
                    if qty > 0 and self._adaptive_size_multiplier < 1.0:
                        qty = max(1, int(qty * self._adaptive_size_multiplier))
                    if qty > 0:
                        current_positions = await broker.get_positions()
                        positions_map = {p.get("ticker", p.get("symbol")): p for p in current_positions}
                        trade_sector = SYMBOL_SECTORS.get(sym, "OTHER")
                        sector_notional = sum(
                            abs(float(p.get("quantity", 0)) * float(p.get("current_price", p.get("avg_price", 0))))
                            for p in current_positions
                            if SYMBOL_SECTORS.get(str(p.get("symbol", "")).upper(), "OTHER") == trade_sector
                        )
                        vix_val = (
                            float(self._latest_market_regime["india_vix"])
                            if self._latest_market_regime.get("india_vix") is not None
                            else None
                        )
                        risk_decision = self.risk_manager.evaluate_trade(
                            ticker=token,
                            direction="BUY" if direction == "LONG" else "SELL",
                            quantity=qty,
                            price=ltp,
                            portfolio_equity=total_equity,
                            portfolio_positions=positions_map,
                            portfolio_cash=buying_power,
                            portfolio_drawdown=account.get("drawdown_pct", 0.0),
                            sector=trade_sector,
                            sector_current_pct=(sector_notional / total_equity * 100.0) if total_equity > 0 else 0.0,
                            daily_realised_loss_pct=abs(self.daily_realised_loss) / total_equity * 100 if total_equity > 0 else 0,
                            price_age_seconds=0.0,
                            is_live=not getattr(broker, "is_paper", False),
                            current_atr=float(best.get("atr14") or 0.0) or None,
                            baseline_atr=float(best.get("baseline_atr") or 0.0) or None,
                            india_vix=vix_val,
                        )
                        if risk_decision.approved and int(risk_decision.approved_quantity) > 0:
                            resp = await broker.place_order(
                                ticker=token,
                                direction="BUY" if direction == "LONG" else "SELL",
                                quantity=int(risk_decision.approved_quantity),
                                order_type="MARKET",
                                price=ltp,
                                tag="intraday_phase2a",
                            )
                            if resp.get("status") in ("FILLED", "EXCHANGE_PENDING", "COMPLETE"):
                                self._exit_plans[token] = {**exit_plan, "regime": "trending"}
                                self._entry_times[token] = datetime.now(timezone.utc)
                                self._entry_contexts[sym] = {
                                    "ml_probability": prob,
                                    "features": best,
                                }
                                self.add_log("INFO", f"[INTRADAY BUY] {sym} x{risk_decision.approved_quantity} @ Rs.{ltp:.2f}")

        # Manage intraday exits ONLY for tracked intraday _exit_plans (never touch protected swing CNC holdings)
        positions = await broker.get_positions()
        for pos in positions:
            position_ticker = pos.get("ticker", pos.get("symbol", ""))
            sym = next((name for name, key in instruments.items() if key == position_ticker), pos.get("symbol", "")).upper()
            if sym in protected_swing_symbols:
                continue
            plan = self._exit_plans.get(position_ticker)
            if not plan or plan.get("pending"):
                continue

            qty = abs(pos.get("quantity", 0))
            if qty <= 0:
                continue
            current_price = pos.get("current_price", pos.get("ltp", 0.0))
            etime = self._entry_times.get(position_ticker)
            feats = next((f for f in all_features if f["symbol"] == sym), None)
            now_ist_clock = datetime.now(IST_ZONE).time()
            if now_ist_clock.hour > 15 or (now_ist_clock.hour == 15 and now_ist_clock.minute >= 15):
                decision = {"exit": True, "reason": "NSE_EOD_SQUAREOFF (15:15 IST)", "urgency": "SOFT"}
            else:
                decision = exit_engine.should_exit(
                    position=pos,
                    current_price=current_price,
                    exits=plan,
                    current_features=feats,
                    entry_time=etime,
                )
            if decision["exit"]:
                side = pos.get("side", "LONG")
                exit_dir = "BUY" if side == "SHORT" else "SELL"
                exit_resp = await broker.place_order(
                    ticker=position_ticker,
                    direction=exit_dir,
                    quantity=qty,
                    order_type="MARKET",
                    price=current_price,
                    tag="intraday_exit",
                )
                if exit_resp.get("status") == "FILLED":
                    realised_pnl = float(exit_resp.get("realized_pnl", 0.0))
                    self.daily_realised_loss += min(0.0, realised_pnl)
                    self.consecutive_losses = 0 if realised_pnl > 0 else self.consecutive_losses + 1
                    self._record_closed_trade_learning(
                        symbol=sym,
                        regime=str(plan.get("regime", "trending")),
                        realized_pnl=realised_pnl,
                        notional=float(exit_resp.get("notional") or current_price * qty),
                        commission=float(exit_resp.get("commission") or 0.0),
                        reason=str(decision["reason"]),
                        strategy="intraday_30m",
                        entry_price=float(pos.get("avg_price") or plan.get("entry_price") or 0.0),
                        exit_price=float(current_price),
                        entry_features=feats,
                    )
                    self._exit_plans.pop(position_ticker, None)
                    self._entry_times.pop(position_ticker, None)
                    self.add_log("INFO", f"[INTRADAY EXIT] Closed {sym} x{qty} | {decision['reason']} | PnL: Rs.{realised_pnl:.2f}")

    async def run_single_cycle(self, auto_strategy: AutoStrategyMode | None = None) -> Dict[str, Any]:
        """Run one deterministic autonomous AI cycle (MTM + Swing CNC AI + optional Intraday AI)."""
        from core.config import get_settings
        from services.providers.upstox_market_data import INSTRUMENT_KEYS

        if auto_strategy is not None:
            self.set_auto_strategy(auto_strategy)

        settings = get_settings()
        broker = await self._ensure_broker()
        instruments = dict(INSTRUMENT_KEYS)

        current_date = datetime.now(IST_ZONE).date()
        if self.trading_date != current_date:
            self.trading_date = current_date
            self.daily_realised_loss = 0.0
            self.consecutive_losses = 0
            self.risk_manager.reset_consecutive_losses()
            self.add_log("INFO", f"[DAY ROLLOVER] Trading date {current_date.isoformat()} initialized.")

        self.cycle_count += 1
        self.last_cycle_at = datetime.now(timezone.utc).isoformat()
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from intelligence.options_regime_agent import fetch_live_options_regime

                self._latest_market_regime = await asyncio.wait_for(
                    fetch_live_options_regime(),
                    timeout=5.0,
                )
            except Exception:
                pass
            now_mono = asyncio.get_running_loop().time()
            if (now_mono - self._last_news_sync) > 900.0:
                self._last_news_sync = now_mono
                try:
                    from intelligence.rss_ingester import ingest_public_news

                    await asyncio.wait_for(ingest_public_news(), timeout=8.0)
                except Exception:
                    pass
        now_utc_cycle = datetime.now(timezone.utc)
        if (
            self.auto_strategy != "swing_cnc"
            or _is_nse_swing_session_open(now_utc_cycle)
            or self.cycle_count <= 1
            or "PYTEST_CURRENT_TEST" in os.environ
        ):
            self.add_log("INFO", f"[CYCLE #{self.cycle_count}] Running {self.auto_strategy.upper()} AI evaluation...")

        live_quotes = await self._mark_positions_to_live(broker, instruments)
        swing_summary: Dict[str, Any] = {}
        if self.auto_strategy in ("swing_cnc", "hybrid"):
            swing_summary = await self._run_swing_cycle(broker, instruments, live_quotes)

        protected_swing = self.get_protected_swing_symbols()
        if self.auto_strategy in ("hybrid", "intraday"):
            await self._run_intraday_cycle(broker, instruments, protected_swing)

        account = await broker.get_account()
        equity = float(account.get("total_equity") or 1.0)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            rapid_tripped, rapid_drop = self.risk_manager.check_rapid_drawdown(equity)
            if rapid_tripped:
                self.add_log("ERROR", f"[KILL] Rapid 1m equity drop ({rapid_drop:.2f}%) exceeded limit. Emergency kill switch activated.")
                self.is_running = False
        if hasattr(settings, "max_daily_loss_pct") and (abs(self.daily_realised_loss) / max(1.0, equity) * 100.0) > settings.max_daily_loss_pct:
            self.add_log("ERROR", "[KILL] Daily loss limit exceeded. Halting autonomous engine.")
            self.is_running = False

        return {
            "cycle": self.cycle_count,
            "auto_strategy": self.auto_strategy,
            "timestamp": self.last_cycle_at,
            "quotes_refreshed": len(live_quotes),
            "protected_swing_symbols": sorted(protected_swing),
            "swing_summary": swing_summary,
            "account": account,
        }

    async def _trade_loop(self):
        try:
            while self.is_running:
                try:
                    await self.run_single_cycle()
                    if not self.is_running:
                        break
                    now_utc = datetime.now(timezone.utc)
                    in_session = (
                        _is_nse_swing_session_open(now_utc)
                        if self.auto_strategy == "swing_cnc"
                        else _is_nse_intraday_open(now_utc)
                    )
                    sleep_s = 15 if in_session else 60
                    await asyncio.sleep(sleep_s)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    import traceback

                    self.add_log("ERROR", f"Unexpected AI cycle error: {exc}")
                    self.add_log("ERROR", traceback.format_exc()[:260])
                    await asyncio.sleep(15)
        except asyncio.CancelledError:
            pass


engine = AITradingEngine()
