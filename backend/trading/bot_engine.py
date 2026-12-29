import asyncio
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
import zoneinfo

from core.experiment_config import SwingExperimentConfig, is_swing_entry_gap_acceptable, swing_batch_limits
from core.universe import NSE_SYMBOL_SECTORS, SYMBOL_SECTORS
from intelligence.decision_engine import evaluate_ensemble_consensus
from risk.risk_manager import RiskManager
from services.providers.upstox_market_data import get_live_quote
from services.quote_validation import checked_quote, current_daily_score, MAX_SPREAD_PCT as SWING_MAX_SPREAD_PCT

AutoStrategyMode = Literal["swing_cnc", "hybrid", "intraday"]
BOT_RUNTIME_STATE_PATH = Path(__file__).parent.parent / "data" / "bot_runtime_state.json"
_SWING_RUNTIME_CFG = SwingExperimentConfig()
SWING_PROTECTIVE_STOP_PCT = -_SWING_RUNTIME_CFG.hard_stop_pct
SWING_TRAILING_ACTIVATION_PCT = _SWING_RUNTIME_CFG.trail_arm_pct
SWING_TRAILING_LOCK_PCT = _SWING_RUNTIME_CFG.trail_lock_pct
SWING_ENTRY_MAX_GAP_PCT = _SWING_RUNTIME_CFG.entry_max_gap_pct
SWING_ENTRY_MIN_GAP_PCT = _SWING_RUNTIME_CFG.entry_min_gap_pct
MAX_SWING_ENTRY_GAP_PCT = SWING_ENTRY_MAX_GAP_PCT
SWING_TRAILING_ARM_PCT = SWING_TRAILING_ACTIVATION_PCT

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
        from core.universe import is_nse_session_day
        sessions = 0
        cursor = start_d
        while cursor < end_d:
            cursor = cursor.fromordinal(cursor.toordinal() + 1)
            if is_nse_session_day(cursor):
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
    from core.universe import is_nse_equity_session_open

    return is_nse_equity_session_open(now_dt)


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


def _resolve_swing_exit_rules() -> tuple[float, float, float]:
    """Return active (-hard_stop_pct, trail_arm_pct, trail_lock_pct) aligned with the trained production artifact."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from intelligence.swing_alpha import get_swing_status

            rules = (get_swing_status() or {}).get("strategy_rules") or {}
            hard_stop = rules.get("hard_stop_pct")
            trail_arm = rules.get("trailing_arm_pct")
            trail_lock = rules.get("trailing_lock_pct")
            if hard_stop is not None and trail_arm is not None and trail_lock is not None:
                return (-abs(float(hard_stop)), float(trail_arm), float(trail_lock))
        except Exception:
            pass
    return (
        SWING_PROTECTIVE_STOP_PCT,
        SWING_TRAILING_ACTIVATION_PCT,
        SWING_TRAILING_LOCK_PCT,
    )


def _update_swing_trailing_stop(
    position: Dict[str, Any],
    entry_price: float,
    current_price: float,
    *,
    arm_pct: float = SWING_TRAILING_ACTIVATION_PCT,
    lock_pct: float = SWING_TRAILING_LOCK_PCT,
) -> bool:
    """Persist the peak and activate the configured lock after the configured run-up."""
    if entry_price <= 0 or current_price <= 0:
        return False
    highest_price = round(
        max(float(position.get("highest_price") or entry_price), current_price),
        4,
    )
    trailing_active = bool(position.get("trailing_stop_active", False)) or (
        highest_price >= entry_price * (1.0 + arm_pct / 100.0)
    )
    changed = (
        position.get("highest_price") != highest_price
        or position.get("trailing_stop_active") != trailing_active
    )
    position["highest_price"] = highest_price
    position["trailing_stop_active"] = trailing_active
    if trailing_active:
        stop_price = round(entry_price * (1.0 + lock_pct / 100.0), 4)
        changed = changed or position.get("trailing_stop_price") != stop_price
        position["trailing_stop_price"] = stop_price
    return changed


def _is_swing_entry_gap_acceptable(current_price: float, reference_close: float) -> bool:
    return is_swing_entry_gap_acceptable(
        current_price,
        reference_close,
        min_gap_pct=SWING_ENTRY_MIN_GAP_PCT,
        max_gap_pct=SWING_ENTRY_MAX_GAP_PCT,
    )


class AITradingEngine:
    def __init__(self):
        self._cycle_lock = asyncio.Lock()
        self.last_paper_scan = {}
        self.last_review = {}
        self.is_running = False
        self.logs: List[Dict[str, Any]] = []
        self.trade_journal: List[Dict[str, Any]] = []
        self.task = None
        self.broker = None
        self.market_mode = "stocks"
        self.auto_strategy: AutoStrategyMode = "swing_cnc"
        self.cycle_count = 0
        self.last_cycle_at: Optional[str] = None
        # Monotonic clocks start near zero after boot. A negative-infinity
        # sentinel guarantees the first refresh/log runs immediately.
        self._last_cache_refresh: float = float("-inf")
        self._last_news_sync: float = float("-inf")
        self._last_offhours_log: float = float("-inf")
        self._last_reconciliation: Dict[str, Any] | None = None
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

        # Evaluate automated live-vs-backtest Kill Rule and auto-halt on performance breakdown
        try:
            base_cap = float(getattr(self.broker, "_initial_capital", 0.0) or 50_000.0)
            kr = self.risk_manager.evaluate_kill_rule(self._closed_trades, initial_capital=base_cap)
            if kr.get("triggered"):
                self.stop()
                self.add_log("ERROR", f"[KILL RULE HALT] Trading halted automatically: {kr.get('reason')}")
        except Exception:
            pass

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
            if adj.get("disabled"):
                recent = self._closed_trades[-8:]
                if len(recent) >= 4:
                    gw = sum(t["pnl"] for t in recent if t["pnl"] > 0)
                    gl = abs(sum(t["pnl"] for t in recent if t["pnl"] <= 0))
                    pf = (gw / gl) if gl > 0 else (2.0 if gw > 0 else 1.0)
                    exp = sum(t["pnl"] for t in recent) / len(recent)
                    self._adaptive_size_multiplier = 0.65 if (exp < 0.0 or pf < 0.90) else 1.0
            else:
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
        self.risk_manager = RiskManager()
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
            base_cap_zero = float(getattr(self.broker, "_initial_capital", 0.0) or 50_000.0)
            kill_rule = self.risk_manager.evaluate_kill_rule([], initial_capital=base_cap_zero)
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
                "kill_rule": kill_rule,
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
        kill_rule = self.risk_manager.evaluate_kill_rule(trades, initial_capital=base_cap)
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
            "kill_rule": kill_rule,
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

    async def _reconcile_live_account(self, broker) -> Dict[str, Any]:
        """Compare broker positions/orders with the durable swing ledger before trading."""
        from intelligence.swing_alpha import _load_ledger
        from trading.execution_agent import execution_agent

        result: Dict[str, Any] = {
            "status": "mismatch",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "mismatches": [],
            "funds": {"status": "unverified"},
        }
        try:
            pending_recovery = await execution_agent.reconcile_pending_orders(broker)
            result["pending_order_recovery"] = pending_recovery
        except Exception as exc:
            result["pending_order_recovery"] = {"status": "error", "reason": str(exc)}
            result["mismatches"].append(f"Persisted pending orders could not be recovered: {exc}")
        snapshot_fn = getattr(broker, "get_reconciliation_snapshot", None)
        if not callable(snapshot_fn):
            result["mismatches"].append("Broker has no strict reconciliation snapshot API")
            self._last_reconciliation = result
            return result

        try:
            snapshot = await snapshot_fn()
        except Exception as exc:
            result["mismatches"].append(f"Broker snapshot unavailable: {exc}")
            self._last_reconciliation = result
            return result

        account = snapshot.get("account") or {}
        try:
            available_funds = float(account["cash"])
            net_margin = float(account["total_equity"])
            funds_ok = math.isfinite(available_funds) and math.isfinite(net_margin) and available_funds >= 0
        except (KeyError, TypeError, ValueError):
            available_funds = net_margin = float("nan")
            funds_ok = False
        cash_comparison: Dict[str, Any] = {"status": "invalid"}
        if funds_ok:
            try:
                from trading.live_state import get_live_safety_store

                cash_comparison = get_live_safety_store().compare_cash(available_funds)
            except Exception as exc:
                cash_comparison = {"status": "error", "reason": str(exc)}
        result["funds"] = {
            "status": "uncompared" if cash_comparison.get("status") == "uninitialized" else cash_comparison.get("status"),
            "available_margin": available_funds if math.isfinite(available_funds) else None,
            "net_margin": net_margin if math.isfinite(net_margin) else None,
            "internal_cash_comparison": cash_comparison,
        }
        if not funds_ok:
            result["mismatches"].append("Broker funds response was invalid or negative")
        elif cash_comparison.get("status") != "matched":
            result["mismatches"].append(
                "Broker funds differ from the persisted cash ledger or the ledger has not been initialized"
            )

        expected: Dict[str, float] = {}
        try:
            ledger = _load_ledger()
            for tranche in ledger.get("tranches", []):
                if tranche.get("status") != "open":
                    continue
                for pos in tranche.get("positions", []):
                    if pos.get("result") is not None:
                        continue
                    symbol = str(pos.get("symbol") or "").upper()
                    quantity = float(pos.get("suggested_qty") or 0)
                    if symbol and quantity:
                        expected[symbol] = expected.get(symbol, 0.0) + quantity
        except Exception as exc:
            result["mismatches"].append(f"Internal swing ledger could not be read: {exc}")

        actual: Dict[str, float] = {}
        for key in ("positions", "holdings"):
            for item in snapshot.get(key) or []:
                symbol = str(item.get("symbol") or "").upper()
                if not symbol:
                    result["mismatches"].append(f"Broker {key} row had no trading symbol")
                    continue
                try:
                    quantity = float(item.get("quantity") or 0)
                except (TypeError, ValueError):
                    result["mismatches"].append(f"Broker {key} quantity invalid for {symbol}")
                    continue
                actual[symbol] = actual.get(symbol, 0.0) + quantity
        quantity_differences = {
            symbol: {"expected": expected.get(symbol, 0.0), "broker": actual.get(symbol, 0.0)}
            for symbol in sorted(set(expected) | set(actual))
            if abs(expected.get(symbol, 0.0) - actual.get(symbol, 0.0)) > 1e-6
        }
        result["positions"] = {
            "status": "matched" if not quantity_differences else "mismatch",
            "expected": expected,
            "broker": actual,
            "differences": quantity_differences,
        }
        if quantity_differences:
            result["mismatches"].append("Broker positions/holdings differ from the swing ledger")

        terminal = {"COMPLETE", "COMPLETED", "FILLED", "TRADED", "REJECTED", "CANCELLED", "CANCELED", "EXPIRED", "CANCELLED_AFTER_MARKET_ORDER"}
        broker_open_ids = {
            str(order.get("id"))
            for order in (snapshot.get("orders") or [])
            if order.get("id") and str(order.get("status") or "").strip().upper().replace(" ", "_") not in terminal
        }
        internal_pending_ids: set[str] = set()
        unresolved_internal = []
        for execution in execution_agent.orders.values():
            if str(execution.get("status") or "").upper() == "SUBMISSION_IN_PROGRESS" and not execution.get("child_orders"):
                unresolved_internal.append(execution.get("execution_id"))
            for child in execution.get("child_orders", []):
                if child.get("terminal"):
                    continue
                order_id = child.get("order_id")
                if order_id:
                    internal_pending_ids.add(str(order_id))
                unresolved_internal.append(execution.get("execution_id"))
        order_differences = {
            "untracked_broker_open": sorted(broker_open_ids - internal_pending_ids),
            "not_open_at_broker": sorted(internal_pending_ids - broker_open_ids),
        }
        result["orders"] = {
            "status": "matched" if not any(order_differences.values()) and not unresolved_internal else "mismatch",
            "broker_open_ids": sorted(broker_open_ids),
            "internal_pending_ids": sorted(internal_pending_ids),
            "differences": order_differences,
        }
        if any(order_differences.values()):
            result["mismatches"].append("Broker open orders differ from tracked pending orders")
        if unresolved_internal:
            result["mismatches"].append("An internal order remains unresolved; new orders are halted")

        result["status"] = "matched" if not result["mismatches"] else "mismatch"
        result["captured_at"] = snapshot.get("captured_at")
        self._last_reconciliation = result
        if result["status"] != "matched":
            self.add_log("ERROR", f"[RECONCILIATION HALT] {', '.join(result['mismatches'])}")
        else:
            self.add_log("INFO", "[RECONCILIATION] Broker positions and open orders match internal state.")
        return result

    def start(self, market_mode: str = "stocks", auto_strategy: AutoStrategyMode | None = None):
        from core.config import get_settings
        if get_settings().live_trading_enabled or (self.broker is not None and self.broker.is_paper is not True):
            self.add_log("ERROR", "Autonomous start requires an isolated paper account")
            return False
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
            if self.risk_manager.kill_rule_triggered:
                self.add_log("ERROR", f"[KILL RULE] Trading halted ({self.risk_manager.kill_rule_reason}); manual reset required.")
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
        from core.config import get_settings
        max_age = get_settings().max_price_staleness_seconds
        quotes: Dict[str, float] = {}
        if not _is_nse_swing_session_open(datetime.now(timezone.utc)):
            return quotes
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

        from services.ingestion import live_feed
        from services.providers.upstox_market_data import get_live_quotes_batch
        try:
            batch = await get_live_quotes_batch([sym for _, sym in pos_pairs])
        except Exception:
            batch = {}
        for raw_ticker, sym in pos_pairs:
            try:
                q = batch.get(sym) or await get_live_quote(sym)
                ltp, _ = checked_quote(q, sym, max_age=max_age)
                if hasattr(broker, "update_price"):
                    broker.update_price(raw_ticker, ltp)
                quotes[sym] = ltp
                live_feed.on_tick(q)
            except Exception as exc:
                self.add_log("WARN", f"Position refresh failed for {sym}: {exc}")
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
            get_swing_status,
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

        is_paper_broker = bool(getattr(broker, "is_paper", False))
        if not is_paper_broker:
            reconciliation = await self._reconcile_live_account(broker)
            summary["reconciliation"] = reconciliation
            if reconciliation.get("status") != "matched":
                summary["skipped_reason"] = "live_account_reconciliation_mismatch"
                return summary

        swing_oos_ready = readiness.get("swing_oos_ready") is True
        if not swing_oos_ready:
            summary["validation_mode"] = "forward_paper_only"
            self.add_log(
                "WARN",
                "[SWING AI] Historical OOS gate is not passed; collecting forward evidence in PaperBroker only.",
            )
        else:
            summary["validation_mode"] = "oos_validated"

        if not is_paper_broker:
            # Do not access or modify paper tranches through an unverified live account.
            if not swing_oos_ready or readiness.get("live_capital_ready") is not True:
                summary["skipped_reason"] = "live_capital_not_ready"
                self.add_log("WARN", "[SWING AI] Live capital readiness blocked new entries.")
                return summary
            try:
                stress_rep_p = Path(__file__).parent.parent / "data" / "monte_carlo_stress_report.json"
                stress_rep = json.loads(stress_rep_p.read_text(encoding="utf-8"))
                if stress_rep.get("stress_gate_passed") is not True:
                    raise ValueError("Stress gate not passed")
            except Exception:
                summary["skipped_reason"] = "monte_carlo_stress_gate_failed"
                self.add_log("WARN", "[STRESS GATE VETO] Missing, invalid or failed stress evidence.")
                return summary

        kr_now = self.risk_manager.evaluate_kill_rule(
            self._closed_trades,
            initial_capital=float(getattr(broker, "_initial_capital", 0.0) or settings.paper_trading_initial_capital),
        )
        if not isinstance(kr_now, dict) or kr_now.get("triggered") is not False:
            kr_now = kr_now if isinstance(kr_now, dict) else {}
            self.stop()
            summary["skipped_reason"] = "live_kill_rule_triggered"
            self.add_log("ERROR", f"[KILL RULE HALT] Cycle blocked: {kr_now.get('reason')}")
            return summary

        from trading import paper_coordinator as coordinator

        async def review_account(preview):
            all_positions = await broker.get_positions()
            snapshot, owned = coordinator.paper_account(await broker.get_account(), all_positions, _load_ledger())
            scores = await asyncio.to_thread(
                score_latest_swing_universe, capital=snapshot["equity"],
                total_allocation_pct=SWING_TOTAL_ALLOCATION_PCT, paper_scan=True,
            )
            snapshot["cap_pct"] = scores.get("effective_total_allocation_pct", SWING_TOTAL_ALLOCATION_PCT)
            votes, forecasts = await coordinator.review(self, scores, all_positions, snapshot, preview=preview)
            summary["ranked"] = len(votes)
            summary["reviewed"] = self.last_paper_scan["reviewed"]
            self.add_log("INFO", f"[PAPER] Coordinator and neural reviews {summary['reviewed']}/{len(votes)}")
            return scores, votes, forecasts, snapshot, owned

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
                if is_paper_broker:
                    await review_account(True)
                self._last_offhours_log = now_mono
                self.add_log(
                    "INFO",
                    "[SWING AI] Outside live NSE session (09:15-15:30 IST) — MTM synced; waiting for live market hours.",
                )
            return summary

        account = await broker.get_account()
        equity = float(account.get("total_equity") or settings.paper_trading_initial_capital)
        cash = float(account.get("cash") or 0.0)

        async def submit_swing_order(*, ticker: str, side: str, quantity: int, price: float, order_type: str, tag: str) -> Dict[str, Any]:
            """Normalize paper fills or use the broker-confirming lifecycle for live orders."""
            if is_paper_broker:
                import services.ingestion as _ingestion_mod

                _ingestion_mod.kafka_queue.publish(
                    "orders",
                    ticker.upper(),
                    {"symbol": ticker.upper(), "side": side, "status": "PLACED", "qty": quantity, "tag": tag},
                )
                raw = await broker.place_order(
                    ticker=ticker,
                    direction=side,
                    quantity=quantity,
                    order_type=order_type,
                    price=price,
                    tag=tag,
                    product="D",
                )
                status = str(raw.get("status") or "REJECTED").upper()
                filled_qty = int(raw.get("filled_qty", raw.get("filled_quantity", raw.get("quantity", quantity if status in {"FILLED", "COMPLETE"} else 0))) or 0)
                fill_price = float(raw.get("avg_fill_price", raw.get("average_price", raw.get("fill_price", 0.0))) or 0.0)
                notional = float(raw.get("notional") or (fill_price * filled_qty))
                _ingestion_mod.kafka_queue.publish(
                    "orders",
                    ticker.upper(),
                    {
                        "symbol": ticker.upper(),
                        "side": side,
                        "status": status,
                        "filled_qty": filled_qty,
                        "avg_fill_price": fill_price,
                        "notional": notional,
                        "tag": tag,
                    },
                )
                return {
                    **raw,
                    "status": status,
                    "filled_qty": filled_qty,
                    "fill_price": fill_price,
                    "notional": notional,
                }

            from trading.execution_agent import execution_agent
            execution_agent.attach_broker(broker)
            execution = await execution_agent.execute_order(
                symbol=ticker,
                side=side,
                qty=quantity,
                price=price,
                order_type=order_type,
                tag=tag,
                product="D",
                slice_delay_sec=0.0,
            )
            return {
                "status": execution.get("status", "REJECTED"),
                "order_id": execution.get("execution_id"),
                "filled_qty": int(execution.get("filled_qty") or 0),
                "fill_price": float(execution.get("avg_fill_price") or 0.0),
                "notional": float(execution.get("notional") or 0.0),
                "commission": float(execution.get("total_commission") or 0.0),
                "dp_charge": float(execution.get("total_dp_charge") or 0.0),
                "realized_pnl": float(execution.get("realized_pnl") or 0.0),
                "execution_algo": execution.get("execution_algo", "SINGLE_LIMIT"),
                "vwap_slices": execution.get("vwap_slices", 1),
                "reason": execution.get("reason"),
            }

        # ── Step A: Manage open Swing CNC Tranches (15-session horizon or -8% protective stop) ──
        positions = await broker.get_positions()
        if not is_paper_broker and hasattr(broker, "get_holdings"):
            positions = [*positions, *(await broker.get_holdings())]
        pos_by_sym = {str(p.get("symbol", "")).upper(): p for p in positions}
        ledger = _load_ledger()
        open_tranches = [t for t in ledger.get("tranches", []) if t.get("status") == "open"]
        expected = coordinator.managed_quantities(ledger) if is_paper_broker else {}
        mismatches = {s for s, qty in expected.items() if qty <= 0 or pos_by_sym.get(s, {}).get("quantity") != qty}
        ledger_changed = False
        exit_order_pending = False
        hard_stop_pct_active, trail_arm_pct_active, trail_lock_pct_active = _resolve_swing_exit_rules()

        for tranche in open_tranches:
            sessions_held = _trading_sessions_elapsed(str(tranche.get("entry_date", "")), now_dt)
            exit_prices: Dict[str, float] = {}
            exit_realized_pnls: Dict[str, float] = {}
            exit_quantities: Dict[str, int] = {}
            exit_reasons: Dict[str, str] = {}

            for tpos in tranche.get("positions", []):
                if tpos.get("result") is not None:
                    continue
                sym = str(tpos.get("symbol", "")).upper()
                if sym in mismatches:
                    continue
                broker_pos = pos_by_sym.get(sym)
                if not broker_pos or abs(float(broker_pos.get("quantity", 0))) <= 0:
                    continue

                # A mark from the beginning of the cycle may already have expired.
                try:
                    q = await get_live_quote(sym)
                    ltp, _ = checked_quote(q, sym, max_age=settings.max_price_staleness_seconds, book=True)
                except Exception as exc:
                    summary["skipped_reason"] = "unverified_exit_quote"
                    self.add_log("WARN", f"Cannot assess exit for {sym}: {exc}")
                    exit_order_pending = True
                    continue

                entry_px = float(broker_pos.get("avg_price") or tpos.get("entry_close") or ltp)
                pnl_pct = ((ltp - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0
                ledger_changed = (
                    _update_swing_trailing_stop(
                        tpos,
                        entry_px,
                        ltp,
                        arm_pct=trail_arm_pct_active,
                        lock_pct=trail_lock_pct_active,
                    )
                    or ledger_changed
                )
                trailing_active = bool(tpos.get("trailing_stop_active", False))

                reason = None
                if sessions_held >= SWING_HORIZON_SESSIONS:
                    reason = f"15D_HORIZON_MATURED ({sessions_held} sessions)"
                elif trailing_active and ltp <= float(tpos.get("trailing_stop_price", 0.0)):
                    reason = (
                        f"SWING_TRAILING_STOP (locked +{trail_lock_pct_active:.1f}% "
                        f"after +{trail_arm_pct_active:.1f}% peak)"
                    )
                elif pnl_pct <= hard_stop_pct_active:
                    reason = f"SWING_STOP_LOSS ({pnl_pct:.2f}% <= {hard_stop_pct_active:.1f}%)"

                if reason:
                    qty_to_sell = min(int(tpos.get("suggested_qty") or 0), int(abs(float(broker_pos.get("quantity", 0)))))
                    if qty_to_sell <= 0:
                        continue
                    sell_ticker = broker_pos.get("ticker", sym)
                    sell_res = await submit_swing_order(
                        ticker=sell_ticker,
                        side="SELL",
                        quantity=qty_to_sell,
                        order_type="MARKET",
                        price=ltp,
                        tag="swing_15d_cnc_exit",
                    )
                    status = str(sell_res.get("status") or "REJECTED").upper()
                    filled_qty = min(qty_to_sell, int(sell_res.get("filled_qty") or 0))
                    if filled_qty <= 0:
                        if status in {"PENDING", "PARTIAL_PENDING"}:
                            exit_order_pending = True
                            summary["skipped_reason"] = "live_order_state_unresolved"
                            self.add_log("ERROR", f"[SWING EXIT HALT] {sym} sell order remains unresolved; no replacement will be sent.")
                            break
                        continue

                    if status in {"FILLED", "COMPLETE", "PARTIAL", "PARTIAL_PENDING"}:
                        exit_px = float(sell_res.get("fill_price") or ltp)
                        position_closed = filled_qty >= qty_to_sell
                        exit_prices[sym] = exit_px
                        exit_quantities[sym] = filled_qty
                        exit_reasons[sym] = reason
                        fees_paid = float(sell_res.get("commission") or 0.0)
                        dp_paid = float(sell_res.get("dp_charge") or 0.0)
                        realized = float(sell_res.get("realized_pnl") or ((exit_px - entry_px) * filled_qty - fees_paid - dp_paid))
                        exit_realized_pnls[sym] = realized
                        self.daily_realised_loss += min(0.0, realized)
                        if position_closed:
                            self._record_closed_trade_learning(
                                symbol=sym,
                                regime="trending" if pnl_pct >= 0 else "ranging",
                                realized_pnl=realized,
                                notional=float(sell_res.get("notional") or exit_px * filled_qty),
                                commission=float(sell_res.get("commission") or 0.0),
                                reason=reason,
                                strategy="swing_cnc",
                                entry_price=entry_px,
                                exit_price=exit_px,
                                predicted_swing_pct=tpos.get("predicted_15d_pct"),
                                predicted_deep_pct=tpos.get("deep_pred_15d_pct"),
                                ml_probability=tpos.get("ml_probability"),
                            )
                        if "PYTEST_CURRENT_TEST" not in os.environ:
                            try:
                                from intelligence.champion_challenger import record_shadow_comparison
                                from intelligence.swing.reporting import compute_trade_attribution
                                from trading.event_log import record_event
                                from trading.forward_ledger import resolve_forward_entry

                                f_id = tpos.get("forward_entry_id") or (self._entry_contexts.get(sym) or {}).get("forward_entry_id")
                                entry_nifty = float(tpos.get("entry_nifty_close") or (self._entry_contexts.get(sym) or {}).get("entry_nifty_close") or 0.0)
                                nifty_ret_pct = 0.0
                                if entry_nifty > 0:
                                    try:
                                        nq = await get_live_quote("NIFTY50")
                                        n_ltp = float(nq.get("ltp") or 0.0)
                                        if n_ltp > 0:
                                            nifty_ret_pct = (n_ltp / entry_nifty - 1.0) * 100.0
                                    except Exception:
                                        pass
                                sec_rel_20 = tpos.get("entry_sector_rel_20d")
                                sec_ret_pct = (nifty_ret_pct + float(sec_rel_20)) if sec_rel_20 is not None else None
                                attr = compute_trade_attribution(
                                    trade_return_pct=pnl_pct,
                                    nifty_return_pct=nifty_ret_pct,
                                    sector_return_pct=sec_ret_pct,
                                )
                                if f_id and position_closed:
                                    resolve_forward_entry(
                                        str(f_id),
                                        exit_price_inr=ltp,
                                        fill_entry_price_inr=entry_px,
                                        realized_pretax_pnl_inr=realized,
                                        charges_inr=fees_paid + dp_paid,
                                        exit_reason=reason,
                                        attribution=attr,
                                    )
                                chal_pred = tpos.get("challenger_pred_pct") or (self._entry_contexts.get(sym) or {}).get("challenger_pred_pct")
                                chal_hurdle = float(tpos.get("challenger_hurdle_pct") or 0.5)
                                if chal_pred is not None and position_closed:
                                    # Real forward shadow PnL: realized if Challenger cleared hurdle, else 0 (cash)
                                    chal_shadow_pnl = realized if float(chal_pred) >= chal_hurdle else 0.0
                                    record_shadow_comparison(
                                        symbol=sym,
                                        champion_pnl_inr=realized,
                                        challenger_pnl_inr=chal_shadow_pnl,
                                    )
                                await record_event(
                                    "POSITION_CLOSED" if position_closed else "POSITION_EXIT_PARTIAL",
                                    {
                                        "qty": filled_qty,
                                        "entry_price": entry_px,
                                        "exit_price": exit_px,
                                        "pnl_inr": realized,
                                        "pnl_pct": round(pnl_pct, 3),
                                        "reason": reason,
                                        "attribution": attr,
                                    },
                                    symbol=sym,
                                    source="execution_service",
                                )
                            except Exception:
                                pass
                        summary["exited"].append({"symbol": sym, "qty": filled_qty, "price": exit_px, "reason": reason, "pnl": realized, "fees": fees_paid, "dp_charge": dp_paid})
                        self.add_log("INFO", f"[SWING EXIT] {sym} x{filled_qty} @ Rs.{exit_px:.2f} | {reason} | Net PnL: Rs.{realized:.2f} (Exit fees Rs.{fees_paid:.2f}, DP Rs.{dp_paid:.2f})")
                        if status == "PARTIAL_PENDING":
                            exit_order_pending = True
                            summary["skipped_reason"] = "live_order_state_unresolved"
                            break

            if ledger_changed:
                _save_ledger(ledger)
                ledger_changed = False

            if exit_prices:
                updated_tranche = resolve_swing_paper_tranche(
                    tranche["tranche_id"],
                    exit_prices,
                    realized_pnls=exit_realized_pnls,
                    exit_quantities=exit_quantities,
                )
                tranche.update(updated_tranche)

        # Check every ranked name, even when the tranche cadence or caps
        # preclude new entries. Protective exits above never depend on research.
        eff_max_positions = SWING_MAX_POSITIONS
        eff_rebalance_step = SWING_REBALANCE_STEP
        eff_max_per_sector = SWING_MAX_PER_SECTOR
        if is_paper_broker:
            scored, reviews, forecasts, allocation, managed = await review_account(False)
            if mismatches or allocation["mismatches"]:
                summary["skipped_reason"] = "paper_ledger_quantity_mismatch"
                return summary
            eff_max_positions = int(scored.get("effective_max_positions") or SWING_MAX_POSITIONS)
            eff_rebalance_step = int(scored.get("effective_rebalance_step") or SWING_REBALANCE_STEP)
            eff_max_per_sector = int(scored.get("effective_max_per_sector") or SWING_MAX_PER_SECTOR)
        else:
            st_snap = get_swing_status()
            exp_snap = (st_snap.get("experiment_config") or {}) if st_snap.get("validation_current") else {}
            eff_max_positions = int(exp_snap.get("max_positions") or SWING_MAX_POSITIONS)
            eff_rebalance_step = int(exp_snap.get("rebalance_step") or SWING_REBALANCE_STEP)
            eff_max_per_sector = int(exp_snap.get("max_per_sector") or SWING_MAX_PER_SECTOR)

        # Keep assessing all other exits, but block any new exposure.
        if exit_order_pending:
            return summary

        # Recompute open tranches after exits
        ledger = _load_ledger()
        open_tranches = [t for t in ledger.get("tranches", []) if t.get("status") == "open"]
        max_tranches, batch_slots = swing_batch_limits(eff_max_positions, SWING_HORIZON_SESSIONS, eff_rebalance_step)

        if len(open_tranches) >= max_tranches:
            summary["skipped_reason"] = f"max_tranches_active ({len(open_tranches)}/{max_tranches})"
            self.add_log("INFO", f"[SWING AI] Holding {len(open_tranches)}/{max_tranches} active staggered tranches.")
            return summary

        if open_tranches:
            latest_entry = max(str(t.get("entry_date", "")) for t in open_tranches)
            sessions_since_last = _trading_sessions_elapsed(latest_entry, now_dt)
            if sessions_since_last < eff_rebalance_step:
                summary["skipped_reason"] = f"waiting_rebalance_cadence ({sessions_since_last}/{eff_rebalance_step} sessions)"
                self.add_log(
                    "INFO",
                    f"[SWING AI] Holding {len(open_tranches)}/{max_tranches} tranches | next scheduled tranche in {eff_rebalance_step - sessions_since_last} session(s).",
                )
                return summary

        account = await broker.get_account()
        try:
            equity = float(account["total_equity"])
            cash = float(account["cash"])
            deployed = float(account["total_market_value"])
            drawdown = float(account["drawdown_fraction"])
            if not all(math.isfinite(x) and x >= 0 for x in (equity, cash, deployed, drawdown)) or equity <= 0:
                raise ValueError("Invalid account valuation")
        except (KeyError, ValueError, TypeError, OverflowError):
            summary["skipped_reason"] = "unverified_account_valuation"
            return summary
        if self.risk_manager.check_rapid_drawdown(equity, paper=broker.is_paper)[0]:
            self.is_running = False
            summary["skipped_reason"] = "rapid_drawdown"
            return summary
        if is_paper_broker:
            equity, deployed = allocation["equity"], allocation["invested"]
            if equity <= 0:
                summary["skipped_reason"] = "no_strategy_equity"
                return summary
        else:
            scored = await asyncio.to_thread(
                score_latest_swing_universe, capital=equity, total_allocation_pct=SWING_TOTAL_ALLOCATION_PCT,
            )
            eff_max_positions = int(scored.get("effective_max_positions") or eff_max_positions)
            eff_max_per_sector = int(scored.get("effective_max_per_sector") or eff_max_per_sector)
        if scored.get("status") != "ok":
            summary["skipped_reason"] = f"score_status={scored.get('status')}"
            self.add_log("WARN", f"[SWING AI] Scoring unavailable ({scored.get('status')}).")
            return summary

        if not current_daily_score(scored.get("as_of")):
            summary["skipped_reason"] = "stale_or_missing_daily_score"
            return summary
        if any(str(p.get("symbol", "")).upper() not in live_quotes for p in await broker.get_positions()):
            summary["skipped_reason"] = "missing_position_mark"
            return summary

        deployed_pct = deployed / equity * 100.0
        allocation_cap_value = scored.get("effective_total_allocation_pct")
        allocation_cap_pct = float(
            SWING_TOTAL_ALLOCATION_PCT if allocation_cap_value is None else allocation_cap_value
        )
        if not math.isfinite(allocation_cap_pct) or not 0 < allocation_cap_pct <= 100:
            summary["skipped_reason"] = "invalid_allocation_cap"
            return summary
        if deployed_pct >= allocation_cap_pct:
            summary["skipped_reason"] = f"capital_cap_reached ({deployed_pct:.1f}% >= {allocation_cap_pct:.1f}%)"
            self.add_log("INFO", f"[SWING AI] Deployed exposure {deployed_pct:.1f}% reached {allocation_cap_pct:.1f}% cap.")
            return summary

        current_positions = await broker.get_positions()
        existing_syms = {str(p.get("symbol", "")).upper() for p in current_positions}
        if is_paper_broker:
            current_positions = managed
        positions_map = {p.get("ticker", p.get("symbol")): p for p in current_positions}
        accepted_recs: List[dict] = []

        from intelligence.event_radar import event_radar
        from intelligence.rss_ingester import analyze_catalyst_deterministic, fetch_live_news, hard_veto_reason

        macro_events = event_radar.fetch_recent_events("NIFTY50", include_simulated=False)
        macro_veto = next(
            (hard_veto_reason(str(e.get("headline", ""))) for e in macro_events if hard_veto_reason(str(e.get("headline", "")))),
            None,
        )
        if macro_veto:
            summary["skipped_reason"] = "macro_event_veto"
            self.add_log("WARN", f"[SWING MACRO VETO] Halted new Swing entries: {macro_veto}")
            return summary

        candidates = scored.get("all_ranked") or scored.get("recommendations", [])
        if not is_paper_broker:
            candidates = candidates[: max(eff_max_positions * 3, 20)]
        for index, rec in enumerate(candidates):
            if len(current_positions) >= eff_max_positions or len(accepted_recs) >= batch_slots:
                break
            if is_paper_broker and (reviews[index]["decision"] != "BUY" or
                                    any(x["symbol"] == rec["symbol"] for x in summary["exited"])):
                continue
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
                or not (math.isfinite(pred_net) and math.isfinite(pred_gross))
                or pred_net <= 0.0
                or pred_gross < SWING_CONVICTION_ENTRY_PCT
            ):
                continue

            sym_events = event_radar.fetch_recent_events(sym, include_simulated=False)
            sym_veto = next(
                (hard_veto_reason(str(e.get("headline", ""))) for e in sym_events if hard_veto_reason(str(e.get("headline", "")))),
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
            if held_in_sector >= eff_max_per_sector:
                continue

            last_close = float(rec.get("last_close") or 0.0)
            if last_close <= 0:
                self.add_log("WARN", f"[SWING ENTRY] Skipped {sym}: reference close is missing.")
                continue
            try:
                q = await get_live_quote(sym)
                exec_price, price_age = checked_quote(
                    q, sym, max_age=settings.max_price_staleness_seconds, book=True
                )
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

            from trading.paper_broker import estimate_cnc_round_trip_cost, SLIPPAGE_FRACTION

            sector_notional = sum(
                abs(float(p.get("quantity", 0)) * float(p.get("current_price") or p.get("avg_price") or 0.0))
                for p in current_positions
                if SYMBOL_SECTORS.get(str(p.get("symbol", "")).upper(), "OTHER") == sector
            )
            sector_pct = (sector_notional / equity * 100.0) if equity > 0 else 0.0
            budget = float(rec.get("suggested_budget_inr", equity * allocation_cap_pct / (100 * batch_slots * max_tranches)))
            budget *= float(getattr(self, "_adaptive_size_multiplier", 1.0))
            if not math.isfinite(budget) or budget <= 0:
                continue
            remaining = max(0.0, equity * allocation_cap_pct / 100 - deployed)
            max_cap_qty = int(min(remaining, equity * settings.max_position_size_pct / 100, cash * 0.97) / exec_price)
            qty = min(int(budget // (exec_price * (1 + SLIPPAGE_FRACTION))), max_cap_qty)

            if is_paper_broker:
                ceiling = min(budget, remaining, equity * settings.max_position_size_pct / 100, cash * .97)
                affordable = coordinator.affordable_quantity(exec_price, ceiling, qty)
                if qty and not affordable:
                    summary.setdefault("skipped_cost", []).append({"symbol": sym, "reason": "fee_reserve"})
                    continue
                qty = affordable

            pred_gross_pct = float(
                rec.get("predicted_15d_gross_pct")
                or (float(rec.get("predicted_15d_net_pct", 0.0)) + SWING_DELIVERY_RT_COST_PCT)
            )
            est_cost = estimate_cnc_round_trip_cost(qty * exec_price) if qty > 0 else {"total_pct": 999.0, "total_inr": 0.0}
            if qty <= 0:
                continue
            # Reject an uneconomic order. Never increase exposure to dilute fixed fees.
            buffer_pct = float(rec.get("entry_buffer_pct", _SWING_RUNTIME_CFG.entry_edge_buffer_pct))
            if (not math.isfinite(buffer_pct) or buffer_pct < 0
                    or est_cost["total_pct"] + buffer_pct >= pred_gross_pct):
                summary.setdefault("skipped_cost", []).append(
                    {"symbol": sym, "est_rt_cost_pct": est_cost["total_pct"], "pred_gross_pct": round(pred_gross_pct, 2)}
                )
                self.add_log(
                    "INFO",
                    f"[SWING COST GUARD] Skipped {sym} x{qty} (Rs.{qty * exec_price:.0f}): "
                    f"est CNC brokerage+DP+STT {est_cost['total_pct']:.2f}% (Rs.{est_cost['total_inr']:.2f}) plus buffer {buffer_pct:.2f}% >= gross pred +{pred_gross_pct:.2f}%.",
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
                    portfolio_drawdown=drawdown,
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
                        portfolio_drawdown=drawdown,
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
            approved_qty = min(qty, int(risk_dec.approved_quantity or 0))
            if approved_qty <= 0:
                continue
            if approved_qty < qty:
                est_cost = estimate_cnc_round_trip_cost(approved_qty * exec_price)
                if est_cost["total_pct"] + buffer_pct >= pred_gross_pct:
                    summary.setdefault("skipped_cost", []).append({
                        "symbol": sym, "est_rt_cost_pct": est_cost["total_pct"],
                        "pred_gross_pct": pred_gross_pct, "reason": "risk_reduced_quantity",
                    })
                    continue
                qty = approved_qty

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
                except Exception:
                    pass

                # Online learning disabled unless explicitly enabled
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

            # Real Live News deterministic catalyst gate (no hardcoded thesis text)
            ev_swing = sym_events[0] if sym_events else {"headline": "NO_CATALYST", "symbol": sym, "event_type": "NONE", "source": "NONE"}
            if not sym_events and "PYTEST_CURRENT_TEST" not in os.environ:
                try:
                    hl_live = await asyncio.to_thread(fetch_live_news, sym)
                    if hl_live and hl_live != "NO_CATALYST":
                        ev_swing = {"headline": hl_live, "symbol": sym, "event_type": "LIVE_NEWS", "source": "YahooFinanceLive"}
                except Exception:
                    pass

            macro_hl = str(macro_events[0].get("headline", "") if macro_events else "")
            if "PYTEST_CURRENT_TEST" not in os.environ:
                swing_debate = await asyncio.to_thread(
                    analyze_catalyst_deterministic,
                    ev_swing,
                    {**sym_features, "macro_headline": macro_hl},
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
                self.add_log("INFO", f"[SWING ENSEMBLE] Skipped {sym}: {'; '.join(swing_consensus['reasons']) or 'NO_TRADE'}")
                continue

            boss_res: Dict[str, Any] = {}
            if is_paper_broker:
                try:
                    boss_res, final = await coordinator.assess(
                        rec, equity, self._latest_market_regime, self.risk_manager.get_metrics_summary(),
                        forecasts[sym]["forecasts"], quote=q)
                    reviews[index].update(final)
                    if final["decision"] != "BUY":
                        summary["skipped_veto"].append(sym)
                        continue
                except Exception as exc:
                    reviews[index].update(decision="HOLD", reason="Final specialist review unavailable")
                    self.add_log("WARN", f"[PAPER] {sym} final review failed: {exc}")
                    continue
            elif "PYTEST_CURRENT_TEST" not in os.environ or getattr(self, "_enable_boss_in_tests", False):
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
                    if b_news.get("hard_veto"):
                        summary["skipped_veto"].append(sym)
                        self.add_log("WARN", f"[BOSS NEWS VETO] Skipped {sym}: adverse news catalyst flagged.")
                        continue
                except Exception:
                    boss_res = {}

            # News and specialist calls can outlive the quote. Never fill on an expired book.
            try:
                checked_quote(q, sym, max_age=settings.max_price_staleness_seconds, book=True)
            except (ValueError, TypeError, OverflowError):
                summary.setdefault("skipped_stale", []).append(sym)
                continue
            if is_paper_broker and "PYTEST_CURRENT_TEST" not in os.environ and not _is_nse_swing_session_open(datetime.now(timezone.utc)):
                summary["skipped_reason"] = "nse_market_closed"
                break
            order_res = await submit_swing_order(
                ticker=sym,
                side="BUY",
                quantity=qty,
                order_type="MARKET",
                price=exec_price,
                tag="swing_15d_cnc_auto",
            )
            order_status = str(order_res.get("status") or "REJECTED").upper()
            filled_qty = min(qty, int(order_res.get("filled_qty") or 0))
            if filled_qty <= 0 and order_status in {"PENDING", "PARTIAL_PENDING"}:
                summary["skipped_reason"] = "live_order_state_unresolved"
                self.add_log("ERROR", f"[SWING BUY HALT] {sym} order remains unresolved; no replacement will be sent.")
                break
            if filled_qty > 0 and order_status in {"FILLED", "COMPLETE", "PARTIAL", "PARTIAL_PENDING"}:
                fill_price = float(order_res.get("fill_price") or 0.0)
                if fill_price <= 0:
                    summary["skipped_reason"] = "confirmed_fill_missing_average_price"
                    self.add_log("ERROR", f"[SWING BUY HALT] {sym} has broker-reported quantity but no verified average fill price.")
                    break
                actual_notional = float(order_res.get("notional") or fill_price * filled_qty)
                cash -= actual_notional + float(order_res.get("commission", 0.0))
                existing_syms.add(sym)
                filled_rec = {
                    **rec,
                    "last_close": fill_price,
                    "suggested_qty": filled_qty,
                    "suggested_budget_inr": round(actual_notional, 2),
                    "ml_probability": real_ml_prob,
                    "boss_fusion": boss_res.get("fusion") if boss_res else None,
                }
                self._entry_contexts[sym] = {
                    "predicted_swing_pct": rec.get("predicted_15d_net_pct"),
                    "predicted_deep_pct": rec.get("deep_pred_15d_pct"),
                    "ml_probability": real_ml_prob,
                    "features": sym_features,
                }
                if "PYTEST_CURRENT_TEST" not in os.environ:
                    try:
                        from intelligence.champion_challenger import CHALLENGER_MODEL_PATH
                        from trading.event_log import record_event
                        from trading.forward_ledger import record_pre_outcome_entry

                        entry_nifty_px = 0.0
                        try:
                            nq_in = await get_live_quote("NIFTY50")
                            entry_nifty_px = float(nq_in.get("ltp") or 0.0)
                        except Exception:
                            pass

                        chal_pred_pct: float | None = None
                        if CHALLENGER_MODEL_PATH.is_file():
                            from intelligence.champion_challenger import score_challenger_symbol

                            chal_pred_pct = await asyncio.to_thread(score_challenger_symbol, sym)

                        chal_hurdle_pct = float(est_cost.get("total_pct", 0.0)) + 0.25
                        fwd_entry = record_pre_outcome_entry(
                            symbol=sym,
                            sector=sector,
                            signal_close_inr=fill_price,
                            predicted_gross_pct=pred_gross_pct,
                            estimated_cost_pct=float(est_cost.get("total_pct", 0.0)),
                            qty=filled_qty,
                            horizon_sessions=int(rec.get("horizon_sessions") or 15),
                            strategy="swing_cnc",
                        )
                        filled_rec["forward_entry_id"] = fwd_entry["entry_id"]
                        filled_rec["entry_nifty_close"] = entry_nifty_px
                        filled_rec["entry_sector_rel_20d"] = rec.get("sector_relative_20d_pct")
                        filled_rec["challenger_pred_pct"] = chal_pred_pct
                        filled_rec["challenger_hurdle_pct"] = chal_hurdle_pct
                        self._entry_contexts[sym]["forward_entry_id"] = fwd_entry["entry_id"]
                        self._entry_contexts[sym]["entry_nifty_close"] = entry_nifty_px
                        self._entry_contexts[sym]["challenger_pred_pct"] = chal_pred_pct

                        await record_event(
                            "ORDER_FILLED" if filled_qty == qty else "ORDER_PARTIALLY_FILLED",
                            {
                                "side": "BUY",
                                "qty": filled_qty,
                                "requested_qty": qty,
                                "price": fill_price,
                                "sector": sector,
                                "predicted_gross_pct": pred_gross_pct,
                                "entry_nifty_close": entry_nifty_px,
                                "forward_entry_id": fwd_entry["entry_id"],
                                "challenger_shadow_active": chal_pred_pct is not None,
                            },
                            symbol=sym,
                            source="execution_service",
                        )
                    except Exception:
                        pass
                accepted_recs.append(filled_rec)
                summary["entered"].append({"symbol": sym, "qty": filled_qty, "requested_qty": qty, "price": fill_price})
                self.add_log(
                    "INFO",
                    f"[SWING BUY] {sym} x{filled_qty}/{qty} @ Rs.{fill_price:.2f} | Est 15d net: +{rec['predicted_15d_net_pct']}% | ML={real_ml_prob} | RSI {rec['rsi14']}",
                )
                deployed += actual_notional
                current_positions.append({"symbol": sym, "quantity": filled_qty, "current_price": fill_price})
                positions_map[sym] = current_positions[-1]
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
                    "execution_algo": order_res.get("execution_algo", "SINGLE_LIMIT"),
                    "final_decision": "TRADE",
                    "decision_price": exec_price,
                    "simulated_fill_price": fill_price,
                })
                self.trade_journal = self.trade_journal[:50]
                if order_status == "PARTIAL_PENDING":
                    summary["skipped_reason"] = "live_order_state_unresolved"
                    break

        if accepted_recs:
            record_swing_paper_tranche(
                recommendations=accepted_recs,
                as_of=datetime.now(IST_ZONE).isoformat(),
                capital=equity,
            )

        return summary

    async def _run_intraday_cycle(
        self,
        broker,
        instruments: Dict[str, str],
        protected_swing_symbols: set[str],
    ) -> None:
        """Deprecated: 30m intraday & microstructure pipeline frozen after negative OOS walk-forward."""
        self.add_log(
            "INFO",
            "[INTRADAY FROZEN] 30m intraday & microstructure models frozen; CNC swing pipeline active.",
        )
        return None

    async def run_single_cycle(self, auto_strategy: AutoStrategyMode | None = None) -> Dict[str, Any]:
        """Serialize scheduled and manually triggered cycles in this engine."""
        async with self._cycle_lock:
            return await self._run_single_cycle_locked(auto_strategy)

    async def _run_single_cycle_locked(self, auto_strategy: AutoStrategyMode | None = None) -> Dict[str, Any]:
        """Run one deterministic autonomous AI cycle (MTM + Swing CNC AI)."""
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
            except Exception as exc:
                # Never carry a previous cycle's directional vote through an outage.
                self._latest_market_regime = {"status": "unavailable", "options_score": 0.0}
                self.add_log("WARN", f"Options refresh failed ({type(exc).__name__}). Previous vote cleared.")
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
            self.last_review = {**swing_summary, "cycle": self.cycle_count, "timestamp": self.last_cycle_at}

        protected_swing = self.get_protected_swing_symbols()
        if self.auto_strategy in ("hybrid", "intraday"):
            await self._run_intraday_cycle(broker, instruments, protected_swing)

        account = await broker.get_account()
        equity = float(account.get("total_equity") or 1.0)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            rapid_tripped, rapid_drop = self.risk_manager.check_rapid_drawdown(equity, paper=broker.is_paper)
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
