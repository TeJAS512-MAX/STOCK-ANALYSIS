import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
import zoneinfo

from intelligence.decision_engine import evaluate_ensemble_consensus
from risk.risk_manager import RiskManager
from services.providers.upstox_market_data import get_live_quote

AutoStrategyMode = Literal["swing_cnc", "hybrid", "intraday"]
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
        self._exit_plans: Dict[str, Dict] = {}
        self._entry_times: Dict[str, datetime] = {}
        self._closed_trades: List[Dict[str, Any]] = []
        self._adaptive_size_multiplier: float = 1.0
        self.manifest = self._load_manifest()
        self.risk_manager = RiskManager()
        self.consecutive_losses = 0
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
    ) -> None:
        """Update regime telemetry, realized trade history, and adaptive sizing factor."""
        reg_key = regime if regime in self.regime_stats else "trending"
        stats = self.regime_stats[reg_key]
        stats["trades"] += 1
        if realized_pnl > 0:
            stats["wins"] += 1
        stats["pnl"] = round(float(stats["pnl"]) + float(realized_pnl), 2)
        stats["expectancy"] = round(stats["pnl"] / stats["trades"], 2)
        stats["win_rate_pct"] = round(stats["wins"] / stats["trades"] * 100.0, 2)

        ret_pct = (realized_pnl / notional * 100.0) if notional > 0 else 0.0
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
        base_cap = 50_000.0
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
            self.add_log(
                "INFO",
                f"[START] Autonomous AI Engine started | mode={self.auto_strategy.upper()} | model={model_ver} | th={ml_thresh}",
            )
            self.task = asyncio.create_task(self._trade_loop())
            return True
        return False

    def stop(self):
        if self.is_running:
            self.is_running = False
            self.add_log("WARN", "[STOP] Autonomous AI Engine stopped.")
            if self.task:
                self.task.cancel()
                self.task = None

    async def _mark_positions_to_live(self, broker, instruments: Dict[str, str]) -> Dict[str, float]:
        """Refresh open positions with live Upstox LTPs and return {SYMBOL: ltp} map."""
        quotes: Dict[str, float] = {}
        positions = await broker.get_positions()
        for pos in positions:
            raw_ticker = pos.get("ticker", pos.get("symbol", ""))
            sym = str(pos.get("symbol") or raw_ticker.split("|")[-1]).upper()
            if sym not in instruments:
                continue
            try:
                q = await get_live_quote(sym)
                ltp = float(q.get("ltp") or 0.0)
                if ltp > 0:
                    quotes[sym] = ltp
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
            SWING_HORIZON_SESSIONS,
            SWING_MAX_PER_SECTOR,
            SWING_MAX_POSITIONS,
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
            exit_reasons: Dict[str, str] = {}

            for tpos in tranche.get("positions", []):
                if tpos.get("result") is not None:
                    continue
                sym = str(tpos.get("symbol", "")).upper()
                broker_pos = pos_by_sym.get(sym)
                if not broker_pos or abs(float(broker_pos.get("quantity", 0))) <= 0:
                    continue

                ltp = live_quotes.get(sym)
                if not ltp or ltp <= 0:
                    try:
                        q = await get_live_quote(sym)
                        ltp = float(q.get("ltp") or 0.0)
                    except Exception:
                        ltp = float(broker_pos.get("current_price") or broker_pos.get("avg_price") or 0.0)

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
                        self.daily_realised_loss += min(0.0, realized)
                        self._record_closed_trade_learning(
                            symbol=sym,
                            regime="trending" if pnl_pct >= 0 else "ranging",
                            realized_pnl=realized,
                            notional=float(sell_res.get("notional") or ltp * qty_to_sell),
                            commission=float(sell_res.get("commission") or 0.0),
                            reason=reason,
                        )
                        summary["exited"].append({"symbol": sym, "qty": qty_to_sell, "price": ltp, "reason": reason, "pnl": realized})
                        self.add_log("INFO", f"[SWING EXIT] {sym} x{qty_to_sell} @ Rs.{ltp:.2f} | {reason} | PnL: Rs.{realized:.2f}")

        if ledger_changed:
            _save_ledger(ledger)

            if exit_prices and len(exit_prices) == sum(
                1 for p in tranche.get("positions", []) if p.get("result") is None and pos_by_sym.get(str(p.get("symbol", "")).upper())
            ):
                resolve_swing_paper_tranche(tranche["tranche_id"], exit_prices)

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

        # ── Step B: Score Universe & Allocate Scheduled Tranche ──────────────────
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
            if (
                not sym
                or sym == "NIFTY50"
                or sym in existing_syms
                or not rec.get("core_eligible", True)
                or rec.get("direction") != "LONG"
                or float(rec.get("predicted_15d_net_pct", 0.0)) <= 0.0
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
            if not _is_swing_entry_gap_acceptable(exec_price, last_close):
                summary["skipped_gap"].append({"symbol": sym, "gap_pct": round(opening_gap_pct, 2)})
                self.add_log(
                    "INFO",
                    f"[SWING ENTRY] Skipped {sym}: live gap {opening_gap_pct:+.2f}% outside "
                    f"[{SWING_ENTRY_MIN_GAP_PCT:.1f}%, +{SWING_ENTRY_MAX_GAP_PCT:.1f}%]; checking next rank.",
                )
                continue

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

            if qty <= 0:
                continue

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
                    )
                    if risk_dec.approved:
                        qty = reduced_qty
                except Exception as risk_exc:
                    self.add_log("ERROR", f"[RISK HALT] {risk_exc}")
                    self.is_running = False
                    summary["skipped_reason"] = str(risk_exc)
                    return summary

            if not risk_dec.approved:
                self.add_log("WARN", f"[SWING RISK] Skipped {sym}: {', '.join(risk_dec.reasons)}")
                continue

            swing_tech_score = round(min(99.0, 60.0 + float(rec.get("predicted_15d_net_pct", 0)) * 10.0), 1)
            swing_consensus = evaluate_ensemble_consensus(
                technical_score=swing_tech_score,
                candidate_direction="LONG",
                ml_probability=None,
                quant_net_return_pct=float(rec.get("predicted_15d_net_pct", 0.0)),
                debate_analysis=None,
            )
            if not swing_consensus["approved"]:
                self.add_log("INFO", f"[SWING ENSEMBLE] Skipped {sym}: {'; '.join(swing_consensus['reasons']) or 'NO_TRADE'}")
                continue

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
                filled_rec = {**rec, "last_close": exec_price, "suggested_qty": qty}
                accepted_recs.append(filled_rec)
                summary["entered"].append({"symbol": sym, "qty": qty, "price": exec_price})
                self.add_log(
                    "INFO",
                    f"[SWING BUY] {sym} x{qty} @ Rs.{exec_price:.2f} | Est 15d net: +{rec['predicted_15d_net_pct']}% | RSI {rec['rsi14']}",
                )
                accepted_sector_counts[sector] = accepted_sector_counts.get(sector, 0) + 1
                self.trade_journal.insert(0, {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "market_mode": self.market_mode,
                    "symbol": sym,
                    "technical_score": swing_tech_score,
                    "ml_probability": round(min(0.95, 0.58 + float(rec.get("predicted_15d_net_pct", 0)) * 0.05), 3),
                    "event_headline": f"15d Swing CNC Ridge Rank #{rec['rank']} ({sector})",
                    "event_source": "swing_alpha_v3",
                    "analysis": {
                        "what_changed": (
                            f"Autonomous 15-session CNC selection: predicted net return +{rec['predicted_15d_net_pct']}% "
                            f"after 0.32% delivery friction (Sharpe20={rec['sharpe_20']}, RSI14={rec['rsi14']})."
                        ),
                        "expectation_gap": "POSITIVE_CROSS_SECTIONAL_ALPHA",
                        "priced_in": "UNDERPRICED_15D_TREND",
                        "bull_case": f"NIFTY SMA200={scored.get('nifty_above_sma200')}, 200 DMA dist +{rec['sma200_dist_pct']}%.",
                        "bear_case": "Protected by -8.0% swing stop-loss & 10% single-name / 30% sector caps.",
                        "edge_exceeds_costs": True,
                        "final_decision": "TRADE",
                    },
                    "ensemble": swing_consensus,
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
        if best is None and getattr(ml_filter, "is_loaded", False):
            ml_screened = []
            for f in equity_features:
                if f["close"] == f["open"] and f.get("vol_ratio", 1.0) <= 1.0:
                    continue
                for cdir in ("LONG", "SHORT"):
                    cand = {**f, "candidate_direction": cdir, "direction": cdir}
                    p = ml_filter.predict(cand)
                    if p >= max(0.59, float(getattr(ml_filter, "approval_threshold", 0.59))):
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
            ml_threshold = max(0.59, float(getattr(ml_filter, "approval_threshold", 0.59)))
            if prob >= ml_threshold:
                events = event_radar.fetch_recent_events(best["symbol"], include_simulated=False)
                macro_events = event_radar.fetch_recent_events("NIFTY50", include_simulated=False)
                macro_hl = macro_events[0].get("headline", "") if macro_events else ""
                ev_to_analyze = events[0] if events else {"headline": "NO_CATALYST", "symbol": best["symbol"], "event_type": "NONE", "source": "NONE"}
                analysis = ai_debate_engine.analyze_event(
                    ev_to_analyze,
                    {**best, "macro_headline": macro_hl},
                    ml_probability=prob,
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

                effective_decision = analysis["final_decision"] if consensus["approved"] else "NO_TRADE"
                self.trade_journal.insert(0, {
                    "timestamp": processing_end_time.isoformat(),
                    "market_mode": self.market_mode,
                    "symbol": best["symbol"],
                    "technical_score": best.get("opportunity_score", 0),
                    "ml_probability": prob,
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
            self.add_log("INFO", f"[DAY ROLLOVER] Trading date {current_date.isoformat()} initialized.")

        self.cycle_count += 1
        self.last_cycle_at = datetime.now(timezone.utc).isoformat()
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
                    await asyncio.sleep(60 if self.auto_strategy == "swing_cnc" else 30)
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
