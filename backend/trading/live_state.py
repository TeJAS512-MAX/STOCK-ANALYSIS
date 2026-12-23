"""Durable local state for live-order safety, cash reconciliation, and kill switch."""

from __future__ import annotations

import hashlib
import math
import json
import os
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class LiveStateError(RuntimeError):
    """Live safety state is missing, unreadable, or inconsistent."""


class LiveSafetyStore:
    """SQLite-backed safety state; updates are transactional and survive process restarts."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else Path(__file__).resolve().parent.parent / "data" / "live_safety.sqlite3"
        self._lock = threading.RLock()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS live_executions (
                execution_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS emergency_kill_switch (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                active INTEGER NOT NULL,
                reason TEXT NOT NULL,
                changed_by TEXT NOT NULL,
                changed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cash_account (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                baseline_cash_inr REAL NOT NULL,
                expected_cash_inr REAL NOT NULL,
                initialized_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                operator TEXT NOT NULL,
                reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cash_baselines (
                baseline_id INTEGER PRIMARY KEY AUTOINCREMENT,
                cash_inr REAL NOT NULL,
                operator TEXT NOT NULL,
                reason TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cash_fills (
                broker_order_id TEXT PRIMARY KEY,
                execution_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                price_inr REAL NOT NULL,
                fees_inr REAL NOT NULL,
                cash_delta_inr REAL NOT NULL,
                recorded_at TEXT NOT NULL
            );
            """
        )
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def load_executions(self) -> dict[str, dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT execution_id, payload_json FROM live_executions ORDER BY rowid"
            ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            payload = json.loads(row["payload_json"])
            if not isinstance(payload, dict):
                raise LiveStateError(f"Persisted execution {row['execution_id']} is not an object")
            result[str(row["execution_id"])] = payload
        return result

    def save_execution(self, execution: dict[str, Any]) -> None:
        execution_id = str(execution.get("execution_id") or "")
        if not execution_id:
            raise LiveStateError("Cannot persist execution without execution_id")
        payload = json.dumps(execution, separators=(",", ":"), default=str)
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO live_executions (execution_id, payload_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(execution_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (execution_id, payload, self._now()),
            )

    def get_kill_switch(self) -> dict[str, Any]:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT active, reason, changed_by, changed_at FROM emergency_kill_switch WHERE singleton_id=1"
            ).fetchone()
        if row is None:
            return {"active": False, "reason": None, "changed_by": None, "changed_at": None}
        return {
            "active": bool(row["active"]),
            "reason": row["reason"] or None,
            "changed_by": row["changed_by"] or None,
            "changed_at": row["changed_at"] or None,
        }

    def set_kill_switch(self, active: bool, *, reason: str, changed_by: str) -> dict[str, Any]:
        now = self._now()
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO emergency_kill_switch (singleton_id, active, reason, changed_by, changed_at) "
                "VALUES (1, ?, ?, ?, ?) ON CONFLICT(singleton_id) DO UPDATE SET "
                "active=excluded.active, reason=excluded.reason, changed_by=excluded.changed_by, changed_at=excluded.changed_at",
                (int(bool(active)), str(reason)[:500], str(changed_by)[:100], now),
            )
        return self.get_kill_switch()

    def get_cash_ledger(self) -> dict[str, Any]:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT baseline_cash_inr, expected_cash_inr, initialized_at, updated_at, operator, reason "
                "FROM cash_account WHERE singleton_id=1"
            ).fetchone()
            count = conn.execute("SELECT COUNT(*) FROM cash_fills").fetchone()[0]
        if row is None:
            return {
                "initialized": False,
                "currency": "INR",
                "baseline_cash_inr": None,
                "expected_cash_inr": None,
                "fill_count": int(count),
                "initialized_at": None,
                "updated_at": None,
            }
        return {
            "initialized": True,
            "currency": "INR",
            "baseline_cash_inr": round(float(row["baseline_cash_inr"]), 2),
            "expected_cash_inr": round(float(row["expected_cash_inr"]), 2),
            "fill_count": int(count),
            "initialized_at": row["initialized_at"],
            "updated_at": row["updated_at"],
            "operator": row["operator"],
            "reason": row["reason"],
        }

    def set_cash_baseline(
        self,
        cash_inr: float,
        *,
        operator: str,
        reason: str,
        rebase: bool = False,
    ) -> dict[str, Any]:
        cash = float(cash_inr)
        if cash < 0 or not cash < float("inf"):
            raise ValueError("Broker cash must be finite and non-negative")
        if not str(operator).strip() or not str(reason).strip():
            raise ValueError("Operator and reconciliation reason are required")
        now = self._now()
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute("SELECT 1 FROM cash_account WHERE singleton_id=1").fetchone()
            if exists and not rebase:
                conn.rollback()
                raise LiveStateError("Cash ledger already exists; explicit rebase is required")
            conn.execute(
                "INSERT INTO cash_baselines (cash_inr, operator, reason, recorded_at) VALUES (?, ?, ?, ?)",
                (cash, str(operator)[:100], str(reason)[:500], now),
            )
            conn.execute(
                "INSERT INTO cash_account (singleton_id, baseline_cash_inr, expected_cash_inr, initialized_at, updated_at, operator, reason) "
                "VALUES (1, ?, ?, ?, ?, ?, ?) ON CONFLICT(singleton_id) DO UPDATE SET "
                "baseline_cash_inr=excluded.baseline_cash_inr, expected_cash_inr=excluded.expected_cash_inr, "
                "initialized_at=excluded.initialized_at, updated_at=excluded.updated_at, operator=excluded.operator, reason=excluded.reason",
                (cash, cash, now, now, str(operator)[:100], str(reason)[:500]),
            )
            conn.commit()
        return self.get_cash_ledger()

    def record_cash_fill(
        self,
        *,
        execution_id: str,
        broker_order_id: str,
        symbol: str,
        side: str,
        quantity: int,
        price_inr: float,
        fees_inr: float = 0.0,
    ) -> dict[str, Any]:
        side_u = str(side).strip().upper()
        qty = int(quantity)
        price = float(price_inr)
        fees = float(fees_inr)
        if (side_u not in {"BUY", "SELL"} or isinstance(quantity, bool) or qty != quantity or qty <= 0
                or not math.isfinite(price) or price <= 0 or not math.isfinite(fees) or fees < 0):
            raise ValueError("Cash fill requires BUY/SELL, positive quantity, and positive price")
        if not str(broker_order_id).strip():
            raise ValueError("Cash fill requires a broker order id for idempotency")
        gross = qty * price
        if not math.isfinite(gross + fees):
            raise ValueError("Non-finite fill notional")
        delta = -(gross + fees) if side_u == "BUY" else gross - fees
        now = self._now()
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            account = conn.execute(
                "SELECT expected_cash_inr FROM cash_account WHERE singleton_id=1"
            ).fetchone()
            if account is None:
                conn.rollback()
                raise LiveStateError("Live cash ledger is not initialized from broker funds")
            # The broker reports cumulative quantity and average price per order.
            # Serialize the read and the two writes, including after a process restart.
            prior = conn.execute("SELECT * FROM cash_fills WHERE broker_order_id=?",
                                 (str(broker_order_id),)).fetchone()
            if prior is not None:
                if (prior["execution_id"], prior["symbol"], prior["side"]) != (
                    str(execution_id), str(symbol).upper(), side_u
                ):
                    raise LiveStateError("Conflicting identity for broker order")
                if qty < prior["quantity"]:
                    conn.rollback()
                    return {**self.get_cash_ledger(), "fill_recorded": False, "cash_delta_inr": 0.0}
                if qty == prior["quantity"] and price != prior["price_inr"]:
                    raise LiveStateError("Conflicting average price for identical cumulative quantity")
                if fees < prior["fees_inr"]:
                    raise LiveStateError("Cumulative fees decreased")
            increment = delta - (prior["cash_delta_inr"] if prior else 0.0)
            changed = prior is None or qty != prior["quantity"] or increment != 0.0
            if changed:
                conn.execute(
                    "INSERT INTO cash_fills (broker_order_id, execution_id, symbol, side, quantity, price_inr, fees_inr, cash_delta_inr, recorded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(broker_order_id) DO UPDATE SET "
                    "quantity=excluded.quantity, price_inr=excluded.price_inr, fees_inr=excluded.fees_inr, "
                    "cash_delta_inr=excluded.cash_delta_inr, recorded_at=excluded.recorded_at",
                    (str(broker_order_id), str(execution_id), str(symbol).upper(), side_u, qty, price, fees, delta, now),
                )
                conn.execute(
                    "UPDATE cash_account SET expected_cash_inr=expected_cash_inr + ?, updated_at=? WHERE singleton_id=1",
                    (increment, now),
                )
            conn.commit()
        return {**self.get_cash_ledger(), "fill_recorded": changed, "cash_delta_inr": round(increment, 2)}

    def compare_cash(self, broker_cash_inr: float, *, tolerance_inr: float = 50.0) -> dict[str, Any]:
        cash = float(broker_cash_inr)
        if cash < 0 or not cash < float("inf"):
            return {"status": "invalid", "broker_cash_inr": None, "expected_cash_inr": None, "difference_inr": None}
        ledger = self.get_cash_ledger()
        if not ledger["initialized"]:
            return {
                "status": "uninitialized",
                "broker_cash_inr": round(cash, 2),
                "expected_cash_inr": None,
                "difference_inr": None,
                "message": "Operator must seed the ledger from current broker funds before live trading.",
            }
        expected = float(ledger["expected_cash_inr"])
        difference = round(cash - expected, 2)
        return {
            "status": "matched" if abs(difference) <= max(0.0, float(tolerance_inr)) else "mismatch",
            "broker_cash_inr": round(cash, 2),
            "expected_cash_inr": round(expected, 2),
            "difference_inr": difference,
            "tolerance_inr": round(max(0.0, float(tolerance_inr)), 2),
        }


_STORES: dict[str, LiveSafetyStore] = {}
_STORES_LOCK = threading.Lock()


# Containers may reuse the same PID and temporary directory across independent suites.
_TEST_RUN = uuid.uuid4().hex


def get_live_safety_store() -> LiveSafetyStore:
    """Return a durable runtime store (or an isolated per-test store)."""
    pytest_name = os.environ.get("PYTEST_CURRENT_TEST")
    if pytest_name:
        key = "test:" + hashlib.sha1(pytest_name.encode("utf-8")).hexdigest()
        path = Path(tempfile.gettempdir()) / f"apex_live_safety_{_TEST_RUN}_{os.getpid()}_{key[5:]}.sqlite3"
    else:
        configured_path = os.environ.get("LIVE_SAFETY_DB_PATH", "").strip()
        path = (
            Path(configured_path).expanduser()
            if configured_path
            else Path(__file__).resolve().parent.parent / "data" / "live_safety.sqlite3"
        )
        key = "runtime:" + str(path)
    with _STORES_LOCK:
        if key not in _STORES:
            _STORES[key] = LiveSafetyStore(path)
        return _STORES[key]


def emergency_kill_switch_is_active() -> bool:
    """Fail closed if durable safety state cannot be read."""
    try:
        return bool(get_live_safety_store().get_kill_switch()["active"])
    except Exception:
        return True
