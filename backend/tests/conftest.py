"""
tests/conftest.py — Shared pytest fixtures.
"""

from __future__ import annotations

import asyncio
import os
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# Force safe test environment before importing app code
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-characters-long")
os.environ.setdefault("JWT_SECRET_KEY", "test-jwt-secret-at-least-32-characters-long")
os.environ.setdefault("LIVE_TRADING_ENABLED", "false")
os.environ.setdefault("EMERGENCY_KILL_SWITCH_ACTIVE", "false")

from main import app


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP test client for FastAPI."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


@pytest.fixture(autouse=True)
def _reset_singleton_cooldowns():
    """Reset shared route signal caches between tests."""
    yield
    try:
        from api.routes import signals as sig_mod

        sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
        sig_mod._SWING_CACHE.clear()
        from intelligence import swing_alpha as sa_mod
        sa_mod._LATEST_SWING_CACHE.clear()
        sa_mod._LATEST_PANEL_CACHE.clear()
    except Exception:
        pass

@pytest.fixture
def qualifying_neural_inputs(monkeypatch):
    """Existing execution scenarios require a complete matched paper research feed."""
    from trading import paper_coordinator
    from intelligence import rss_ingester
    monkeypatch.setattr(paper_coordinator, "neural_snapshot", lambda scores: {
        r["symbol"]: {"forecasts": {"lstm": [0.1, 0.5, 1, 2], "transformer": [0.2, 0.4, 1, 1.5]}}
        for r in scores["all_ranked"]
    })
    monkeypatch.setattr(rss_ingester, "fetch_live_headlines", lambda *a, **k: [])

