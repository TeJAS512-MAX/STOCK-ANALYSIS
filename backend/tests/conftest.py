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
    """Prevent singleton LLM rate-limit cooldowns from leaking across tests."""
    yield
    try:
        from intelligence.ai_debate import ai_debate_engine

        ai_debate_engine._gemini_cooldown_until = 0.0
        ai_debate_engine._freemodel_cooldown_until = 0.0
    except Exception:
        pass
    try:
        from api.routes import signals as sig_mod

        sig_mod._SIGNALS_CACHE.update({"ts": 0.0, "payload": None})
        sig_mod._SWING_CACHE.clear()
    except Exception:
        pass
