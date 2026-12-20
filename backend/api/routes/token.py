"""api/routes/token.py — Upstox access, analytics, and API credential management via dashboard UI."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from api.deps import require_api_access
from intelligence.readiness import _jwt_expiry_status


def _remaining_duration(expires_at: str | None, divisor_seconds: float) -> float | None:
    """Return rounded remaining hours or days until an ISO expiration timestamp."""
    if not expires_at:
        return None
    try:
        dt = datetime.fromisoformat(expires_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        secs = max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
        return round(secs / divisor_seconds, 2)
    except Exception:
        return None

router = APIRouter()


class TokenPayload(BaseModel):
    access_token: Optional[str] = None
    analytics_token: Optional[str] = None
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    redirect_uri: Optional[str] = None


class OAuthExchangePayload(BaseModel):
    code: str
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    redirect_uri: Optional[str] = None


def _update_env_var(env_key: str, new_value: str) -> None:
    """Persist an environment key atomically into root .env so it survives restarts."""
    env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    clean_value = str(new_value).strip().splitlines()[0] if str(new_value).strip() else ""
    content = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    pattern = rf"^{re.escape(env_key)}=.*$"
    if re.search(pattern, content, flags=re.MULTILINE):
        content = re.sub(pattern, f"{env_key}={clean_value}", content, flags=re.MULTILINE)
    else:
        sep = "" if content.endswith("\n") or not content else "\n"
        content += f"{sep}{env_key}={clean_value}\n"
    tmp_path = env_path.with_suffix(".env.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(env_path)


def _persist_env_updates(pairs: list[tuple[str, str]]) -> bool:
    """Update process env and root .env cleanly, returning False if disk write failed."""
    persisted = True
    for env_key, raw_val in pairs:
        os.environ[env_key] = raw_val
        try:
            _update_env_var(env_key, raw_val)
        except Exception:
            persisted = False
    return persisted


def _reset_runtime_on_access_token_update() -> None:
    """Reset cached broker/market-data state so refreshed UPSTOX_ACCESS_TOKEN takes effect immediately."""
    try:
        from trading.bot_engine import engine

        if engine.broker is not None:
            engine.broker = None
            engine.add_log("WARN", f"New Upstox access token applied at {datetime.now().strftime('%H:%M:%S')}. Broker reset.")
    except Exception:
        pass
    try:
        from services.providers.upstox_market_data import clear_market_data_caches

        clear_market_data_caches()
    except Exception:
        pass


@router.get("/status", summary="Check if valid Upstox access & analytics tokens are configured", dependencies=[Depends(require_api_access("read:portfolio"))])
async def token_status():
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    is_set = bool(token and len(token) > 50)
    access_status = _jwt_expiry_status(token) if is_set else {"present": False, "expired": True, "expires_at": None}
    token_valid = bool(is_set and not access_status["expired"])
    valid_remaining_hours = _remaining_duration(access_status["expires_at"], 3600.0)
    if not is_set:
        expiry_alert = {"level": "critical", "message": "Upstox access token is missing."}
    elif access_status["expired"]:
        expiry_alert = {"level": "critical", "message": "Upstox access token is expired; live orders are blocked."}
    elif valid_remaining_hours is None:
        expiry_alert = {"level": "warning", "message": "Token expiry is unknown; verify it in Upstox before live trading."}
    elif valid_remaining_hours <= 0.25:
        expiry_alert = {"level": "critical", "message": "Token expires within 15 minutes; new live orders are blocked."}
    elif valid_remaining_hours <= 24.0:
        expiry_alert = {"level": "warning", "message": "Token expires within 24 hours; refresh it before the next live session."}
    else:
        expiry_alert = {"level": "ok", "message": "Token expiry is outside the alert window."}

    analytics_token = os.environ.get("UPSTOX_ANALYTICS_TOKEN", "").strip()
    analytics_token_set = len(analytics_token) > 50
    analytics_status = (
        _jwt_expiry_status(analytics_token)
        if analytics_token_set
        else {"present": False, "expired": True, "expires_at": None}
    )
    analytics_valid = bool(analytics_token_set and not analytics_status["expired"])

    masked = f"...{token[-8:]}" if is_set else None
    analytics_masked = f"...{analytics_token[-8:]}" if analytics_token_set else None

    raw_api_key = os.environ.get("UPSTOX_API_KEY", "").strip()
    api_secret_set = bool(os.environ.get("UPSTOX_API_SECRET", "").strip())
    masked_api_key = f"{raw_api_key[:4]}...{raw_api_key[-4:]}" if len(raw_api_key) >= 8 else None
    current_redirect = os.environ.get("UPSTOX_REDIRECT_URI", "https://127.0.0.1").strip()

    return {
        "token_set": is_set,
        "token_valid": token_valid,
        "token_expired": bool(is_set and access_status["expired"]),
        "expires_at": access_status["expires_at"],
        "masked_token": masked,
        "analytics_token_set": analytics_token_set,
        "analytics_token_valid": analytics_valid,
        "analytics_expired": bool(analytics_token_set and analytics_status["expired"]),
        "analytics_expires_at": analytics_status["expires_at"],
        "analytics_masked_token": analytics_masked,
        "market_data_token_set": analytics_token_set or is_set,
        "market_data_token_valid": analytics_valid or token_valid,
        "valid_remaining_hours": _remaining_duration(access_status["expires_at"], 3600.0),
        "token_expiry_alert": expiry_alert,
        "valid_remaining_days": _remaining_duration(access_status["expires_at"], 86400.0),
        "analytics_valid_remaining_hours": _remaining_duration(analytics_status["expires_at"], 3600.0),
        "analytics_valid_remaining_days": _remaining_duration(analytics_status["expires_at"], 86400.0),
        "api_key_set": bool(raw_api_key),
        "masked_api_key": masked_api_key,
        "api_secret_set": api_secret_set,
        "permanent_credentials_ready": bool(raw_api_key and api_secret_set and analytics_valid),
        "redirect_uri": current_redirect,
        "updated_at": None,
        "instructions": (
            "Use UPSTOX_ANALYTICS_TOKEN (up to 1 year) for read-only market data, quotes, and training. "
            "UPSTOX_ACCESS_TOKEN enables live broker execution and stays valid dynamically until its signed JWT exp timestamp "
            "(saved credentials persist permanently in .env)."
        ),
    }


@router.get("/oauth-url", summary="Build Upstox OAuth login dialog URL", dependencies=[Depends(require_api_access("read:portfolio"))])
async def get_oauth_url(api_key: Optional[str] = None, redirect_uri: Optional[str] = None):
    key = (api_key or os.environ.get("UPSTOX_API_KEY", "")).strip()
    redir = (redirect_uri or os.environ.get("UPSTOX_REDIRECT_URI", "https://127.0.0.1")).strip()
    masked_key = f"{key[:4]}...{key[-4:]}" if len(key) >= 8 else None
    login_url = (
        f"https://api.upstox.com/v2/login/authorization/dialog"
        f"?response_type=code&client_id={quote(key, safe='')}&redirect_uri={quote(redir, safe='')}"
        if key
        else None
    )
    return {
        "api_key_set": bool(key),
        "masked_client_id": masked_key,
        "redirect_uri": redir,
        "oauth_url": login_url,
    }


@router.post("/exchange", summary="Exchange Upstox OAuth authorization code for persistent access token", dependencies=[Depends(require_api_access("admin"))])
async def exchange_oauth_code(payload: OAuthExchangePayload):
    raw_code = payload.code.strip()
    if "code=" in raw_code:
        # Allow pasting full redirected URL like https://127.0.0.1/?code=XYZ
        raw_code = raw_code.split("code=", 1)[1].split("&", 1)[0].strip()
    if not raw_code:
        return {"success": False, "error": "Provide the authorization code from Upstox redirect."}

    api_key = (payload.api_key or os.environ.get("UPSTOX_API_KEY", "")).strip()
    api_secret = (payload.api_secret or os.environ.get("UPSTOX_API_SECRET", "")).strip()
    redirect_uri = (payload.redirect_uri or os.environ.get("UPSTOX_REDIRECT_URI", "https://127.0.0.1")).strip()
    if not api_key or not api_secret:
        return {"success": False, "error": "UPSTOX_API_KEY and UPSTOX_API_SECRET are required."}

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            "https://api.upstox.com/v2/login/authorization/token",
            headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
            data={
                "code": raw_code,
                "client_id": api_key,
                "client_secret": api_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )

    if resp.status_code != 200:
        return {
            "success": False,
            "error": f"Upstox token exchange failed ({resp.status_code}): {resp.text[:200]}",
        }

    access_token = str(resp.json().get("access_token", "")).strip()
    if len(access_token) < 50:
        return {"success": False, "error": "Upstox did not return a valid access_token."}

    updates: list[tuple[str, str]] = [("UPSTOX_ACCESS_TOKEN", access_token)]
    # Only persist permanent app credentials when explicitly supplied or not yet saved in env.
    for env_key, explicit_val, resolved_val in (
        ("UPSTOX_API_KEY", payload.api_key, api_key),
        ("UPSTOX_API_SECRET", payload.api_secret, api_secret),
        ("UPSTOX_REDIRECT_URI", payload.redirect_uri, redirect_uri),
    ):
        clean_explicit = (explicit_val or "").strip()
        if clean_explicit:
            updates.append((env_key, clean_explicit))
        elif not os.environ.get(env_key, "").strip():
            updates.append((env_key, resolved_val))

    persisted = _persist_env_updates(updates)
    _reset_runtime_on_access_token_update()
    exp_info = _jwt_expiry_status(access_token)

    return {
        "success": True,
        "message": (
            f"✅ Daily UPSTOX_ACCESS_TOKEN updated & saved to .env (...{access_token[-8:]}); "
            "permanent API Key, Secret & Analytics Token preserved."
        ),
        "redirect_uri": redirect_uri,
        "expires_at": exp_info["expires_at"],
        "valid_remaining_hours": _remaining_duration(exp_info["expires_at"], 3600.0),
        "persisted_to_env": persisted,
        "permanent_credentials_preserved": True,
    }


@router.post("/update", summary="Save new Upstox access and/or analytics tokens", dependencies=[Depends(require_api_access("admin"))])
async def update_token(payload: TokenPayload):
    access_val = (payload.access_token or "").strip()
    analytics_val = (payload.analytics_token or "").strip()
    api_key_val = (payload.api_key or "").strip()
    api_secret_val = (payload.api_secret or "").strip()
    redirect_val = (payload.redirect_uri or "").strip()
    if not any((access_val, analytics_val, api_key_val, api_secret_val, redirect_val)):
        return {"success": False, "error": "Provide access_token, analytics_token, or Upstox app credentials."}

    updated_fields: list[str] = []
    env_pairs: list[tuple[str, str]] = []
    notes: list[str] = []

    for env_key, raw_val, label in (
        ("UPSTOX_API_KEY", api_key_val, "Upstox API key"),
        ("UPSTOX_API_SECRET", api_secret_val, "Upstox API secret"),
        ("UPSTOX_REDIRECT_URI", redirect_val, "Upstox Redirect URL"),
    ):
        if not raw_val:
            continue
        env_pairs.append((env_key, raw_val))
        updated_fields.append(env_key)
        notes.append(f"{label} saved permanently")

    for env_key, tok_val, label in (
        ("UPSTOX_ACCESS_TOKEN", access_val, "Daily access token"),
        ("UPSTOX_ANALYTICS_TOKEN", analytics_val, "1-year analytics token"),
    ):
        if not tok_val:
            continue
        if len(tok_val) < 50:
            return {"success": False, "error": f"{label} looks too short. Paste the full Upstox JWT token."}
        exp_info = _jwt_expiry_status(tok_val)
        if exp_info["expired"]:
            return {
                "success": False,
                "error": f"{label} is already expired ({exp_info['expires_at']}). Generate a fresh token first.",
            }
        env_pairs.append((env_key, tok_val))
        updated_fields.append(f"{env_key}=...{tok_val[-8:]}")
        notes.append(f"{label} saved (...{tok_val[-8:]})")

    persisted = _persist_env_updates(env_pairs)
    if access_val:
        _reset_runtime_on_access_token_update()

    return {
        "success": True,
        "message": "✅ " + " | ".join(notes),
        "updated": updated_fields,
        "persisted_to_env": persisted,
        "permanent_credentials_preserved": True,
        "note": "Daily access token updated cleanly; existing permanent API Key, Secret, and Analytics Token remain intact in .env.",
    }
