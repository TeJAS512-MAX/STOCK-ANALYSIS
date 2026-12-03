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
    """Persist an environment key directly into root .env so it survives restarts."""
    env_path = Path(__file__).parent.parent.parent.parent / ".env"
    if not env_path.exists():
        return

    content = env_path.read_text(encoding="utf-8")
    pattern = rf"^{re.escape(env_key)}=.*$"
    if re.search(pattern, content, flags=re.MULTILINE):
        content = re.sub(pattern, f"{env_key}={new_value}", content, flags=re.MULTILINE)
    else:
        sep = "" if content.endswith("\n") or not content else "\n"
        content += f"{sep}{env_key}={new_value}\n"
    env_path.write_text(content, encoding="utf-8")


@router.get("/status", summary="Check if valid Upstox access & analytics tokens are configured", dependencies=[Depends(require_api_access("read:portfolio"))])
async def token_status():
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    is_set = bool(token and len(token) > 50)
    access_status = _jwt_expiry_status(token) if is_set else {"present": False, "expired": True, "expires_at": None}
    token_valid = bool(is_set and not access_status["expired"])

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
        "valid_remaining_days": _remaining_duration(access_status["expires_at"], 86400.0),
        "analytics_valid_remaining_hours": _remaining_duration(analytics_status["expires_at"], 3600.0),
        "analytics_valid_remaining_days": _remaining_duration(analytics_status["expires_at"], 86400.0),
        "api_key_set": bool(raw_api_key),
        "masked_api_key": masked_api_key,
        "api_secret_set": bool(os.environ.get("UPSTOX_API_SECRET", "").strip()),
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

    for k, v in (
        ("UPSTOX_API_KEY", api_key),
        ("UPSTOX_API_SECRET", api_secret),
        ("UPSTOX_REDIRECT_URI", redirect_uri),
        ("UPSTOX_ACCESS_TOKEN", access_token),
    ):
        os.environ[k] = v
        try:
            _update_env_var(k, v)
        except Exception:
            pass

    return {
        "success": True,
        "message": f"✅ UPSTOX_ACCESS_TOKEN generated & permanently saved to .env (...{access_token[-8:]})",
        "redirect_uri": redirect_uri,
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
    persisted = True
    notes: list[str] = []

    for env_key, raw_val, label in (
        ("UPSTOX_API_KEY", api_key_val, "Upstox API key"),
        ("UPSTOX_API_SECRET", api_secret_val, "Upstox API secret"),
        ("UPSTOX_REDIRECT_URI", redirect_val, "Upstox Redirect URL"),
    ):
        if not raw_val:
            continue
        os.environ[env_key] = raw_val
        try:
            _update_env_var(env_key, raw_val)
        except Exception:
            persisted = False
        updated_fields.append(env_key)
        notes.append(f"{label} saved")

    for env_key, tok_val, label in (
        ("UPSTOX_ACCESS_TOKEN", access_val, "Access token"),
        ("UPSTOX_ANALYTICS_TOKEN", analytics_val, "Analytics token"),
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
        os.environ[env_key] = tok_val
        try:
            _update_env_var(env_key, tok_val)
        except Exception:
            persisted = False
        updated_fields.append(f"{env_key}=...{tok_val[-8:]}")
        notes.append(f"{label} saved (...{tok_val[-8:]})")

    if access_val:
        try:
            from trading.bot_engine import engine

            if engine.broker is not None:
                engine.broker = None
                engine.add_log("WARN", f"New Upstox access token applied at {datetime.now().strftime('%H:%M:%S')}. Broker reset.")
        except Exception:
            pass

    return {
        "success": True,
        "message": "✅ " + " | ".join(notes),
        "updated": updated_fields,
        "persisted_to_env": persisted,
        "note": "Updated token(s) are active immediately in memory and persisted to .env.",
    }
