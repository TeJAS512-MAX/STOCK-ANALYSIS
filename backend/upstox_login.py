"""Daily Upstox OAuth login helper: keeps API Key, Secret, and Analytics Token intact in .env and updates UPSTOX_ACCESS_TOKEN."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv

from api.routes.token import _update_env_var

ROOT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ROOT_ENV_PATH)

API_KEY = os.getenv("UPSTOX_API_KEY", "").strip()
API_SECRET = os.getenv("UPSTOX_API_SECRET", "").strip()
REDIRECT_URI = os.getenv("UPSTOX_REDIRECT_URI", "https://127.0.0.1").strip() or "https://127.0.0.1"

print("=" * 60)
print(" UPSTOX DAILY ACCESS TOKEN LOGIN ")
print("=" * 60)

if not API_KEY or not API_SECRET:
    print("ERROR: UPSTOX_API_KEY or UPSTOX_API_SECRET is missing in root .env")
    exit(1)

login_url = (
    "https://api.upstox.com/v2/login/authorization/dialog"
    f"?response_type=code&client_id={quote(API_KEY, safe='')}&redirect_uri={quote(REDIRECT_URI, safe='')}"
)

print("\nSTEP 1: Open the following URL in your browser and log in to Upstox:")
print(f"\n{login_url}\n")
print(f"After logging in, your browser redirects to {REDIRECT_URI}/?code=...")
print("If using https://127.0.0.1, the page error is normal — copy the full URL or code= value.")

raw_input = input("\nSTEP 2: Paste redirected URL or code here: ").strip()
if "code=" in raw_input:
    raw_input = raw_input.split("code=", 1)[1].split("&", 1)[0].strip()

if not raw_input:
    print("No code provided. Exiting.")
    exit(1)

print("\nSTEP 3: Exchanging code for daily UPSTOX_ACCESS_TOKEN...")

headers = {
    "accept": "application/json",
    "Api-Version": "2.0",
    "Content-Type": "application/x-www-form-urlencoded",
}

data = {
    "code": raw_input,
    "client_id": API_KEY,
    "client_secret": API_SECRET,
    "redirect_uri": REDIRECT_URI,
    "grant_type": "authorization_code",
}

try:
    response = requests.post("https://api.upstox.com/v2/login/authorization/token", headers=headers, data=data, timeout=15)
    response.raise_for_status()
    result = response.json()
    access_token = str(result.get("access_token") or "").strip()

    if len(access_token) >= 50:
        _update_env_var("UPSTOX_ACCESS_TOKEN", access_token)
        print(f"\nSUCCESS! Daily UPSTOX_ACCESS_TOKEN updated in {ROOT_ENV_PATH} (...{access_token[-8:]}).")
        print("Permanent UPSTOX_API_KEY, UPSTOX_API_SECRET, and UPSTOX_ANALYTICS_TOKEN were preserved untouched.")
    else:
        print(f"\nReceived non-JWT/short access_token response ({len(access_token)} chars); .env left unchanged.")
except Exception as exc:
    print(f"\nFailed to refresh UPSTOX_ACCESS_TOKEN: {exc}")
    if "response" in locals():
        print(response.text[:300])
