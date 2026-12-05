"""
intelligence/options_regime_agent.py — Live Upstox India VIX & NIFTY Option Chain Regime Agent.

Computes institutional options telemetry directly from Upstox V2 market endpoints:
  - Put-Call Ratio (PCR = total put OI / total call OI)
  - Max Pain strike (strike minimizing total buyer intrinsic payout across CE + PE OI)
  - ATM band Call & Put OI change percentages
  - Live India VIX level & volatility classification
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from services.providers.upstox_market_data import (
    UPSTOX_BASE,
    _get_headers,
    _upstox_client,
)

logger = logging.getLogger(__name__)

INDIA_VIX_KEY = "NSE_INDEX|India VIX"
NIFTY_UNDERLYING_KEY = "NSE_INDEX|Nifty 50"

_OPTIONS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_OPTIONS_CACHE_TTL_SECONDS = 90.0


def classify_vix_regime(vix: float | None) -> str:
    """Classify India VIX level into institutional volatility regimes."""
    if vix is None or vix <= 0:
        return "UNKNOWN"
    if vix < 13.0:
        return "CALM"
    if vix < 18.0:
        return "NORMAL"
    if vix < 24.0:
        return "ELEVATED"
    return "HIGH_STRESS"


def calculate_pcr(chain_rows: list[dict[str, Any]]) -> float:
    """Compute overall Put/Call Open Interest ratio across all strikes in chain."""
    total_call_oi = 0.0
    total_put_oi = 0.0
    for row in chain_rows:
        call_oi = float(((row.get("call_options") or {}).get("market_data") or {}).get("oi") or 0.0)
        put_oi = float(((row.get("put_options") or {}).get("market_data") or {}).get("oi") or 0.0)
        total_call_oi += max(0.0, call_oi)
        total_put_oi += max(0.0, put_oi)
    if total_call_oi <= 0.0:
        return 0.0
    return round(total_put_oi / total_call_oi, 4)


def calculate_max_pain(chain_rows: list[dict[str, Any]]) -> float | None:
    """Return strike minimizing cumulative option buyer intrinsic payout."""
    parsed: list[tuple[float, float, float]] = []
    for row in chain_rows:
        strike = row.get("strike_price")
        if strike is None:
            continue
        k = float(strike)
        c_oi = max(0.0, float(((row.get("call_options") or {}).get("market_data") or {}).get("oi") or 0.0))
        p_oi = max(0.0, float(((row.get("put_options") or {}).get("market_data") or {}).get("oi") or 0.0))
        if c_oi > 0.0 or p_oi > 0.0:
            parsed.append((k, c_oi, p_oi))
    if not parsed:
        return None

    best_strike = parsed[0][0]
    best_payout = float("inf")
    for settle_k, _, _ in parsed:
        payout = 0.0
        for strike_k, c_oi, p_oi in parsed:
            if settle_k > strike_k:
                payout += (settle_k - strike_k) * c_oi
            elif settle_k < strike_k:
                payout += (strike_k - settle_k) * p_oi
        if payout < best_payout:
            best_payout = payout
            best_strike = settle_k
    return float(best_strike)


def calculate_atm_oi_change(
    chain_rows: list[dict[str, Any]],
    spot_price: float,
    band_strikes: int = 2,
) -> dict[str, Any]:
    """Compute ATM strike and Call/Put OI percentage changes across the ATM +/- band."""
    valid = [r for r in chain_rows if r.get("strike_price") is not None]
    if not valid:
        return {"atm_strike": None, "call_oi_change_pct": 0.0, "put_oi_change_pct": 0.0}

    sorted_rows = sorted(valid, key=lambda r: float(r["strike_price"]))
    if spot_price > 0:
        atm_idx = min(range(len(sorted_rows)), key=lambda i: abs(float(sorted_rows[i]["strike_price"]) - spot_price))
    else:
        atm_idx = len(sorted_rows) // 2

    lo = max(0, atm_idx - band_strikes)
    hi = min(len(sorted_rows), atm_idx + band_strikes + 1)
    call_oi_now = call_oi_prev = 0.0
    put_oi_now = put_oi_prev = 0.0
    for row in sorted_rows[lo:hi]:
        cmd = (row.get("call_options") or {}).get("market_data") or {}
        pmd = (row.get("put_options") or {}).get("market_data") or {}
        call_oi_now += max(0.0, float(cmd.get("oi") or 0.0))
        call_oi_prev += max(0.0, float(cmd.get("prev_oi") or 0.0))
        put_oi_now += max(0.0, float(pmd.get("oi") or 0.0))
        put_oi_prev += max(0.0, float(pmd.get("prev_oi") or 0.0))

    call_chg = ((call_oi_now - call_oi_prev) / call_oi_prev * 100.0) if call_oi_prev > 0 else 0.0
    put_chg = ((put_oi_now - put_oi_prev) / put_oi_prev * 100.0) if put_oi_prev > 0 else 0.0
    return {
        "atm_strike": float(sorted_rows[atm_idx]["strike_price"]),
        "call_oi_change_pct": round(call_chg, 2),
        "put_oi_change_pct": round(put_chg, 2),
    }


def compute_options_score(
    *,
    pcr: float,
    call_oi_change_pct: float,
    put_oi_change_pct: float,
    india_vix: float | None = None,
) -> tuple[float, str]:
    """Compute bounded [-1, +1] regime score and explanation from PCR, OI buildup, and VIX."""
    if pcr <= 0.0:
        return 0.0, "Options chain unavailable or zero OI."

    score = 0.0
    reasons: list[str] = []
    if pcr < 0.80 and call_oi_change_pct >= 20.0:
        score = 0.80
        reasons.append(f"PCR {pcr:.2f} < 0.80 with ATM Call OI +{call_oi_change_pct:.1f}%")
    elif pcr > 1.30 and put_oi_change_pct >= 20.0:
        score = -0.80
        reasons.append(f"PCR {pcr:.2f} > 1.30 with ATM Put OI +{put_oi_change_pct:.1f}%")
    elif pcr >= 1.15 and put_oi_change_pct >= call_oi_change_pct:
        score = 0.25
        reasons.append(f"Supportive put base (PCR {pcr:.2f})")
    elif pcr <= 0.70 and call_oi_change_pct > put_oi_change_pct:
        score = -0.25
        reasons.append(f"Heavy overhead call buildup (PCR {pcr:.2f})")
    else:
        reasons.append(f"Balanced options positioning (PCR {pcr:.2f})")

    if india_vix is not None and india_vix >= 24.0:
        score *= 0.5
        reasons.append(f"VIX {india_vix:.2f} HIGH_STRESS dampening")
    elif india_vix is not None:
        reasons.append(f"VIX {india_vix:.2f} ({classify_vix_regime(india_vix)})")

    return round(max(-1.0, min(1.0, score)), 4), "; ".join(reasons)


async def fetch_live_options_regime(
    underlying_key: str = NIFTY_UNDERLYING_KEY,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fetch live India VIX + nearest-expiry NIFTY Option Chain telemetry from Upstox."""
    allow_cache = use_cache and "PYTEST_CURRENT_TEST" not in os.environ
    if allow_cache:
        hit = _OPTIONS_CACHE.get(underlying_key)
        if hit is not None and (time.monotonic() - hit[0]) < _OPTIONS_CACHE_TTL_SECONDS:
            return dict(hit[1])

    india_vix: float | None = None
    vix_ohlc: dict[str, Any] = {}
    chain_rows: list[dict[str, Any]] = []
    nearest_expiry: str | None = None
    error_note: str | None = None

    try:
        headers = _get_headers()
        async with _upstox_client(timeout=12.0) as client:
            vix_resp = await client.get(
                f"{UPSTOX_BASE}/market-quote/quotes",
                headers=headers,
                params={"instrument_key": INDIA_VIX_KEY},
            )
            if vix_resp.status_code == 200:
                vix_data = (vix_resp.json().get("data") or {})
                vix_node = (
                    vix_data.get(INDIA_VIX_KEY)
                    or vix_data.get("NSE_INDEX:India VIX")
                    or next((v for v in vix_data.values() if isinstance(v, dict)), {})
                )
                india_vix = float(vix_node.get("last_price") or (vix_node.get("ohlc") or {}).get("close") or 0.0) or None
                vix_ohlc = vix_node.get("ohlc") or {}

            contracts_resp = await client.get(
                f"{UPSTOX_BASE}/option/contract",
                headers=headers,
                params={"instrument_key": underlying_key},
            )
            if contracts_resp.status_code == 200:
                contracts = contracts_resp.json().get("data") or []
                expiries = sorted({str(c["expiry"]) for c in contracts if c.get("expiry")})
                if expiries:
                    nearest_expiry = expiries[0]
                    chain_resp = await client.get(
                        f"{UPSTOX_BASE}/option/chain",
                        headers=headers,
                        params={"instrument_key": underlying_key, "expiry_date": nearest_expiry},
                    )
                    if chain_resp.status_code == 200:
                        chain_rows = chain_resp.json().get("data") or []
    except Exception as exc:
        error_note = str(exc)
        logger.debug("Live options/VIX fetch degraded cleanly: %s", exc)

    spot_price = 0.0
    for row in chain_rows:
        if row.get("underlying_spot_price"):
            spot_price = float(row["underlying_spot_price"])
            break

    pcr = calculate_pcr(chain_rows)
    max_pain = calculate_max_pain(chain_rows)
    atm_info = calculate_atm_oi_change(chain_rows, spot_price)
    score, summary = compute_options_score(
        pcr=pcr,
        call_oi_change_pct=atm_info["call_oi_change_pct"],
        put_oi_change_pct=atm_info["put_oi_change_pct"],
        india_vix=india_vix,
    )

    payload = {
        "status": "ok" if (india_vix is not None or chain_rows) else "unavailable",
        "source": "Upstox Official V2 (India VIX + Option Chain)" if (india_vix is not None or chain_rows) else "unavailable",
        "underlying_key": underlying_key,
        "expiry": nearest_expiry,
        "spot_price": round(spot_price, 2) if spot_price > 0 else None,
        "india_vix": round(india_vix, 2) if india_vix is not None else None,
        "vix_ohlc": vix_ohlc,
        "vix_regime": classify_vix_regime(india_vix),
        "pcr": pcr,
        "max_pain_strike": max_pain,
        "atm_strike": atm_info["atm_strike"],
        "atm_call_oi_change_pct": atm_info["call_oi_change_pct"],
        "atm_put_oi_change_pct": atm_info["put_oi_change_pct"],
        "strikes_evaluated": len(chain_rows),
        "options_score": score,
        "summary": summary if error_note is None else f"{summary} ({error_note})",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if allow_cache and payload["status"] == "ok":
        _OPTIONS_CACHE[underlying_key] = (time.monotonic(), dict(payload))
    return payload
