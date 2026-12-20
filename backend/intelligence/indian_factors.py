"""Real-Time & Cached Indian Equity Institutional Factors and Governance Risk Filters.

Covers six real Indian equity data pillars (zero hardcoded stock overrides or fake placeholders):
  1. Fundamentals & Quality Factors: ROE, Debt/Equity, Earnings/Revenue Growth, Operating Margin,
     Valuation (P/E, P/B) and Earnings Revisions proxy via Yahoo NSE financials cache.
  2. Earnings & Corporate-Action Calendar: Upcoming results blackout window (gap-risk avoidance),
     ex-dividend/split/bonus flags, and Post-Earnings Announcement Drift (PEAD) signal.
  3. NSE Delivery % & Bulk/Block Deals: Official NSE trade-info delivery ratio and large deals.
  4. FII/DII Flows, India VIX & Sector Index Relative Strength (^CNXIT, ^NSEBANK, ^CNXAUTO, etc.).
  5. Equity F&O Telemetry: Stock-level Futures Open Interest, Rollover %, and Option Put-Call Ratio
     for F&O-eligible large liquid names.
  6. Promoter Pledging & Insider SAST/PIT Changes: Strictly enforced as a Risk Veto / Governance Filter
     to avoid distressed/insider-dumped stocks — NEVER used as a buy signal.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from core.universe import FO_ELIGIBLE_SYMBOLS, SECTOR_INDEX_TICKERS, SYMBOL_SECTORS

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FUNDAMENTALS_CACHE_PATH = DATA_DIR / "indian_fundamentals_cache.json"
CALENDAR_CACHE_PATH = DATA_DIR / "indian_calendar_cache.json"
NSE_MICRO_CACHE_PATH = DATA_DIR / "indian_nse_micro_cache.json"
MARKET_CONTEXT_CACHE_PATH = DATA_DIR / "indian_market_context_cache.json"

_CACHE_LOCK = threading.Lock()
_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.in/",
}


def _load_json_cache(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _save_json_cache(path: Path, payload: dict[str, Any]) -> None:
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.debug("Failed persisting factor cache %s: %s", path.name, exc)


def _is_fresh(entry: dict[str, Any] | None, max_age_hours: float) -> bool:
    if not entry or not entry.get("fetched_at"):
        return False
    try:
        ts = datetime.fromisoformat(str(entry["fetched_at"]).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
        return age_h <= max_age_hours
    except Exception:
        return False


def _f_or_none(val: Any) -> float | None:
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        return f if pd.notna(f) else None
    except Exception:
        return None


def compute_quality_value_scores(raw: dict[str, Any]) -> dict[str, float | None]:
    """Compute bounded Quality & Value composite scores strictly from fundamental ratios."""
    roe = _f_or_none(raw.get("roe_pct"))
    de = _f_or_none(raw.get("debt_to_equity"))
    eg = _f_or_none(raw.get("earnings_growth_pct"))
    opm = _f_or_none(raw.get("operating_margin_pct"))
    rev = _f_or_none(raw.get("earnings_revision_pct"))
    pe = _f_or_none(raw.get("pe_ratio"))
    pb = _f_or_none(raw.get("pb_ratio"))

    q_parts: list[float] = []
    if roe is not None:
        q_parts.append(max(-1.0, min(1.0, (roe - 12.0) / 15.0)))
    if de is not None:
        # Lower D/E is higher quality; cap credit for cash-rich balance sheets
        q_parts.append(max(-1.0, min(1.0, (0.8 - de) / 1.2)))
    if eg is not None:
        q_parts.append(max(-1.0, min(1.0, eg / 25.0)))
    if opm is not None:
        q_parts.append(max(-1.0, min(1.0, (opm - 12.0) / 15.0)))
    if rev is not None:
        q_parts.append(max(-1.0, min(1.0, rev / 15.0)))

    v_parts: list[float] = []
    if pe is not None and pe > 0:
        v_parts.append(max(-1.0, min(1.0, (28.0 - pe) / 20.0)))
    if pb is not None and pb > 0:
        v_parts.append(max(-1.0, min(1.0, (4.5 - pb) / 4.0)))

    q_score = round(sum(q_parts) / len(q_parts), 4) if q_parts else None
    v_score = round(sum(v_parts) / len(v_parts), 4) if v_parts else None
    return {"quality_score": q_score, "value_score": v_score}


def fetch_indian_fundamentals(
    symbol: str,
    *,
    allow_network: bool = True,
    max_age_hours: float = 168.0,
) -> dict[str, Any]:
    """Fetch real NSE fundamentals (ROE, D/E, Earnings Growth, Revision, P/E, P/B) via Yahoo Finance."""
    sym_u = str(symbol).strip().upper()
    with _CACHE_LOCK:
        cache = _load_json_cache(FUNDAMENTALS_CACHE_PATH)
        cached = cache.get(sym_u)
        if _is_fresh(cached, max_age_hours):
            return dict(cached)

    if not allow_network:
        return dict(cached) if cached else {"symbol": sym_u, "source": "unavailable", "quality_score": None, "value_score": None}

    try:
        import yfinance as yf

        tkr = yf.Ticker(f"{sym_u}.NS")
        info = dict(tkr.get_info() or {})
        roe_raw = _f_or_none(info.get("returnOnEquity"))
        roe_pct = round(roe_raw * 100.0, 2) if roe_raw is not None else None
        de_raw = _f_or_none(info.get("debtToEquity"))
        # yfinance reports debtToEquity in % (e.g. 42.5 means 0.425x)
        debt_to_eq = round(de_raw / 100.0, 3) if de_raw is not None else None
        eg_raw = _f_or_none(info.get("earningsGrowth")) or _f_or_none(info.get("earningsQuarterlyGrowth"))
        eg_pct = round(eg_raw * 100.0, 2) if eg_raw is not None else None
        rg_raw = _f_or_none(info.get("revenueGrowth"))
        rg_pct = round(rg_raw * 100.0, 2) if rg_raw is not None else None
        opm_raw = _f_or_none(info.get("operatingMargins"))
        opm_pct = round(opm_raw * 100.0, 2) if opm_raw is not None else None
        pe = _f_or_none(info.get("trailingPE")) or _f_or_none(info.get("forwardPE"))
        pb = _f_or_none(info.get("priceToBook"))
        fwd_eps = _f_or_none(info.get("forwardEps"))
        trl_eps = _f_or_none(info.get("trailingEps"))
        rev_proxy = (
            round(((fwd_eps - trl_eps) / abs(trl_eps)) * 100.0, 2)
            if (fwd_eps is not None and trl_eps is not None and abs(trl_eps) > 1e-6)
            else eg_pct
        )
        ins_raw = _f_or_none(info.get("heldPercentInsiders"))
        promoter_pct = round(ins_raw * 100.0, 2) if ins_raw is not None else None

        rec: dict[str, Any] = {
            "symbol": sym_u,
            "source": "yfinance_nse",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "roe_pct": roe_pct,
            "debt_to_equity": debt_to_eq,
            "earnings_growth_pct": eg_pct,
            "revenue_growth_pct": rg_pct,
            "operating_margin_pct": opm_pct,
            "pe_ratio": round(pe, 2) if pe is not None else None,
            "pb_ratio": round(pb, 2) if pb is not None else None,
            "earnings_revision_pct": rev_proxy,
            "promoter_holding_pct": promoter_pct,
        }
        rec.update(compute_quality_value_scores(rec))
        with _CACHE_LOCK:
            cache = _load_json_cache(FUNDAMENTALS_CACHE_PATH)
            cache[sym_u] = rec
            _save_json_cache(FUNDAMENTALS_CACHE_PATH, cache)
        return rec
    except Exception as exc:
        logger.debug("Fundamentals lookup unavailable for %s: %s", sym_u, exc)
        return dict(cached) if cached else {"symbol": sym_u, "source": "unavailable", "quality_score": None, "value_score": None}


def evaluate_calendar_window(
    earnings_dates: list[dict[str, Any]] | None,
    *,
    as_of_date: date | None = None,
    blackout_sessions: int = 3,
    ex_action_date: str | None = None,
) -> dict[str, Any]:
    """Compute earnings-blackout risk flag (gap avoidance) and post-earnings drift signal."""
    ref_day = as_of_date or date.today()
    next_earn: date | None = None
    last_earn: date | None = None
    last_surprise_pct: float | None = None

    for row in earnings_dates or []:
        raw_d = str(row.get("date") or "")[:10]
        if not raw_d:
            continue
        try:
            d_val = date.fromisoformat(raw_d)
        except ValueError:
            continue
        if d_val >= ref_day:
            if next_earn is None or d_val < next_earn:
                next_earn = d_val
        else:
            if last_earn is None or d_val > last_earn:
                last_earn = d_val
                last_surprise_pct = _f_or_none(row.get("surprise_pct"))

    def _biz_days_between(d1: date, d2: date) -> int:
        if d2 <= d1:
            return 0
        cnt = 0
        cur = d1
        while cur < d2:
            cur += timedelta(days=1)
            if cur.weekday() < 5:
                cnt += 1
        return cnt

    sessions_to_next = _biz_days_between(ref_day, next_earn) if next_earn else None
    sessions_since_last = _biz_days_between(last_earn, ref_day) if last_earn else None

    ex_blackout = False
    if ex_action_date:
        try:
            ex_d = date.fromisoformat(str(ex_action_date)[:10])
            if ex_d >= ref_day and 0 <= _biz_days_between(ref_day, ex_d) <= 2:
                ex_blackout = True
        except ValueError:
            pass

    earnings_blackout = bool(
        (sessions_to_next is not None and 0 <= sessions_to_next <= int(blackout_sessions))
        or ex_blackout
    )

    pead_signal = 0.0
    if sessions_since_last is not None and 1 <= sessions_since_last <= 20 and last_surprise_pct is not None:
        decay = max(0.0, 1.0 - (sessions_since_last - 1) / 20.0)
        pead_signal = round(max(-1.0, min(1.0, last_surprise_pct / 20.0)) * decay, 4)

    return {
        "next_earnings_date": next_earn.isoformat() if next_earn else None,
        "sessions_to_next_earnings": sessions_to_next,
        "last_earnings_date": last_earn.isoformat() if last_earn else None,
        "sessions_since_earnings": sessions_since_last,
        "last_eps_surprise_pct": last_surprise_pct,
        "earnings_blackout": earnings_blackout,
        "corp_action_blackout": ex_blackout,
        "post_earnings_drift_signal": pead_signal,
    }


def fetch_corporate_calendar(
    symbol: str,
    *,
    as_of_date: date | None = None,
    blackout_sessions: int = 3,
    allow_network: bool = True,
    max_age_hours: float = 24.0,
) -> dict[str, Any]:
    """Fetch earnings & corporate-action calendar for NSE stock to flag pre-results blackout + PEAD."""
    sym_u = str(symbol).strip().upper()
    with _CACHE_LOCK:
        cache = _load_json_cache(CALENDAR_CACHE_PATH)
        cached = cache.get(sym_u)
        if _is_fresh(cached, max_age_hours):
            parsed = evaluate_calendar_window(
                cached.get("earnings_dates"),
                as_of_date=as_of_date,
                blackout_sessions=blackout_sessions,
                ex_action_date=cached.get("ex_dividend_date"),
            )
            return {**cached, **parsed}

    if not allow_network:
        if cached:
            parsed = evaluate_calendar_window(
                cached.get("earnings_dates"),
                as_of_date=as_of_date,
                blackout_sessions=blackout_sessions,
                ex_action_date=cached.get("ex_dividend_date"),
            )
            return {**cached, **parsed}
        return {"symbol": sym_u, **evaluate_calendar_window([], as_of_date=as_of_date, blackout_sessions=blackout_sessions)}

    try:
        import yfinance as yf

        tkr = yf.Ticker(f"{sym_u}.NS")
        earn_rows: list[dict[str, Any]] = []
        ed = tkr.get_earnings_dates(limit=8)
        if ed is not None and not ed.empty:
            for idx_ts, r in ed.iterrows():
                surp = _f_or_none(r.get("Surprise(%)")) if hasattr(r, "get") else None
                earn_rows.append({"date": str(idx_ts)[:10], "surprise_pct": surp})

        ex_div_s: str | None = None
        cal = tkr.calendar
        if isinstance(cal, dict):
            ex_d = cal.get("Ex-Dividend Date")
            if ex_d is not None:
                ex_div_s = str(ex_d)[:10]

        payload = {
            "symbol": sym_u,
            "source": "yfinance_nse_calendar",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "earnings_dates": earn_rows,
            "ex_dividend_date": ex_div_s,
        }
        with _CACHE_LOCK:
            cache = _load_json_cache(CALENDAR_CACHE_PATH)
            cache[sym_u] = payload
            _save_json_cache(CALENDAR_CACHE_PATH, cache)
        parsed = evaluate_calendar_window(
            earn_rows, as_of_date=as_of_date, blackout_sessions=blackout_sessions, ex_action_date=ex_div_s,
        )
        return {**payload, **parsed}
    except Exception as exc:
        logger.debug("Corporate calendar unavailable for %s: %s", sym_u, exc)
        return {"symbol": sym_u, **evaluate_calendar_window(cached.get("earnings_dates") if cached else [], as_of_date=as_of_date, blackout_sessions=blackout_sessions)}


def _create_nse_client() -> httpx.Client:
    client = httpx.Client(headers=_NSE_HEADERS, timeout=8.0, follow_redirects=True)
    try:
        client.get("https://www.nseindia.in/")
    except Exception:
        pass
    return client


def fetch_nse_delivery_and_deals(
    symbol: str,
    *,
    allow_network: bool = True,
    max_age_hours: float = 4.0,
) -> dict[str, Any]:
    """Fetch live NSE delivery percentage, bulk/block deal net flow, F&O rollover/PCR & promoter pledge risk."""
    sym_u = str(symbol).strip().upper()
    with _CACHE_LOCK:
        cache = _load_json_cache(NSE_MICRO_CACHE_PATH)
        cached = cache.get(sym_u)
        if _is_fresh(cached, max_age_hours):
            return dict(cached)

    if not allow_network:
        return dict(cached) if cached else {
            "symbol": sym_u,
            "delivery_pct": None,
            "bulk_block_net_qty": 0,
            "fo_eligible": sym_u in FO_ELIGIBLE_SYMBOLS,
            "stock_pcr": None,
            "rollover_pct": None,
            "promoter_pledge_pct": None,
            "net_insider_change_pct": None,
            "risk_veto": False,
            "risk_reasons": [],
            "source": "unavailable",
        }

    delivery_pct: float | None = None
    bulk_net_qty = 0
    stock_pcr: float | None = None
    rollover_pct: float | None = None
    total_fo_oi: float | None = None
    pledge_pct: float | None = None
    insider_net_pct: float | None = None

    try:
        with _create_nse_client() as client:
            # 1. NSE Trade Info -> exact security delivery %
            r_ti = client.get(
                "https://www.nseindia.in/api/quote-equity",
                params={"symbol": sym_u, "section": "trade_info"},
            )
            if r_ti.status_code == 200:
                dp = (r_ti.json().get("securityWiseDP") or {})
                delivery_pct = _f_or_none(dp.get("deliveryToTradedQuantity"))

            # 2. NSE Bulk & Block deals -> real institutional accumulation/distribution
            r_ld = client.get("https://www.nseindia.in/api/snapshot-capital-market-largedeal")
            if r_ld.status_code == 200:
                ld_json = r_ld.json()
                for bucket in ("BULK_DEALS_DATA", "BLOCK_DEALS_DATA"):
                    for row in ld_json.get(bucket) or []:
                        if str(row.get("symbol") or "").strip().upper() == sym_u:
                            q_val = _f_or_none(row.get("qty") or row.get("quantity")) or 0.0
                            side = str(row.get("buySell") or row.get("dealType") or "").upper()
                            bulk_net_qty += int(q_val) if "BUY" in side else (-int(q_val) if "SELL" in side else 0)

            # 3. NSE Equity Derivatives -> Near vs Next month Open Interest rollover % & Stock PCR
            if sym_u in FO_ELIGIBLE_SYMBOLS:
                r_fo = client.get("https://www.nseindia.in/api/quote-derivative", params={"symbol": sym_u})
                if r_fo.status_code == 200:
                    fo_json = r_fo.json()
                    stocks = fo_json.get("stocks") or []
                    fut_by_exp: dict[str, float] = {}
                    ce_oi = pe_oi = 0.0
                    for item in stocks:
                        md = item.get("metadata") or {}
                        mkt = item.get("marketDeptOrderBook") or {}
                        ti = (mkt.get("tradeInfo") or {})
                        oi = float(ti.get("openInterest") or 0.0)
                        inst = str(md.get("instrumentType") or "").upper()
                        opt_t = str(md.get("optionType") or "").upper()
                        exp = str(md.get("expiryDate") or "")
                        if "FUT" in inst and exp:
                            fut_by_exp[exp] = fut_by_exp.get(exp, 0.0) + oi
                        elif opt_t == "CE":
                            ce_oi += oi
                        elif opt_t == "PE":
                            pe_oi += oi
                    if ce_oi > 0:
                        stock_pcr = round(pe_oi / ce_oi, 3)
                    exps = sorted(fut_by_exp.keys(), key=lambda s: pd.to_datetime(s, errors="coerce"))
                    if len(exps) >= 2:
                        near_oi = fut_by_exp[exps[0]]
                        next_oi = fut_by_exp[exps[1]]
                        if near_oi + next_oi > 0:
                            rollover_pct = round(next_oi / (near_oi + next_oi) * 100.0, 2)
                            total_fo_oi = round(near_oi + next_oi, 0)

            # 4. Promoter pledging & SAST/PIT insider disclosures (STRICTLY RISK FILTER ONLY)
            r_sh = client.get(
                "https://www.nseindia.in/api/corporate-share-holdings-master",
                params={"index": "equities", "symbol": sym_u},
            )
            if r_sh.status_code == 200 and isinstance(r_sh.json(), list) and r_sh.json():
                latest_sh = r_sh.json()[0]
                pledge_pct = _f_or_none(latest_sh.get("pr_and_prgrp_pledge") or latest_sh.get("pledge"))

            r_pit = client.get(
                "https://www.nseindia.in/api/corporates-pit",
                params={"index": "equities", "symbol": sym_u},
            )
            if r_pit.status_code == 200:
                pit_rows = (r_pit.json().get("data") or [])[:15]
                net_pct = 0.0
                for pr in pit_rows:
                    sec_chg = _f_or_none(pr.get("afterAcqSharesPer"))
                    before_chg = _f_or_none(pr.get("befAcqSharesPer"))
                    if sec_chg is not None and before_chg is not None:
                        net_pct += (sec_chg - before_chg)
                if pit_rows:
                    insider_net_pct = round(net_pct, 3)
    except Exception as exc:
        logger.debug("NSE microstructure lookup unavailable for %s: %s", sym_u, exc)

    risk_reasons: list[str] = []
    if pledge_pct is not None and pledge_pct >= 15.0:
        risk_reasons.append(f"High promoter pledge {pledge_pct:.1f}% (>=15% limit)")
    if insider_net_pct is not None and insider_net_pct <= -0.50:
        risk_reasons.append(f"Heavy insider/promoter net disposal {insider_net_pct:.2f}%")

    rec = {
        "symbol": sym_u,
        "source": "nse_india_live",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "delivery_pct": round(delivery_pct, 2) if delivery_pct is not None else None,
        "bulk_block_net_qty": bulk_net_qty,
        "fo_eligible": sym_u in FO_ELIGIBLE_SYMBOLS,
        "stock_pcr": stock_pcr,
        "rollover_pct": rollover_pct,
        "total_fo_oi": total_fo_oi,
        "promoter_pledge_pct": pledge_pct,
        "net_insider_change_pct": insider_net_pct,
        "risk_veto": len(risk_reasons) > 0,
        "risk_reasons": risk_reasons,
    }
    with _CACHE_LOCK:
        cache = _load_json_cache(NSE_MICRO_CACHE_PATH)
        cache[sym_u] = rec
        _save_json_cache(NSE_MICRO_CACHE_PATH, cache)
    return rec


def fetch_market_context_flows(
    *,
    allow_network: bool = True,
    max_age_hours: float = 4.0,
) -> dict[str, Any]:
    """Fetch NSE FII/DII cash flows + NSE Sectoral Index Relative Strength vs Nifty 50."""
    with _CACHE_LOCK:
        cache = _load_json_cache(MARKET_CONTEXT_CACHE_PATH)
        if _is_fresh(cache, max_age_hours):
            return dict(cache)

    fii_net_cr: float | None = None
    dii_net_cr: float | None = None
    india_vix: float | None = None
    flow_date: str | None = None
    sector_strength: dict[str, float] = {}

    if allow_network:
        try:
            with httpx.Client(headers=_NSE_HEADERS, timeout=8.0, follow_redirects=True) as client:
                resp = client.get("https://www.nseindia.in/api/fiidiiTradeReact")
                if resp.status_code == 200:
                    rows = resp.json()
                    if isinstance(rows, list):
                        for r in rows:
                            cat = str(r.get("category") or "").upper()
                            net_v = _f_or_none(str(r.get("netValue") or "").replace(",", ""))
                            flow_date = str(r.get("date") or flow_date or "")
                            if "FII" in cat or "FPI" in cat:
                                fii_net_cr = net_v
                            elif "DII" in cat:
                                dii_net_cr = net_v
        except Exception as exc:
            logger.debug("NSE FII/DII flow unavailable: %s", exc)

        try:
            import yfinance as yf

            tickers = ["^NSEI", "^INDIAVIX", *SECTOR_INDEX_TICKERS.values()]
            df = yf.download(tickers, period="4mo", interval="1d", progress=False, threads=False, auto_adjust=True)
            if df is not None and not df.empty:
                close_df = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df
                if "^INDIAVIX" in close_df.columns and not close_df["^INDIAVIX"].dropna().empty:
                    india_vix = round(float(close_df["^INDIAVIX"].dropna().iloc[-1]), 2)
                if "^NSEI" in close_df.columns and len(close_df["^NSEI"].dropna()) >= 21:
                    nifty_s = close_df["^NSEI"].dropna()
                    nifty_20 = (float(nifty_s.iloc[-1]) / float(nifty_s.iloc[-21]) - 1.0) * 100.0
                    for sec_name, yf_sym in SECTOR_INDEX_TICKERS.items():
                        if yf_sym in close_df.columns:
                            sec_s = close_df[yf_sym].dropna()
                            if len(sec_s) >= 21 and float(sec_s.iloc[-21]) > 0:
                                sec_20 = (float(sec_s.iloc[-1]) / float(sec_s.iloc[-21]) - 1.0) * 100.0
                                sector_strength[sec_name] = round(sec_20 - nifty_20, 2)
        except Exception as exc:
            logger.debug("Sector index strength / India VIX download skipped: %s", exc)

    if india_vix is None:
        india_vix = _f_or_none(cache.get("india_vix"))

    vix_regime = (
        "HIGH_STRESS" if (india_vix is not None and india_vix >= 24.0)
        else ("ELEVATED" if (india_vix is not None and india_vix >= 18.0)
              else ("NORMAL" if india_vix is not None else "UNKNOWN"))
    )

    inst_net = (
        round(float(fii_net_cr or 0.0) + float(dii_net_cr or 0.0), 2)
        if (fii_net_cr is not None or dii_net_cr is not None)
        else None
    )
    out = {
        "fetched_at": datetime.now(timezone.utc).isoformat() if allow_network else (cache.get("fetched_at") if cache else None),
        "fii_net_cr": fii_net_cr if fii_net_cr is not None else cache.get("fii_net_cr"),
        "dii_net_cr": dii_net_cr if dii_net_cr is not None else cache.get("dii_net_cr"),
        "institutional_net_cr": inst_net if inst_net is not None else cache.get("institutional_net_cr"),
        "india_vix": india_vix,
        "india_vix_regime": vix_regime,
        "flow_date": flow_date or cache.get("flow_date"),
        "sector_relative_20d_pct": sector_strength or cache.get("sector_relative_20d_pct") or {},
    }
    if allow_network and (fii_net_cr is not None or india_vix is not None or sector_strength):
        _save_json_cache(MARKET_CONTEXT_CACHE_PATH, out)
    return out


def get_symbol_factor_profile(
    symbol: str,
    *,
    as_of_date: date | None = None,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Assemble combined Fundamentals/Quality, Calendar/PEAD, Delivery/Deals, F&O & Governance Risk filter."""
    sym_u = str(symbol).strip().upper()
    fund = fetch_indian_fundamentals(sym_u, allow_network=allow_network)
    cal = fetch_corporate_calendar(sym_u, as_of_date=as_of_date, allow_network=allow_network)
    micro = fetch_nse_delivery_and_deals(sym_u, allow_network=allow_network)
    mkt = fetch_market_context_flows(allow_network=allow_network)

    sector = SYMBOL_SECTORS.get(sym_u, "OTHER")
    sec_rel_20 = (mkt.get("sector_relative_20d_pct") or {}).get(sector)

    risk_veto = bool(micro.get("risk_veto", False) or cal.get("earnings_blackout", False))
    risk_reasons = list(micro.get("risk_reasons") or [])
    if cal.get("corp_action_blackout"):
        risk_reasons.append(f"Upcoming ex-dividend / corporate action on {cal.get('ex_dividend_date')} (gap risk blackout)")
    elif cal.get("earnings_blackout"):
        risk_reasons.append(f"Upcoming results within {cal.get('sessions_to_next_earnings')} trading day(s) (gap risk blackout)")

    return {
        "symbol": sym_u,
        "sector": sector,
        "fundamentals": fund,
        "calendar": cal,
        "nse_microstructure": micro,
        "sector_relative_20d_pct": sec_rel_20,
        "fii_net_cr": mkt.get("fii_net_cr"),
        "dii_net_cr": mkt.get("dii_net_cr"),
        "india_vix": mkt.get("india_vix"),
        "india_vix_regime": mkt.get("india_vix_regime", "UNKNOWN"),
        "entry_risk_veto": risk_veto,
        "entry_risk_reasons": risk_reasons,
    }


def refresh_indian_factors_batch(
    symbols: list[str],
    *,
    max_symbols: int = 12,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Refresh FII/DII market flows + sector strength + India VIX and bounded symbol institutional factor caches."""
    mkt = fetch_market_context_flows(allow_network=allow_network)
    refreshed = 0
    vetoed_symbols: list[str] = []
    for sym in list(symbols)[: max(0, int(max_symbols))]:
        sym_u = str(sym).strip().upper()
        if not sym_u or sym_u == "NIFTY50":
            continue
        try:
            prof = get_symbol_factor_profile(sym_u, allow_network=allow_network)
            refreshed += 1
            if prof.get("entry_risk_veto"):
                vetoed_symbols.append(sym_u)
        except Exception as exc:
            logger.debug("Factor batch refresh skipped %s: %s", sym_u, exc)

    return {
        "symbols_refreshed": refreshed,
        "vetoed_symbols": vetoed_symbols,
        "fii_net_cr": mkt.get("fii_net_cr"),
        "dii_net_cr": mkt.get("dii_net_cr"),
        "india_vix": mkt.get("india_vix"),
        "india_vix_regime": mkt.get("india_vix_regime", "UNKNOWN"),
        "sectors_covered": len(mkt.get("sector_relative_20d_pct") or {}),
    }
