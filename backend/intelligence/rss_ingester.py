"""Public NSE market & corporate news ingestion with word-boundary matching and catalyst scoring."""
from __future__ import annotations

import asyncio
import email.utils
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.parse import urlencode

import httpx

from intelligence.event_radar import event_radar
from services.providers.upstox_market_data import INSTRUMENT_KEYS

HARD_VETO_KEYWORDS = (
    "fraud",
    "scam",
    "insolvency",
    "bankruptcy",
    "nclt",
    "default",
    "sebi ban",
    "investigation",
    "ed raid",
    "income tax raid",
    "promoter pledg",
    "block deal",
    "earnings miss",
    "miss estimates",
    "resignation",
    "auditor resigned",
    "trading suspended",
    "delisting",
    "sanction",
)

POSITIVE_NEWS_TERMS = (
    "profit",
    "beat",
    "growth",
    "surge",
    "order win",
    "contract",
    "dividend",
    "bonus",
    "upgrade",
    "expansion",
    "buyback",
    "acquisition",
    "record high",
)

NEGATIVE_NEWS_TERMS = (
    "loss",
    "miss",
    "drop",
    "fall",
    "decline",
    "slump",
    "downgrade",
    "contraction",
    "cut",
    "penalty",
    "fine",
    "probe",
    "investigation",
    "recall",
    "delay",
)


def hard_veto_reason(headline: str) -> str | None:
    """Return matched governance/insolvency hard-veto term when present in headline."""
    h = str(headline or "").lower()
    for term in HARD_VETO_KEYWORDS:
        if term in h:
            return f"Hard veto trigger detected: {term}"
    return None


def analyze_catalyst_deterministic(
    event: dict,
    quant_context: dict | None = None,
    ml_probability: float | None = None,
) -> dict:
    """Deterministic keyword catalyst scorer replacing bloated LLM debate wrappers."""
    headline = str((event or {}).get("headline") or "").strip()
    if not headline or headline.upper() == "NO_CATALYST":
        return {
            "what_changed": "No active news catalyst.",
            "is_material": False,
            "expectation_gap": "NONE",
            "priced_in": "NONE",
            "bull_case": "Evaluated strictly on quantitative technical/swing factors.",
            "bear_case": "No material news catalyst identified.",
            "invalidation_risk": "Adverse sector or index volatility.",
            "meta_confidence": 0.5,
            "quant_alignment": "NEUTRAL",
            "sentiment_label": "NEUTRAL",
            "impact_score": 0.0,
            "edge_exceeds_costs": False,
            "final_decision": "NO_TRADE",
        }

    veto = hard_veto_reason(headline)
    if veto:
        return {
            "what_changed": headline,
            "is_material": True,
            "expectation_gap": "HIGH",
            "priced_in": "NONE",
            "bull_case": "Blocked by hard governance/insolvency veto.",
            "bear_case": veto,
            "invalidation_risk": veto,
            "meta_confidence": 0.95,
            "quant_alignment": "CONTRADICTS",
            "sentiment_label": "NEGATIVE",
            "impact_score": 1.0,
            "edge_exceeds_costs": False,
            "final_decision": "NO_TRADE",
        }

    h_low = headline.lower()
    pos_hits = sum(1 for kw in POSITIVE_NEWS_TERMS if kw in h_low)
    neg_hits = sum(1 for kw in NEGATIVE_NEWS_TERMS if kw in h_low)
    direction = str((quant_context or {}).get("candidate_direction") or "LONG").upper()
    rsi_val = float((quant_context or {}).get("rsi", (quant_context or {}).get("rsi14", 50.0)) or 50.0)
    ret20_val = float((quant_context or {}).get("return_20", (quant_context or {}).get("ret_20", 0.0)) or 0.0)

    if pos_hits > neg_hits:
        sentiment = "POSITIVE"
        impact = min(0.9, 0.35 + 0.15 * pos_hits)
        alignment = "SUPPORTS" if direction == "LONG" else "CONTRADICTS"
    elif neg_hits > pos_hits:
        sentiment = "NEGATIVE"
        impact = min(0.9, 0.35 + 0.15 * neg_hits)
        alignment = "CONTRADICTS" if direction == "LONG" else "SUPPORTS"
    else:
        sentiment = "NEUTRAL"
        impact = 0.0
        alignment = "NEUTRAL"

    final_dec = "TRADE" if alignment == "SUPPORTS" else "NO_TRADE"
    priced_in = "HIGHLY" if (rsi_val > 75.0 or ret20_val > 15.0) else ("PARTIALLY" if (pos_hits or neg_hits) else "NONE")
    return {
        "what_changed": headline,
        "is_material": pos_hits > 0 or neg_hits > 0,
        "expectation_gap": "MODERATE" if (pos_hits or neg_hits) else "NONE",
        "priced_in": priced_in,
        "bull_case": headline if sentiment == "POSITIVE" else "Quantitative signal only.",
        "bear_case": headline if sentiment == "NEGATIVE" else "Standard execution risk.",
        "invalidation_risk": "Follow-through fails on earnings/sector guidance.",
        "meta_confidence": round(0.5 + 0.2 * impact, 2),
        "quant_alignment": alignment,
        "sentiment_label": sentiment,
        "impact_score": round(impact, 2),
        "edge_exceeds_costs": bool(final_dec == "TRADE"),
        "final_decision": final_dec,
    }


def fetch_live_headlines(symbol: str, limit: int = 6) -> list[dict]:
    """Fetch recent Yahoo RSS headlines for an NSE ticker without requiring LLM calls."""
    import os
    import urllib.request

    if os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    sym_u = str(symbol or "").strip().upper()
    if not sym_u:
        return []
    yahoo_sym = f"{YAHOO_TICKER_OVERRIDES.get(sym_u, sym_u)}.NS"
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={yahoo_sym}&region=IN&lang=en-IN"
    items: list[dict] = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall(".//item")[: max(1, int(limit))]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                items.append({"headline": title, "published_at": pub, "source": "YahooRSS"})
    except Exception:
        return []
    return items


def fetch_live_news(symbol: str) -> str:
    """Return latest headline string or 'NO_CATALYST'."""
    items = fetch_live_headlines(symbol, limit=1)
    return str(items[0]["headline"]) if items else "NO_CATALYST"


def score_headlines_sentiment(headlines: list[dict], symbol: str = "") -> dict:
    """Compute bounded [-1, +1] deterministic sentiment score and hard_veto flag."""
    if not headlines:
        return {
            "symbol": symbol,
            "score": 0.0,
            "sentiment": "NEUTRAL",
            "headline": "NO_CATALYST",
            "headlines_count": 0,
            "material_count": 0,
            "hard_veto": False,
        }
    scores: list[float] = []
    material = 0
    vetoed = False
    for item in headlines:
        hl = str(item.get("headline") or "").strip()
        if not hl or hl.upper() == "NO_CATALYST":
            continue
        det = analyze_catalyst_deterministic({"headline": hl}, {"candidate_direction": "LONG"})
        if hard_veto_reason(hl):
            vetoed = True
        if det["is_material"]:
            material += 1
        lbl = det["sentiment_label"]
        imp = float(det["impact_score"])
        scores.append(imp if lbl == "POSITIVE" else (-imp if lbl == "NEGATIVE" else 0.0))

    avg_score = round(max(-1.0, min(1.0, sum(scores) / len(scores))), 3) if scores else 0.0
    if vetoed or avg_score < -0.15:
        sent_lbl = "NEGATIVE"
    elif avg_score > 0.15:
        sent_lbl = "POSITIVE"
    else:
        sent_lbl = "NEUTRAL"
    return {
        "symbol": symbol,
        "score": avg_score,
        "sentiment": sent_lbl,
        "headline": str(headlines[0].get("headline") or "NO_CATALYST"),
        "headlines_count": len(headlines),
        "material_count": material,
        "hard_veto": vetoed,
    }

WATCHLIST = list(dict.fromkeys(symbol for symbol in INSTRUMENT_KEYS if symbol != "ZOMATO"))
YAHOO_TICKER_OVERRIDES = {"ETERNAL": "ZOMATO"}
AMBIGUOUS_TICKERS = {
    "ABB",
    "BEL",
    "DLF",
    "GAIL",
    "HAL",
    "ITC",
    "LT",
    "PNB",
    "TCS",
    "VBL",
}

COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "RELIANCE": ("reliance industries", "jio", "mukesh ambani"),
    "INFY": ("infosys",),
    "TCS": ("tata consultancy services",),
    "SBIN": ("state bank of india", "sbi"),
    "ETERNAL": ("zomato", "eternal", "blinkit"),
    "ITC": ("itc ltd", "itc limited"),
    "ICICIBANK": ("icici bank",),
    "WIPRO": ("wipro",),
    "HDFCBANK": ("hdfc bank",),
    "BAJFINANCE": ("bajaj finance",),
    "TECHM": ("tech mahindra",),
    "COALINDIA": ("coal india",),
    "ADANIPORTS": ("adani ports",),
    "NESTLEIND": ("nestle india",),
    "SUNPHARMA": ("sun pharma", "sun pharmaceutical"),
    "LT": ("larsen & toubro", "larsen and toubro", "l&t"),
    "HAL": ("hindustan aeronautics",),
    "TRENT": ("trent ltd", "trent limited", "westside"),
    "MARUTI": ("maruti suzuki",),
    "AXISBANK": ("axis bank",),
    "BEL": ("bharat electronics",),
    "ABB": ("abb india", "abb limited"),
    "DLF": ("dlf limited", "dlf homes"),
    "GAIL": ("gail india",),
    "PNB": ("punjab national bank",),
    "VBL": ("varun beverages",),
    "HAVELLS": ("havells india",),
    "PIDILITIND": ("pidilite industries", "fevicol"),
    "BHEL": ("bharat heavy electricals",),
    "BAJAJFINSV": ("bajaj finserv",),
    "HCLTECH": ("hcl technologies", "hcl tech"),
    "KOTAKBANK": ("kotak mahindra bank", "kotak bank"),
    "BAJAJ-AUTO": ("bajaj auto",),
    "EICHERMOT": ("eicher motors", "royal enfield"),
    "HEROMOTOCO": ("hero motocorp",),
    "TVSMOTOR": ("tvs motor",),
    "M&M": ("mahindra & mahindra", "mahindra and mahindra"),
    "NTPC": ("ntpc limited", "ntpc ltd"),
    "POWERGRID": ("power grid", "powergrid"),
    "ONGC": ("oil and natural gas",),
    "TATAPOWER": ("tata power",),
    "INDIGO": ("interglobe aviation", "indigo airlines"),
    "SIEMENS": ("siemens india", "siemens ltd"),
    "PERSISTENT": ("persistent systems",),
    "COFORGE": ("coforge",),
    "LTIM": ("ltimindtree", "l&t infotech"),
    "SHRIRAMFIN": ("shriram finance",),
    "CHOLAFIN": ("cholamandalam",),
    "BANKBARODA": ("bank of baroda",),
    "DIVISLAB": ("divi's laboratories", "divis lab"),
    "DRREDDY": ("dr reddy", "dr. reddy"),
    "CIPLA": ("cipla",),
    "LUPIN": ("lupin ltd", "lupin limited"),
    "APOLLOHOSP": ("apollo hospitals",),
    "TORNTPHARM": ("torrent pharma", "torrent pharmaceuticals"),
    "ASIANPAINT": ("asian paints",),
    "TITAN": ("titan company",),
    "BRITANNIA": ("britannia industries",),
    "HINDUNILVR": ("hindustan unilever", "hul"),
    "GODREJCP": ("godrej consumer",),
    "DABUR": ("dabur india",),
    "COLPAL": ("colgate palmolive", "colgate-palmolive"),
    "TATASTEEL": ("tata steel",),
    "JSWSTEEL": ("jsw steel",),
    "ULTRACEMCO": ("ultratech cement",),
    "GRASIM": ("grasim industries",),
}

NOISE_TERMS = (
    "litecoin", "bitcoin", "ethereum", "dogecoin", "cardano", "solana",
    "stellar", "chainlink", "altcoin", "memecoin", "shiba inu",
    "xrp", "ripple", "binance", "coinbase", "cryptocurrency", "crypto rally",
)
MACRO_TERMS = (
    "reserve bank of india",
    "rbi",
    "sebi",
    "consumer price index",
    "cpi inflation",
    "inflation data",
    "monetary policy",
    "repo rate",
    "india vix",
    "nifty 50",
)

logger = logging.getLogger(__name__)


def _match_nse_symbols(headline: str) -> list[str]:
    """Match headline to NSE equity tickers using strict word boundaries and company aliases."""
    low = headline.lower()
    if any(noise in low for noise in NOISE_TERMS):
        return []

    matched: list[str] = []
    for sym in WATCHLIST:
        aliases = COMPANY_ALIASES.get(sym, ())
        alias_match = any(re.search(rf"\b{re.escape(alias)}\b", low) for alias in aliases)
        if alias_match:
            matched.append(sym)
            continue
        if sym in AMBIGUOUS_TICKERS:
            continue
        if re.search(rf"\b{re.escape(sym.lower())}\b", low):
            matched.append(sym)
    return matched


def _feed_urls(symbols: list[str], chunk_size: int = 8) -> list[str]:
    tickers = [
        f"{YAHOO_TICKER_OVERRIDES.get(symbol, symbol)}.NS"
        for symbol in symbols
    ]
    if tickers:
        tickers.append("^NSEI")
    return [
        "https://feeds.finance.yahoo.com/rss/2.0/headline?"
        + urlencode({"s": ",".join(tickers[index : index + chunk_size])})
        for index in range(0, len(tickers), chunk_size)
    ]


async def ingest_public_news():
    """
    Fetch real public news for tracked NSE leaders + NIFTY50 macro from Yahoo Finance RSS,
    attribute cleanly using word boundaries, and score sentiment/vetoes via AI Debate.
    """
    try:
        event_radar.purge_noise_events(NOISE_TERMS)
        async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            semaphore = asyncio.Semaphore(3)

            async def fetch(url: str) -> bytes | None:
                async with semaphore:
                    try:
                        response = await client.get(url)
                        response.raise_for_status()
                        return response.content
                    except httpx.HTTPError as exc:
                        logger.warning("NSE Yahoo RSS request failed: %s", exc)
                        return None

            feeds = await asyncio.gather(*(fetch(url) for url in _feed_urls(WATCHLIST)))

        new_events = 0
        llm_budget = 3
        seen_items: set[tuple[str, str, str]] = set()
        for content in feeds:
            if not content:
                continue
            try:
                root = ET.fromstring(content)
            except ET.ParseError as exc:
                logger.warning("NSE Yahoo RSS feed returned invalid XML: %s", exc)
                continue
            channel = root.find("channel")
            if channel is None:
                continue

            for item in channel.findall("item"):
                title = item.findtext("title", default="").strip()
                link = item.findtext("link", default="").strip()
                pub_date = item.findtext("pubDate", default="").strip()
                if not title:
                    continue
                dedupe_key = (title, link, pub_date)
                if dedupe_key in seen_items:
                    continue
                seen_items.add(dedupe_key)

                matched_symbols = _match_nse_symbols(title)
                matched_macro = any(
                    re.search(rf"\b{re.escape(term)}\b", title, flags=re.IGNORECASE)
                    for term in MACRO_TERMS
                )
                if not matched_symbols and not matched_macro:
                    continue

                try:
                    dt_tuple = email.utils.parsedate_tz(pub_date)
                    dt_pub = (
                        datetime(*dt_tuple[:6], tzinfo=timezone.utc)
                        if dt_tuple
                        else datetime.now(timezone.utc)
                    )
                except (TypeError, ValueError, OverflowError):
                    dt_pub = datetime.now(timezone.utc)
                iso_pub_date = dt_pub.isoformat()

                retrieved_dt = datetime.now(timezone.utc)
                delta = (retrieved_dt - dt_pub).total_seconds()
                if delta < 0:
                    availability_type = "UNKNOWN"
                elif delta <= 3600:
                    availability_type = "HISTORICAL_VERIFIED"
                else:
                    availability_type = "CURRENTLY_RETRIEVED_HISTORICAL"
                available_at = retrieved_dt.isoformat()
                event_symbols = list(matched_symbols)
                if matched_macro:
                    event_symbols.append("NIFTY50")

                for sym in event_symbols:
                    added = event_radar.add_event(
                        symbol=sym,
                        event_type="macro_news" if sym == "NIFTY50" else "public_news",
                        source="Yahoo Finance",
                        source_url=link,
                        headline=title,
                        published_at=iso_pub_date,
                        credibility=0.85,
                        is_simulated=False,
                    )
                    if added:
                        veto_msg = hard_veto_reason(title)
                        scored = analyze_catalyst_deterministic(
                            added, {"candidate_direction": "LONG"}, ml_probability=0.55
                        )
                        event_radar.update_event(added["event_id"], {
                            "available_at": available_at,
                            "availability_type": availability_type,
                            "sentiment_label": scored.get("sentiment_label", "NEUTRAL"),
                            "impact_score": scored.get("impact_score", 0.0),
                            "expectation_gap": scored.get("expectation_gap", "LOW"),
                            "priced_in": scored.get("priced_in", "PARTIALLY"),
                            "financial_impact": scored.get("sentiment_label", "NEUTRAL"),
                            "final_decision": scored.get("final_decision", "WATCH"),
                            "bull_case": scored.get("bull_case", ""),
                            "bear_case": scored.get("bear_case", ""),
                            "what_changed": scored.get("what_changed", ""),
                            "vetoed": bool(veto_msg),
                            "status": "ANALYZED",
                        })
                        new_events += 1

        return new_events
    except (httpx.HTTPError, ET.ParseError, OSError) as exc:
        logger.exception("NSE public-news ingestion failed: %s", exc)
        return 0


if __name__ == "__main__":
    asyncio.run(ingest_public_news())
