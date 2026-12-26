"""Local, point-in-time evidence for optional paper research. No order authority."""
import json
from datetime import datetime, timedelta
from functools import lru_cache
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import numpy as np

from intelligence import paper_models as pm

IST = ZoneInfo("Asia/Kolkata")


def news_index(events, as_of):
    cutoff = datetime.fromisoformat(as_of + "T15:30:00").replace(tzinfo=IST)
    index = {}
    for event in events:
        try:
            if event.get("is_simulated") is not False:
                continue
            published, retrieved = [datetime.fromisoformat(event[k].replace("Z", "+00:00"))
                                    for k in ("published_at", "retrieved_at")]
            if not cutoff - timedelta(days=30) <= published <= cutoff or not published <= retrieved <= cutoff:
                continue
            url = event.get("source_url") or ""
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username:
                continue
            symbol = event["symbol"].upper()
            headline = event["headline"].strip()[:220]
            if headline:
                index.setdefault(symbol, {})[headline] = dict(
                    headline=headline, url=url, source=parsed.hostname,
                    published=published.astimezone(IST).isoformat())
        except (TypeError, KeyError, ValueError, AttributeError):
            continue
    return {sym: sorted(d.values(), key=lambda x: x["published"], reverse=True)[:2]
            for sym, d in index.items()}


def analogues(series, as_of, count=5):
    """Compare completed setups, without overlapping subsequent outcome intervals."""
    days = sorted(d for d in series if d <= as_of)
    if len(days) < 57 or days[-1] != as_of:
        return []
    price = np.array([series[d]["close"] for d in days], float)
    volume = np.array([series[d]["volume"] for d in days], float)
    opens = np.array([series[d]["open"] for d in days], float)
    if not np.isfinite(price).all() or np.any(price <= 0):
        return []
    change = np.diff(np.log(price))
    volatility = np.lib.stride_tricks.sliding_window_view(change, 20).std(axis=1)
    avg_volume = np.lib.stride_tricks.sliding_window_view(volume, 20).mean(axis=1)[1:]
    features = np.column_stack((price[20:]/price[15:-5]-1, price[20:]/price[:-20]-1,
                                volatility, volume[20:] / np.maximum(avg_volume, 1)))
    # Keep both the setup and the 15-session outcome outside today's 20-day input.
    pool = features[:-35]
    scale = np.maximum(pool.std(axis=0), [0.005, 0.01, 0.001, 0.1])
    distances = np.linalg.norm((pool-features[-1])/scale, axis=1)
    selected, examples = [], []
    for idx in np.argsort(distances):
        i = int(idx)+20
        if not np.isfinite(distances[idx]) or opens[i+1] <= 0 or any(abs(i-j) < 15 for j in selected):
            continue
        if not np.isfinite(opens[i+1]):
            continue
        selected.append(i)
        examples.append(dict(date=days[i], through=days[i+15],
                             returns={h: round(float(100*(price[i+h]/opens[i+1]-1)), 3) for h in pm.DAYS}))
        if len(examples) >= count:
            break
    return examples


def explain(examples, h):
    if not examples:
        return "No completed historical matches."
    values = np.array([x["returns"][h] for x in examples])
    return (f"Of {len(values)} prior matches, {int((values>0).sum())} rose over {h} sessions. "
            f"Median gross return was {np.median(values):+.2f}% "
            f"(range {values.min():+.2f}% to {values.max():+.2f}%).")


@lru_cache(maxsize=1)
def research(as_of, revision, artifact_time, news_time, symbols):
    import torch
    from intelligence.paper_comparison import _features
    from intelligence.sequence_research import ARTIFACT, forecasts
    frame, candles = _features(as_of, revision)
    bundle = torch.load(ARTIFACT, map_location="cpu", weights_only=True)
    if as_of <= bundle["last_training_label"]:
        raise ValueError("Cannot score a date inside the training period")
    pred = forecasts(frame.loc[list(symbols)], bundle)
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ValueError("Invalid sequence forecast")
    try:
        articles = news_index(json.loads((pm.ROOT / "events_db.json").read_text(encoding="utf8")), as_of)
    except (OSError, ValueError):
        articles = {}
    rows = {}
    for i, symbol in enumerate(symbols):
        examples = analogues(candles[symbol], as_of)
        rows[symbol] = dict(forecasts={name: arr[i].round(4).tolist() for name, arr in pred.items()},
                            matches=examples, notes={h: explain(examples, h) for h in pm.DAYS},
                            articles=articles.get(symbol, []))
    return {"status": "ok", "as_of": as_of, "rows": rows,
            **{k: v for k, v in bundle.items() if k != "states"}}


def run_study(comparison):
    from intelligence.sequence_research import ARTIFACT
    from intelligence.swing_alpha import DAILY_CACHE_PATH
    events = pm.ROOT / "events_db.json"
    result = research(comparison["as_of"], DAILY_CACHE_PATH.stat().st_mtime_ns,
                    ARTIFACT.stat().st_mtime_ns, events.stat().st_mtime_ns if events.exists() else 0,
                    tuple(sorted(comparison["rows"])))


    # Keep an immutable per-model journal independent of the champion ledger.
    import hashlib
    from intelligence.paper_comparison import save_once
    model_id = hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()[:16]
    path = pm.ROOT / "sequence_observations" / model_id / (result["as_of"] + ".json")
    save_once(path, {"created": datetime.now(IST).isoformat(), "as_of": result["as_of"],
                     "baseline": comparison["version"],
                     "forecasts": {s: row["forecasts"] for s, row in result["rows"].items()}})
    return result
