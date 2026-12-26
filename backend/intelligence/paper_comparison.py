"""Forward-only, read-only comparison for the paper coordinator.

The champion alone places trades. Archive a paired observation once per
completed signal day and model pair. Later reviews cannot rewrite history.
"""
import hashlib
import json
import os
from datetime import datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from intelligence import paper_models as pm
from intelligence import swing_alpha as sa

IST = ZoneInfo("Asia/Kolkata")
ARCHIVE = pm.ROOT / "paper_comparisons"
MIN_PERIODS = 10


def specialists(row, review, features):
    """Signed, bounded context for ranking only. Missing sources abstain."""
    quality = [row[k] for k in ("quality_score", "value_score") if row.get(k) is not None]
    flows = [row[k] for k in ("fii_net_cr", "dii_net_cr") if row.get(k) is not None]
    team = review.get("specialists", {})
    return {
        "technical": round(float(np.tanh(features.ret_20 / 10)), 4),
        "fundamental": round(float(np.mean(quality)), 4) if quality else None,
        "news": team.get("news"),
        "options": team.get("options"),
        "sector": round(float(np.tanh((features.ret_20 - features.sector_rel_mom_20 - features.mkt_ret_20) / 8)), 4),
        "institutional": round(float(np.tanh(sum(flows)/5000)), 4) if flows else None,
        "volume": round(float(np.tanh(features.vol_ratio - 1) * np.sign(features.ret_1)), 4),
    }


def save_once(path, doc):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def learn(history, candles, ledger, cost):
    """Resolve forecasts against next open and horizon close. Use all stocks for learning."""
    filled = {(p["symbol"], pd.Timestamp(p.get("filled_at") or t["entry_date"]).tz_convert(IST).date())
              for t in ledger.get("tranches", []) for p in t["positions"] if p.get("entry_order_id")}
    past = {}
    periods = {"champion": [], "challenger": []}
    counts = dict(winning_entries=0, losing_entries=0, missed_gains=0, avoided_losses=0)
    through = ""
    days = sorted(candles.get("NIFTY50", {}))
    for snap in sorted(history, key=lambda x: x["as_of"]):
        future = [day for day in days if day > snap["as_of"]]
        if not future or future[0] < snap["earliest_entry"]:
            continue
        actual = {}
        for symbol, row in snap["rows"].items():
            series = candles.get(symbol, {})
            if future[0] not in series:
                continue
            opened = series[future[0]]["open"]
            if opened <= 0:
                continue
            for h in pm.DAYS:
                if len(future) < h or future[h-1] not in series:
                    continue
                change = (series[future[h-1]]["close"] / opened - 1) * 100
                key = (snap["regime"], h)
                past.setdefault(key, []).append((change, row["models"][str(h)], row["context"]))
                if h == 15:
                    actual[symbol] = change - cost
                    entered = (symbol, pd.Timestamp(future[0]).date()) in filled
                    if entered:
                        counts["winning_entries" if change > cost else "losing_entries"] += 1
                    else:
                        counts["missed_gains" if change > cost else "avoided_losses"] += 1
        if len(actual) != len(snap["rows"]) or future[0] <= through:
            continue
        # Equal top-five baskets on identical, non-overlapping periods, including misses.
        for name in periods:
            picks = sorted(actual, key=lambda s: snap["rows"][s][name], reverse=True)[:5]
            periods[name].append(float(np.mean([actual[s] for s in picks])))
        through = future[14]
    stats = {name: pm.performance(values) for name, values in periods.items()}
    return past, stats, counts


def adaptive(base, observations):
    if not observations:
        return base
    data = observations[-3300:]
    y, forecasts, _ = zip(*data)
    factor = min(.6, len(data)/3300)
    return {**base, "weights": (1-factor)*base["weights"] + factor*pm.weights(y, np.asarray(forecasts))}


def context_weights(observations, keys):
    # Bounded tilt from realized, cross-sectional predictive correlations.
    weights = {}
    for key in keys:
        pairs = [(r, c[key]) for r, _, c in observations[-3300:] if c.get(key) is not None]
        w = 1.
        if len(pairs) >= 330:
            x, y = np.asarray(pairs).T
            if x.std() > 0 and y.std() > 0:
                w = float(np.clip(1 + 3*np.corrcoef(x, y)[0, 1], .25, 1.75))
        weights[key] = round(w, 4)
    return weights


@lru_cache(maxsize=1)
def _load(model_revision):
    return joblib.load(pm.MODEL)


@lru_cache(maxsize=1)
def _features(as_of, revision):
    raw = json.loads(sa.DAILY_CACHE_PATH.read_text(encoding="utf8"))
    # Trim only before feature computation, retaining more than the longest lookback.
    candles = {s: {str(c["timestamp"])[:10]: c for c in items if str(c["timestamp"])[:10] <= as_of}
               for s, items in raw.items()}
    panel = pm.panel({s: [by_date[d] for d in sorted(by_date)[-360:]] for s, by_date in candles.items()})
    latest = panel.loc[panel.dt == pd.Timestamp(as_of, tz=IST)].set_index("symbol")
    return latest, candles


def promotion(report, comparison):
    enough = comparison["champion"]["count"] >= MIN_PERIODS
    return dict(eligible=bool(report["historical_pass"] and enough and
                              pm.better(comparison["champion"], comparison["challenger"])),
                historical_pass=report["historical_pass"], required_periods=MIN_PERIODS,
                promoted=False, policy="Paper shadow only. Independent review required before replacement.")


def compare(scored, reviews):
    now = datetime.now(IST)
    as_of = scored["as_of"][:10]
    if as_of > now.date().isoformat() or (as_of == now.date().isoformat() and now.time() < time(15, 30)):
        return {"status": "awaiting_close", "as_of": as_of}
    bundle = _load(pm.MODEL.stat().st_mtime_ns)
    rows = {r["symbol"]: r for r in scored["all_ranked"]}
    team = {r["symbol"]: r for r in reviews}
    latest, candles = _features(as_of, sa.DAILY_CACHE_PATH.stat().st_mtime_ns)
    missing = sorted(set(rows) - set(latest.index))
    if missing or not rows or set(team) != set(rows):
        return {"status": "incomplete", "missing": missing, "as_of": as_of}
    frame = latest.loc[list(rows)]
    regime = str(frame.regime.iloc[0])
    champion_id = hashlib.sha256(sa.SWING_MODEL_PATH.read_bytes()).hexdigest()[:16]
    folder = ARCHIVE / bundle["version"] / champion_id
    history = [json.loads(p.read_text(encoding="utf8")) for p in sorted(folder.glob("*.json")) if p.stem < as_of]
    report = bundle["report"]
    cost = report["cost_pct"]
    past, stats, counts = learn(history, candles, sa._load_ledger(), cost)
    forecasts = pm.predict(bundle["models"], frame)
    output = {s: {"context": specialists(rows[s], team[s], frame.loc[s]),
                  "champion": rows[s]["predicted_15d_gross_pct"], "models": {}, "horizons": {}} for s in rows}
    weights = {}
    for h in pm.DAYS:
        params = adaptive(bundle["params"][regime, h], past.get((regime, h), []))
        weights[h] = dict(zip(pm.MODELS, params["weights"].round(5).tolist()))
        score = pm.blend(forecasts[h], params)
        probability = params["calibrator"].predict_proba(score[:, None])[:, 1]
        for s, pred, ret, prob in zip(rows, forecasts[h], score, probability):
            output[s]["models"][h] = pred.round(5).tolist()
            output[s]["horizons"][h] = {"gross_pct": round(float(ret), 4), "profit_probability": round(float(prob), 4)}
    contextual = context_weights(past.get((regime, 15), []), next(iter(output.values()))["context"])
    for row in output.values():
        # Separate uncalibrated contextual rank from calibrated price forecasts.
        available = {k: v for k, v in row["context"].items() if v is not None}
        tilt = sum(contextual[k]*v for k, v in available.items()) / sum(contextual[k] for k in available)
        row["challenger"] = row["horizons"][15]["gross_pct"]
        row["rank_score"] = round(row["challenger"] + .25*tilt, 5)
    for rank, sym in enumerate(sorted(output, key=lambda s: -output[s]["rank_score"]), 1):
        output[sym]["rank"] = rank
    earliest = now.date()
    if earliest.weekday() < 5 and now.time() >= time(9, 15):
        earliest += pd.Timedelta(days=1)
    snapshot = dict(as_of=as_of, regime=regime, rows=output, created=now.isoformat(),
                    earliest_entry=earliest.isoformat(), champion_id=champion_id, version=bundle["version"])
    # Compare the same price-only rule used in validation. Context ranks are diagnostic.
    if scored.get("baseline_source") != "unavailable" and not any("error" in r for r in reviews) and as_of > report["folds"][-1]["train_label_end"]:
        save_once(folder / f"{as_of}.json", snapshot)
    return {**snapshot, "baseline_source": scored.get("baseline_source", "current"), "status": "ok", "coverage": len(output), "weights": weights,
            "context_weights": contextual, "validation": report, "forward": stats, "outcomes": counts,
            "promotion": promotion(report, stats)}

