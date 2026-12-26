"""Run the research comparison independently of trading and broker readiness."""
import hashlib
import json
import os
from datetime import datetime, time

from intelligence import paper_comparison as cc, paper_models as pm, swing_alpha as sa
from intelligence.paper_evidence import run_study

CACHE = pm.ROOT / "neural_review.json"


def build():
    daily = json.loads(sa.DAILY_CACHE_PATH.read_text(encoding="utf8"))
    now = datetime.now(cc.IST)
    date = now.date().isoformat()
    as_of = max(day for day in (str(c["timestamp"])[:10] for c in daily["NIFTY50"])
                if day < date or (day == date and now.time() >= time(15, 30)))
    del daily
    bundle = cc._load(pm.MODEL.stat().st_mtime_ns)
    digest = hashlib.sha256(sa.SWING_MODEL_PATH.read_bytes()).hexdigest()[:16]
    archive = cc.ARCHIVE / bundle["version"] / digest / f"{as_of}.json"
    if archive.exists():
        # Never claim an archived forecast was approved by a later trading policy.
        original = json.loads(archive.read_text(encoding="utf8"))
        scored = {"baseline_source": "archived", "as_of": as_of, "all_ranked": [
            {"symbol": s, "predicted_15d_gross_pct": row["champion"]} for s, row in original["rows"].items()]}
    else:
        scored = sa.score_latest_swing_universe()
        if scored.get("status") != "ok" or str(scored.get("as_of"))[:10] != as_of:
            # Current validation gates stay intact. Publish only independent
            # estimates when the active swing model is missing or ineligible.
            latest, _ = cc._features(as_of, sa.DAILY_CACHE_PATH.stat().st_mtime_ns)
            scored = {"as_of": as_of, "baseline_source": "unavailable", "all_ranked": [
                {"symbol": s, "predicted_15d_gross_pct": None} for s in latest.index]}
    reviews = [{"symbol": row["symbol"]} for row in scored["all_ranked"]]
    comparison = cc.compare(scored, reviews)
    if comparison["status"] != "ok":
        raise ValueError(str(comparison))
    if scored.get("baseline_source") == "archived":
        comparison["rows"] = original["rows"]
        comparison["created"] = original["created"]
    study = run_study(comparison)
    result = {"comparison": comparison, "study": study, "generated": now.isoformat()}
    tmp = CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    os.replace(tmp, CACHE)
    return result


if __name__ == "__main__":
    review = build()
    print(review["comparison"]["coverage"], review["study"]["as_of"], review["comparison"]["baseline_source"])

