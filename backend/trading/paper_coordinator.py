"""Advisory sequence specialists and paper-only order authorization."""
import asyncio
import json
import math
from datetime import datetime, timezone

from intelligence.paper_models import ROOT


def neural_snapshot(scored):
    path = ROOT / "neural_review.json"
    signal_day = str(scored.get("as_of"))[:10]
    try:
        study = json.loads(path.read_text(encoding="utf8"))["study"]
    except (OSError, ValueError, KeyError):
        study = {}
    if study.get("as_of") != signal_day:
        # Compute the new close immediately; never substitute yesterday's data.
        from intelligence.paper_evidence import run_study
        from intelligence.paper_models import MODEL
        from intelligence.paper_comparison import _load
        study = run_study(dict(as_of=signal_day, version=_load(MODEL.stat().st_mtime_ns)["version"],
                               rows={r["symbol"]: {} for r in scored["all_ranked"]}))
    if (study.get("status") != "ok" or study.get("as_of") != signal_day
            or not study.get("last_training_label", "9999") < signal_day):
        return {}
    return study["rows"]


def managed_quantities(ledger):
    totals = {}
    for tranche in ledger["tranches"]:
        if tranche["status"] == "open":
            for item in tranche["positions"]:
                if item.get("result") is None:
                    sym = item["symbol"].upper()
                    totals[sym] = totals.get(sym, 0) + int(item.get("suggested_qty") or 0)
    return totals


def paper_account(account, positions, ledger):
    quantities = managed_quantities(ledger)
    all_positions = {p["symbol"].upper(): p for p in positions}
    mismatches = [s for s, n in quantities.items() if n <= 0 or all_positions.get(s, {}).get("quantity") != n]
    managed = [p for s, p in all_positions.items() if s in quantities]
    invested = sum(p["quantity"] * float(p["current_price"]) for p in managed)
    cash = float(account["cash"])
    if not all(math.isfinite(v) and v >= 0 for v in (invested, cash)):
        raise ValueError("Invalid paper valuation")
    return dict(equity=round(invested+cash, 2), invested=round(invested, 2), cash=cash,
                manual=sorted(set(all_positions)-set(quantities)), mismatches=mismatches), managed


async def assess(row, equity, options, risk, forecasts, quote=None):
    from intelligence.boss_agent import evaluate_symbol_boss
    sym = row["symbol"]
    data = dict(quote=quote or {"ltp": row["last_close"]}, candles_30m=[],
                swing_data={"all_ranked": [row]}, deep_map={}, options_data=options,
                paper_sequence=forecasts, risk_summary=risk)
    if quote is None:
        data["headlines"] = []  # Local event radar for all ranks. Refresh RSS before ordering.
    report = await asyncio.wait_for(evaluate_symbol_boss(sym, capital=equity, preloaded=data), timeout=6 if quote else 20)
    team, fusion = report["specialists"], report["fusion"]
    reason = None
    if report["symbol"] != sym or team["risk_gate"]["trading_halted"]:
        reason = "Risk halt or symbol mismatch"
    elif team["news_sentiment"]["hard_veto"]:
        reason = "News veto"
    elif row.get("entry_risk_veto") or row.get("cooldown_veto") or row.get("uncertainty_abstain"):
        reason = "Risk veto or model abstention"
    elif team["sequence"]["joint_veto"]:
        reason = "Both 15-session neural forecasts are negative"
    elif fusion["decision"] != "BUY":
        reason = next(iter(fusion.get("reasons") or []), "No buy consensus")
    return report, dict(symbol=sym, decision="HOLD" if reason else "BUY", reason=reason or "Coordinator approved",
                        score=fusion["final_score"], confidence=fusion["confidence"],
                        neural=team["sequence"], trend=team["trend_composite"]["score"],
                        news=team["news_sentiment"]["score"], options=team["options_regime"]["score"])


async def review(engine, scored, positions, allocation, *, preview):
    rows = scored.get("all_ranked") or scored.get("recommendations", [])
    held = {p["symbol"].upper() for p in positions}
    try:
        sequence = await asyncio.to_thread(neural_snapshot, scored)
    except Exception as exc:
        engine.add_log("WARN", f"[PAPER] Neural forecasts unavailable: {exc}")
        sequence = {}
    slots = asyncio.Semaphore(6)
    risk = engine.risk_manager.get_metrics_summary()

    async def one(index, row):
        s = row["symbol"]
        result = dict(symbol=s, rank=index+1, decision="HOLD", net_pct=row.get("predicted_15d_net_pct"),
                      exit_check="managed" if s in held and s not in allocation["manual"] else
                      "manual" if s in held else "no position")
        try:
            async with slots:
                _, vote = await assess(row, allocation["equity"], engine._latest_market_regime, risk,
                                       sequence[s]["forecasts"])
            result.update(vote)
            result["specialist_decision"] = vote["decision"]
            if s in held:
                result.update(decision="HOLD", reason="Already held")
            elif row.get("direction") != "LONG" or not row.get("core_eligible", True):
                result.update(decision="HOLD", reason="Screener cost, liquidity or eligibility check")
        except Exception as exc:
            result.update(error=type(exc).__name__, reason="Specialist or matched neural forecast unavailable")
        return result

    reviews = await asyncio.gather(*(one(i, r) for i, r in enumerate(rows)))
    engine.last_paper_scan = dict(timestamp=datetime.now(timezone.utc).isoformat(), as_of=scored.get("as_of"),
                                  preview=preview, ranked=len(rows), reviewed=sum("error" not in r for r in reviews),
                                  reviews=reviews, allocation=allocation, score_status=scored.get("status"))
    return reviews, sequence

