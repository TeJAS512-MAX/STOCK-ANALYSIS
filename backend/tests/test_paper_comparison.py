import json
import numpy as np
import pandas as pd
import pytest
from intelligence import paper_comparison as comparison
from intelligence import paper_models as pm


def test_forward_history_is_immutable_and_paired(tmp_path):
    days = pd.bdate_range("2026-01-05", periods=15).strftime("%Y-%m-%d").tolist()
    candles = {"NIFTY50": dict.fromkeys(days)}
    rows = {}
    for i, s in enumerate("ABCDEF"):
        candles[s] = {d: {"open": 100, "close": 96 + 2*i} for d in days}
        rows[s] = {"champion": -i, "challenger": i, "context": {},
                   "models": {str(h): [0, 1, 2] for h in pm.DAYS}}
    snapshot = dict(rows=rows, as_of="2026-01-02", earliest_entry=days[0], regime="bull")
    path = tmp_path / "study.json"
    comparison.save_once(path, snapshot)
    comparison.save_once(path, {})
    assert json.loads(path.read_text()) == snapshot
    ledger = {"tranches": [{"positions": [{"entry_order_id": "a", "symbol": "A"}],
                            "entry_date": days[0]+"T04:00:00+00:00"}]}
    past, stats, counts = comparison.learn([snapshot], candles, ledger, 1.)
    assert stats["champion"]["mean_net_pct"] == -1.
    assert stats["challenger"]["mean_net_pct"] == 1.
    assert len(past["bull", 15]) == 6
    assert counts["losing_entries"] == 1 and counts["missed_gains"] == 3
    late = dict(snapshot, earliest_entry=days[1])
    assert not comparison.learn([late], candles, ledger, 1.)[0]
    del candles["NIFTY50"][days[-1]]
    assert ("bull", 15) not in comparison.learn([snapshot], candles, ledger, 1.)[0]


def test_dynamic_weights_and_promotion_require_positive_evidence():
    base = {"weights": np.full(3, 1/3)}
    result = comparison.adaptive(base, [(2, [2, 5, 0], {})]*500)
    assert np.isclose(result["weights"].sum(), 1) and result["weights"].argmax() == 0
    assert np.allclose(base["weights"], 1/3)
    stats = dict(champion=pm.performance([0, 2]*5), challenger=pm.performance([1, 3]*5))
    assert not comparison.promotion({"historical_pass": False}, stats)["eligible"]
    assert comparison.promotion({"historical_pass": True}, stats)["eligible"]
    stats["challenger"] = pm.performance([-1, 0]*5)
    assert not comparison.promotion({"historical_pass": True}, stats)["eligible"]


def test_research_failure_keeps_snapshot(tmp_path, monkeypatch):
    from api.routes import sequence_research as service
    from intelligence import neural_review
    path = tmp_path / "neural_review.json"
    snapshot = {"generated": "2024-01-01T00:00:00+05:30", "study": {"status": "ok"}}
    path.write_text(json.dumps(snapshot))
    monkeypatch.setattr(service, "cache", path)
    monkeypatch.setattr(neural_review, "build", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        service.refresh()
    assert service.read_snapshot(path.stat().st_mtime_ns) == snapshot
    service.read_snapshot.cache_clear()
