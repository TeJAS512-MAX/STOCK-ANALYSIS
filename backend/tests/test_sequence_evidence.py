from datetime import date, timedelta

import pytest
import torch

from intelligence import paper_evidence as evidence
from intelligence import sequence_research as seq


def test_retrieval_uses_only_known_outcomes_and_non_overlapping_periods():
    keys = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(220)]
    prices = {key: {"open": 100 + i, "close": 101 + i, "volume": 100} for i, key in enumerate(keys)}
    result = evidence.analogues(prices, keys[200])
    assert len(result) == 5
    assert all(row["through"] <= keys[180] for row in result)
    dates = sorted(row["date"] for row in result)
    assert all(keys.index(b) - keys.index(a) >= 15 for a, b in zip(dates, dates[1:]))
    prices[keys[-1]]["close"] *= 100
    assert evidence.analogues(prices, keys[200]) == result
    assert evidence.analogues({}, keys[200]) == []


def test_news_cutoff_rejects_late_retrieval_and_synthetic_events():
    event = {"symbol": "ABC", "is_simulated": False, "headline": "Filed results",
             "source_url": "https://example.org/filing", "published_at": "2026-12-24T08:00:00Z",
             "retrieved_at": "2026-12-24T09:00:00Z"}
    rows = [event, dict(event, is_simulated=True, headline="Simulated"),
            dict(event, retrieved_at="2026-12-24T10:01:00Z", headline="After close"),
            dict(event, source_url="javascript:void(0)", headline="Unsafe")]
    result = evidence.news_index(rows, "2026-12-24")
    assert [item["headline"] for item in result["ABC"]] == ["Filed results"]


@pytest.mark.parametrize("model", [seq.Recurrent, seq.Attention])
def test_outputs_are_repeatable_and_independent_of_other_symbols(model):
    net = model().eval()
    a = torch.randn(4, seq.pm.WINDOW, len(seq.pm.SEQUENCE))
    out = net(a)
    assert out.shape == (4, 4) and torch.isfinite(out).all()
    assert torch.allclose(out[:1], net(a[:1]), atol=1e-5)

