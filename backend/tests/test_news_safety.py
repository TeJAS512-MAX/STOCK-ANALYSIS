from __future__ import annotations

from intelligence.rss_ingester import (
    MACRO_TERMS,
    _feed_urls,
    _match_nse_symbols,
    analyze_catalyst_deterministic,
    hard_veto_reason,
)


def test_nse_news_filter_covers_tracked_universe_and_disambiguates_tcs() -> None:
    from services.providers.upstox_market_data import INSTRUMENT_KEYS

    symbols = list(dict.fromkeys(
        symbol for symbol in INSTRUMENT_KEYS if symbol != "ZOMATO"
    ))
    assert len(_feed_urls(symbols)) > 1
    assert _match_nse_symbols("TransConnect Services (TCS) posts NPS of 78") == []
    assert _match_nse_symbols("Tata Consultancy Services wins a major contract") == ["TCS"]
    assert _match_nse_symbols("Litecoin outperforms Bitcoin this week") == []


def test_macro_news_is_in_the_allowed_filter_terms() -> None:
    assert any("rbi" in term for term in MACRO_TERMS)
    assert any("sebi" in term for term in MACRO_TERMS)
    assert any("cpi" in term for term in MACRO_TERMS)


def test_hard_risk_news_vetoes_deterministically() -> None:
    for headline in (
        "SEBI opens an investigation into the company",
        "Promoter pledging rises sharply",
        "Company announces a block deal",
        "Company earnings miss estimates",
    ):
        assert hard_veto_reason(headline) is not None
        result = analyze_catalyst_deterministic(
            {"symbol": "INFY", "headline": headline},
            {"candidate_direction": "LONG"},
        )
        assert result["final_decision"] == "NO_TRADE"


def test_unrecognized_headline_fails_closed() -> None:
    result = analyze_catalyst_deterministic(
        {"headline": "TransConnect Services (TCS) has a customer loyalty score of 78"},
        {"candidate_direction": "LONG"},
    )
    assert result["final_decision"] == "NO_TRADE"

