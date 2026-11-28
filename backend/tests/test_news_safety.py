from __future__ import annotations

from intelligence.ai_debate import AIDebateEngine
from intelligence.rss_ingester import _feed_urls, _match_nse_symbols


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
    from intelligence.rss_ingester import MACRO_TERMS

    assert any("rbi" in term for term in MACRO_TERMS)
    assert any("sebi" in term for term in MACRO_TERMS)
    assert any("cpi" in term for term in MACRO_TERMS)


def test_hard_risk_news_vetoes_even_with_strong_model_probability() -> None:
    engine = AIDebateEngine()
    for headline in (
        "SEBI opens an investigation into the company",
        "Promoter pledging rises sharply",
        "Company announces a block deal",
        "Company earnings miss estimates",
    ):
        result = engine.analyze_event(
            {"symbol": "INFY", "headline": headline},
            {"candidate_direction": "LONG"},
            ml_probability=0.99,
        )
        assert result["final_decision"] == "NO_TRADE"


def test_unrecognized_headline_and_malformed_llm_output_fail_closed(monkeypatch) -> None:
    engine = AIDebateEngine()
    result = engine.analyze_catalyst_deterministic(
        {"headline": "TransConnect Services (TCS) has a customer loyalty score of 78"},
        {"candidate_direction": "LONG"},
        ml_probability=0.99,
    )
    assert result["final_decision"] == "NO_TRADE"

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(engine, "_optional_live_llm", lambda _: {"final_decision": "TRADE"})
    llm_result = engine.analyze_event(
        {"symbol": "INFY", "headline": "Unclassified corporate announcement"},
        {"candidate_direction": "LONG"},
        ml_probability=0.99,
    )
    assert llm_result["final_decision"] == "NO_TRADE"


def test_llm_response_requires_complete_typed_schema() -> None:
    assert AIDebateEngine._validate_llm_response({"final_decision": "TRADE"}) is None
