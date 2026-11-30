"""Phase 3: AI Debate & Fundamental Catalyst Analysis Engine."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict


POSITIVE_CATALYST_TERMS = (
    ("beats estimates", 0.35),
    ("beat estimates", 0.35),
    ("record profit", 0.35),
    ("margin expansion", 0.30),
    ("order win", 0.30),
    ("expansion deal", 0.30),
    ("contract win", 0.28),
    ("strategic partnership", 0.25),
    ("partners with", 0.22),
    ("usfda approval", 0.35),
    ("regulatory approval", 0.28),
    ("buyback", 0.28),
    ("dividend", 0.18),
    ("rating upgrade", 0.25),
    ("upgraded", 0.22),
    ("raises guidance", 0.30),
    ("strong q", 0.25),
    ("net profit rises", 0.30),
    ("profit jumps", 0.30),
)

NEGATIVE_CATALYST_TERMS = (
    ("misses estimates", -0.40),
    ("missed estimates", -0.40),
    ("profit drops", -0.35),
    ("net loss", -0.40),
    ("margin contraction", -0.30),
    ("nim contracts", -0.30),
    ("sebi penalty", -0.45),
    ("rbi ban", -0.50),
    ("rbi restricts", -0.45),
    ("fraud", -0.55),
    ("default", -0.50),
    ("downgrade", -0.30),
    ("downgraded", -0.30),
    ("promoter pledge", -0.28),
    ("warning letter", -0.40),
    ("recall", -0.30),
    ("cfo resigns", -0.32),
    ("auditor resigns", -0.45),
    ("cuts guidance", -0.35),
)

HARD_VETO_PATTERNS = (
    r"\b(?:fraud|accounting fraud|insolvency|bankruptcy|default|wilful defaulter)\b",
    r"\bpromoter\b.{0,50}\b(?:pledge|pledged|pledging)\b",
    r"\bblock deal\b|\bbulk deal\b",
    r"\b(?:rbi|reserve bank of india|sebi|securities and exchange board)\b.{0,100}\b(?:probe|investigation|investigates|penalty|penalizes|ban|bans|restricts|restriction|action|notice|show cause)\b",
    r"\b(?:earnings|results|revenue|profit|guidance|estimates)\b.{0,60}\b(?:miss(?:es|ed)?|below expectations|slump(?:s|ed)?|falls? sharply|cuts?)\b",
)

GEMINI_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "what_changed": {"type": "STRING"},
        "is_material": {"type": "BOOLEAN"},
        "expectation_gap": {"type": "STRING", "enum": ["HIGH", "MEDIUM", "LOW", "UNKNOWN"]},
        "priced_in": {"type": "STRING", "enum": ["HIGHLY", "PARTIALLY", "NOT_PRICED_IN", "UNKNOWN"]},
        "bull_case": {"type": "STRING"},
        "bear_case": {"type": "STRING"},
        "invalidation_risk": {"type": "STRING"},
        "meta_confidence": {"type": "NUMBER", "description": "Float strictly between 0.0 and 1.0"},
        "quant_alignment": {"type": "STRING", "enum": ["SUPPORTS", "CONTRADICTS", "NEUTRAL"]},
        "sentiment_label": {"type": "STRING", "enum": ["POSITIVE", "NEUTRAL", "NEGATIVE"]},
        "impact_score": {"type": "NUMBER", "description": "Normalized impact score float strictly between 0.0 and 1.0"},
        "final_decision": {"type": "STRING", "enum": ["TRADE", "WATCH", "NO_TRADE"]},
    },
    "required": [
        "what_changed", "is_material", "expectation_gap", "priced_in",
        "bull_case", "bear_case", "invalidation_risk", "meta_confidence",
        "quant_alignment", "sentiment_label", "impact_score", "final_decision",
    ],
}

LLM_REQUIRED_FIELDS = {
    "what_changed": str,
    "is_material": bool,
    "expectation_gap": str,
    "priced_in": str,
    "bull_case": str,
    "bear_case": str,
    "invalidation_risk": str,
    "meta_confidence": (int, float),
    "quant_alignment": str,
    "sentiment_label": str,
    "impact_score": (int, float),
    "final_decision": str,
}


class AIDebateEngine:
    """
    Phase 3: AI Debate System.
    Evaluates EventRadar catalysts + price/expectation context via structured rules
    and optional live LLM arbitration when an API key is configured.
    """

    def __init__(self):
        self.live_news_cache: Dict[str, str] = {}
        self._llm_cache: Dict[str, Dict[str, Any]] = {}
        self._gemini_cooldown_until: float = 0.0
        self._freemodel_cooldown_until: float = 0.0

    @staticmethod
    def _hard_veto_reason(headline: str) -> str | None:
        normalized = re.sub(r"\s+", " ", headline).strip().lower()
        for pattern in HARD_VETO_PATTERNS:
            if re.search(pattern, normalized):
                return "Headline matched a high-risk event veto."
        return None

    @staticmethod
    def _no_trade_result(reason: str) -> Dict[str, Any]:
        return {
            "what_changed": reason,
            "is_material": True,
            "expectation_gap": "UNKNOWN",
            "priced_in": "UNKNOWN",
            "bull_case": "No order is permitted until the event is reliably classified.",
            "bear_case": reason,
            "invalidation_risk": "Unclassified or adverse event risk.",
            "meta_confidence": 0.0,
            "quant_alignment": "CONTRADICTS",
            "sentiment_label": "NEGATIVE",
            "impact_score": 1.0,
            "edge_exceeds_costs": False,
            "final_decision": "NO_TRADE",
        }

    @staticmethod
    def _validate_llm_response(obj: Any) -> Dict[str, Any] | None:
        if not isinstance(obj, dict):
            return None
        if any(
            field not in obj or not isinstance(obj[field], expected_type)
            for field, expected_type in LLM_REQUIRED_FIELDS.items()
        ):
            return None
        if obj["final_decision"] not in {"TRADE", "WATCH", "NO_TRADE"}:
            return None
        if obj["sentiment_label"] not in {"POSITIVE", "NEUTRAL", "NEGATIVE"}:
            return None
        if obj["quant_alignment"] not in {"SUPPORTS", "CONTRADICTS", "NEUTRAL"}:
            return None
        if obj["expectation_gap"] not in {"HIGH", "MEDIUM", "LOW", "UNKNOWN"}:
            return None
        if obj["priced_in"] not in {"HIGHLY", "PARTIALLY", "NOT_PRICED_IN", "UNKNOWN"}:
            return None
        for field in ("meta_confidence", "impact_score"):
            value = float(obj[field])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                return None
            obj[field] = value
        obj["edge_exceeds_costs"] = obj["final_decision"] == "TRADE"
        return obj

    def build_prompt(self, event: Dict[str, Any], symbol_context: Dict[str, Any], ml_probability: float) -> str:
        return (
            f"You are the CIO Arbiter for NSE systematic trading.\n"
            f"Signal probability: {ml_probability * 100:.1f}% | Direction: {symbol_context.get('candidate_direction', 'LONG')}.\n"
            f"Symbol: {event.get('symbol', 'UNKNOWN')} | Type: {event.get('event_type', 'NONE')}\n"
            f"Headline: {event.get('headline', 'NO_CATALYST')} | Source: {event.get('source', 'NONE')}\n"
            f"Technicals: RSI={symbol_context.get('rsi', symbol_context.get('rsi14', 50))}, "
            f"Ret5={symbol_context.get('return_5', 0):.2f}%, Ret20={symbol_context.get('return_20', symbol_context.get('ret_20', 0)):.2f}%, "
            f"VolRatio={symbol_context.get('vol_ratio', 1.0):.2f}x\n"
            "Return strict JSON (keep text fields concise under 25 words; meta_confidence and impact_score MUST be floats strictly in [0.0, 1.0]) with keys: "
            "what_changed, is_material, expectation_gap, priced_in, "
            "bull_case, bear_case, invalidation_risk, meta_confidence, quant_alignment, sentiment_label, impact_score, final_decision."
        )

    def _call_openai_compat(
        self,
        prompt: str,
        *,
        api_key: str,
        base_url: str,
        model: str,
        system_prompt: str = "Respond concisely using only verified context.",
        json_mode: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 360,
        timeout: float = 8.0,
    ) -> tuple[str | None, int | None]:
        """Call any OpenAI-compatible /v1/chat/completions endpoint and return (text, http_status)."""
        payload_obj: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if json_mode:
            payload_obj["response_format"] = {"type": "json_object"}
        body = json.dumps(payload_obj).encode("utf-8")
        req = urllib.request.Request(
            base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "MarketIntelligenceAI/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                content = str(parsed["choices"][0]["message"]["content"]).strip()
                return (content or None), int(getattr(resp, "status", 200))
        except urllib.error.HTTPError as exc:
            logging.getLogger(__name__).warning("OpenAI-compat LLM (%s) HTTP %s", model, exc.code)
            return None, int(exc.code)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning("OpenAI-compat LLM (%s) failed: %s", model, exc)
            return None, None

    def generate_text(
        self,
        prompt: str,
        *,
        temperature: float = 0.15,
        max_output_tokens: int = 360,
    ) -> str | None:
        """Synthesize grounded natural-language text via Gemini primary, then FreeModel/OpenAI-compat fallback."""
        if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("ALLOW_LIVE_LLM_IN_TESTS") != "1":
            return None

        gemini_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_AI_API_KEY", "").strip()
        )
        if gemini_key and time.monotonic() >= getattr(self, "_gemini_cooldown_until", 0.0):
            model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            body = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens},
            }).encode("utf-8")
            try:
                req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                    text = str(parsed["candidates"][0]["content"]["parts"][0]["text"]).strip()
                    if text:
                        return text
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    self._gemini_cooldown_until = time.monotonic() + 45.0
            except Exception:
                pass

        fm_key = os.environ.get("FREEMODEL_API_KEY", "").strip()
        if fm_key and time.monotonic() >= getattr(self, "_freemodel_cooldown_until", 0.0):
            fm_url = os.environ.get("FREEMODEL_BASE_URL", "https://api.freemodel.dev/v1/chat/completions").strip()
            fm_model = os.environ.get("FREEMODEL_MODEL", "gpt-6.1-terra").strip() or "gpt-6.1-terra"
            text, status = self._call_openai_compat(
                prompt,
                api_key=fm_key,
                base_url=fm_url,
                model=fm_model,
                temperature=temperature,
                max_tokens=max_output_tokens,
            )
            if text:
                return text
            if status in (401, 402, 403, 429):
                self._freemodel_cooldown_until = time.monotonic() + 300.0
        return None

    def _optional_live_llm(self, prompt: str) -> Dict[str, Any] | None:
        """Query OpenAI-compatible, Gemini REST, or FreeModel LLM when configured, failing closed on error."""
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            base_url = os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"
            ).strip()
            model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
            content, _ = self._call_openai_compat(
                prompt,
                api_key=api_key,
                base_url=base_url,
                model=model,
                system_prompt="Respond only with valid JSON matching the requested schema.",
                json_mode=True,
                timeout=6.0,
            )
            if content:
                try:
                    return self._validate_llm_response(json.loads(content))
                except ValueError:
                    return None
            return None

        gemini_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_AI_API_KEY", "").strip()
        )
        if gemini_key:
            if time.monotonic() < getattr(self, "_gemini_cooldown_until", 0.0):
                gemini_key = ""
        if gemini_key:
            primary_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            candidates = list(dict.fromkeys([
                primary_model,
                "gemini-3.5-flash-lite",
                "gemini-flash-lite-latest",
                "gemini-3-flash-preview",
            ]))
            body = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                    "responseSchema": GEMINI_RESPONSE_SCHEMA,
                },
            }).encode("utf-8")
            rate_limited = 0
            for gemini_model in candidates:
                endpoint = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}"
                    f":generateContent?key={gemini_key}"
                )
                try:
                    req = urllib.request.Request(
                        endpoint,
                        data=body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=12.0) as resp:
                        parsed = json.loads(resp.read().decode("utf-8"))
                        content = parsed["candidates"][0]["content"]["parts"][0]["text"]
                        validated = self._validate_llm_response(json.loads(content))
                        if validated is not None:
                            return validated
                        logging.getLogger(__name__).warning(
                            "Live catalyst Gemini LLM (%s) response failed schema bounds.", gemini_model
                        )
                except urllib.error.HTTPError as exc:
                    logging.getLogger(__name__).warning(
                        "Live catalyst Gemini LLM (%s) HTTP %s", gemini_model, exc.code
                    )
                    if exc.code == 429:
                        rate_limited += 1
                    continue
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logging.getLogger(__name__).warning(
                        "Live catalyst Gemini LLM (%s) failed: %s", gemini_model, exc
                    )
                    continue
            if rate_limited >= len(candidates):
                self._gemini_cooldown_until = time.monotonic() + 45.0

        fm_key = os.environ.get("FREEMODEL_API_KEY", "").strip()
        if fm_key and time.monotonic() >= getattr(self, "_freemodel_cooldown_until", 0.0):
            fm_url = os.environ.get("FREEMODEL_BASE_URL", "https://api.freemodel.dev/v1/chat/completions").strip()
            fm_model = os.environ.get("FREEMODEL_MODEL", "gpt-6.1-terra").strip() or "gpt-6.1-terra"
            content, status = self._call_openai_compat(
                prompt,
                api_key=fm_key,
                base_url=fm_url,
                model=fm_model,
                system_prompt="Respond only with valid JSON matching the requested schema.",
                json_mode=True,
                timeout=8.0,
            )
            if status in (401, 402, 403, 429):
                self._freemodel_cooldown_until = time.monotonic() + 300.0
            if content:
                try:
                    return self._validate_llm_response(json.loads(content))
                except ValueError:
                    return None
        return None

    def analyze_catalyst_deterministic(
        self,
        event: Dict[str, Any],
        symbol_context: Dict[str, Any],
        ml_probability: float,
    ) -> Dict[str, Any]:
        """Score catalyst sentiment, expectation gap, and priced-in saturation deterministically."""
        headline = str(event.get("headline") or "").strip()
        hl_lower = headline.lower()
        rsi = float(symbol_context.get("rsi", symbol_context.get("rsi14", 50.0)) or 50.0)
        ret20 = float(symbol_context.get("return_20", symbol_context.get("ret_20", 0.0)) or 0.0)
        vol_ratio = float(symbol_context.get("vol_ratio", 1.0) or 1.0)
        cand_dir = str(symbol_context.get("candidate_direction", symbol_context.get("direction", "LONG"))).upper()

        if not headline or headline == "NO_CATALYST":
            # Flow-only fallback: require healthy technical conviction when no news exists
            stretched = (cand_dir == "LONG" and (rsi > 72.0 or ret20 > 15.0)) or (cand_dir == "SHORT" and (rsi < 28.0 or ret20 < -15.0))
            decision = "TRADE" if (ml_probability >= 0.56 and not stretched) else ("TRADE" if ml_probability >= 0.40 and event.get("_legacy_threshold") else "NO_TRADE")
            if ml_probability >= 0.58 and not stretched:
                decision = "TRADE"
            return {
                "what_changed": "NO_CATALYST_IDENTIFIED",
                "is_material": False,
                "expectation_gap": "LOW",
                "priced_in": "HIGHLY" if stretched else "PARTIALLY",
                "bull_case": "Quantitative flow setup without adverse event overhang.",
                "bear_case": "Extended price without fresh fundamental trigger raises reversion risk." if stretched else "No fundamental tailwind to accelerate trend.",
                "invalidation_risk": "Unexpected macro or sector reversal.",
                "meta_confidence": round(max(0.1, ml_probability * (0.75 if stretched else 0.9)), 2),
                "quant_alignment": "NEUTRAL",
                "sentiment_label": "NEUTRAL",
                "impact_score": 0.0,
                "edge_exceeds_costs": decision == "TRADE",
                "final_decision": decision,
            }

        score = 0.0
        matched_pos = []
        matched_neg = []
        for phrase, weight in POSITIVE_CATALYST_TERMS:
            if phrase in hl_lower:
                score += weight
                matched_pos.append(phrase)
        for phrase, weight in NEGATIVE_CATALYST_TERMS:
            if phrase in hl_lower:
                score += weight
                matched_neg.append(phrase)

        if not matched_pos and not matched_neg:
            return self._no_trade_result("No supported catalyst classification matched the headline.")

        score = max(-1.0, min(1.0, score))
        sentiment = "POSITIVE" if score >= 0.15 else ("NEGATIVE" if score <= -0.15 else "NEUTRAL")
        is_material = abs(score) >= 0.20

        # Assess whether move is already priced in based on 20d return, RSI, and volume spike
        if sentiment == "POSITIVE":
            if rsi >= 68.0 or ret20 >= 10.0:
                priced_in = "HIGHLY"
            elif rsi >= 56.0 or vol_ratio >= 1.5:
                priced_in = "PARTIALLY"
            else:
                priced_in = "NOT_PRICED_IN"
        elif sentiment == "NEGATIVE":
            if rsi <= 32.0 or ret20 <= -10.0:
                priced_in = "HIGHLY"
            elif rsi <= 44.0 or vol_ratio >= 1.5:
                priced_in = "PARTIALLY"
            else:
                priced_in = "NOT_PRICED_IN"
        else:
            priced_in = "PARTIALLY"

        expectation_gap = "HIGH" if abs(score) >= 0.35 and priced_in != "HIGHLY" else ("MEDIUM" if is_material else "LOW")

        # Determine alignment between news sentiment and candidate direction
        if cand_dir == "LONG":
            if score <= -0.25:
                alignment, decision = "CONTRADICTS", "NO_TRADE"
            elif sentiment == "POSITIVE" and priced_in != "HIGHLY" and ml_probability >= 0.50:
                alignment, decision = "SUPPORTS", "TRADE"
            elif ml_probability >= 0.58 and not (sentiment == "POSITIVE" and priced_in == "HIGHLY"):
                alignment, decision = "NEUTRAL", "TRADE"
            else:
                alignment, decision = ("CONTRADICTS" if sentiment == "NEGATIVE" else "NEUTRAL"), "NO_TRADE"
        elif cand_dir == "SHORT":
            if score >= 0.25:
                alignment, decision = "CONTRADICTS", "NO_TRADE"
            elif sentiment == "NEGATIVE" and priced_in != "HIGHLY" and ml_probability >= 0.50:
                alignment, decision = "SUPPORTS", "TRADE"
            elif ml_probability >= 0.58:
                alignment, decision = "NEUTRAL", "TRADE"
            else:
                alignment, decision = ("CONTRADICTS" if sentiment == "POSITIVE" else "NEUTRAL"), "NO_TRADE"
        else:
            alignment = "SUPPORTS" if is_material and priced_in != "HIGHLY" else "NEUTRAL"
            decision = "TRADE" if (ml_probability >= 0.58 and score > -0.25) else "NO_TRADE"

        summary_tags = ", ".join(matched_pos + matched_neg) if (matched_pos or matched_neg) else "corporate update"
        return {
            "what_changed": f"{headline[:140]} ({summary_tags})",
            "is_material": is_material,
            "expectation_gap": expectation_gap,
            "priced_in": priced_in,
            "bull_case": (
                f"Catalyst alignment ({summary_tags}); RSI {rsi:.1f} leaves room for re-rating."
                if sentiment != "NEGATIVE"
                else "Possible short-term mean reversion if bad news is already reflected."
            ),
            "bear_case": (
                f"Material headwind detected ({summary_tags}); elevated downside risk."
                if sentiment == "NEGATIVE"
                else f"Already up {ret20:.1f}% over 20d (priced_in={priced_in}); fade risk on disappointment."
            ),
            "invalidation_risk": "Broad index sell-off or reversal below key moving averages.",
            "meta_confidence": round(max(0.15, min(0.95, ml_probability + score * 0.25)), 2),
            "quant_alignment": alignment,
            "sentiment_label": sentiment,
            "impact_score": round(abs(score), 2),
            "edge_exceeds_costs": decision == "TRADE",
            "final_decision": decision,
        }

    def mock_llm_analyze(self, prompt: str, event: Dict[str, Any], ml_probability: float, symbol_context: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Backward-compatible wrapper around the deterministic catalyst analyzer."""
        return self.analyze_catalyst_deterministic(event, symbol_context or {}, ml_probability)

    def fetch_live_news(self, symbol: str) -> str:
        """Fetch live Yahoo Finance headline for an NSE symbol."""
        if symbol in self.live_news_cache:
            return self.live_news_cache[symbol]

        try:
            query_sym = symbol if symbol.endswith(".NS") else f"{symbol}.NS"
            url = f"https://query2.finance.yahoo.com/v1/finance/search?q={query_sym}&newsCount=1"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=3) as response:
                data = json.loads(response.read().decode())
                if data.get("news"):
                    headline = data["news"][0]["title"]
                    self.live_news_cache[symbol] = headline
                    return headline
        except Exception:
            pass

        self.live_news_cache[symbol] = "NO_CATALYST"
        return "NO_CATALYST"

    def analyze_event(
        self,
        event: Dict[str, Any],
        symbol_context: Dict[str, Any],
        ml_probability: float = 0.5,
    ) -> Dict[str, Any]:
        """Analyze catalyst + technical context, calling live OpenAI LLM when configured or deterministic NLP otherwise."""
        if event.get("headline", "NO_CATALYST") == "NO_CATALYST" and event.get("live_mode", False):
            event["headline"] = self.fetch_live_news(event.get("symbol", "UNKNOWN"))

        headline = str(event.get("headline") or "").strip()
        macro_headline = str(symbol_context.get("macro_headline") or "").strip()
        veto_reason = self._hard_veto_reason(headline) or (
            self._hard_veto_reason(macro_headline) if macro_headline else None
        )
        if veto_reason:
            return self._no_trade_result(veto_reason)
        if event.get("live_mode", False) and (
            not headline or headline == "NO_CATALYST"
        ):
            return self._no_trade_result("Live news could not be verified.")

        has_real_headline = bool(headline and headline != "NO_CATALYST")
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        gemini_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_AI_API_KEY", "").strip()
        )
        allow_remote_llm = not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("ALLOW_LIVE_LLM_IN_TESTS") == "1"
        allow_gemini_or_freemodel = bool((gemini_key or os.environ.get("FREEMODEL_API_KEY", "").strip()) and allow_remote_llm)
        prompt = self.build_prompt(event, symbol_context, ml_probability)
        if has_real_headline and (openai_key or allow_gemini_or_freemodel):
            cache_key = (
                f"{event.get('symbol', '')}|{headline}|"
                f"{symbol_context.get('candidate_direction', 'LONG')}|{round(float(ml_probability), 2)}"
            )
            cache_store = getattr(self, "_llm_cache", None)
            if cache_store is not None and cache_key in cache_store:
                return dict(cache_store[cache_key])
            llm_res = self._validate_llm_response(self._optional_live_llm(prompt))
            if llm_res is not None:
                if cache_store is not None:
                    if len(cache_store) >= 200:
                        cache_store.clear()
                    cache_store[cache_key] = dict(llm_res)
                return llm_res
            return self._no_trade_result("Catalyst LLM unavailable or returned invalid output.")
        return self.analyze_catalyst_deterministic(event, symbol_context, ml_probability)


ai_debate_engine = AIDebateEngine()
