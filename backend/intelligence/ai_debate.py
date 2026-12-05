"""Phase 3: AI Debate & Fundamental Catalyst Analysis Engine."""
from __future__ import annotations

import httpx
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Awaitable, Callable, Dict, List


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
    ("profit rises", 0.28),
    ("revenue rises", 0.25),
    ("revenue jumps", 0.25),
    ("surges", 0.25),
    ("rallies", 0.22),
    ("bagged", 0.25),
    ("wins order", 0.30),
    ("record high", 0.25),
    ("target raised", 0.25),
    ("outperform", 0.22),
)

NEGATIVE_CATALYST_TERMS = (
    ("misses estimates", -0.40),
    ("missed estimates", -0.40),
    ("profit drops", -0.35),
    ("profit falls", -0.35),
    ("loss widens", -0.40),
    ("net loss", -0.40),
    ("margin contraction", -0.30),
    ("margin pressure", -0.28),
    ("nim contracts", -0.30),
    ("sebi penalty", -0.45),
    ("rbi ban", -0.50),
    ("rbi restricts", -0.45),
    ("fraud", -0.55),
    ("default", -0.50),
    ("downgrade", -0.30),
    ("downgraded", -0.30),
    ("target cut", -0.28),
    ("slumps", -0.30),
    ("plunges", -0.35),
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
        self._live_news_ts: Dict[str, float] = {}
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
        lessons_block = ""
        try:
            from intelligence.online_learner import online_learner

            lb = online_learner.recent_lessons_prompt_block(limit=4)
            if lb:
                lessons_block = f"\n{lb}"
        except Exception:
            lessons_block = ""

        deep_str = ""
        if symbol_context.get("deep_pred_15d_pct") is not None:
            deep_str = (
                f" | PyTorch15d={symbol_context.get('deep_pred_15d_pct'):+.2f}%"
                f" Conf90=[{symbol_context.get('conformal_low_90_pct')}, {symbol_context.get('conformal_high_90_pct')}]"
            )
        swing_str = (
            f" | Swing15dNet={symbol_context.get('predicted_15d_net_pct'):+.2f}%"
            if symbol_context.get("predicted_15d_net_pct") is not None
            else ""
        )
        return (
            f"You are the CIO Arbiter for NSE systematic trading.\n"
            f"ML Prob: {ml_probability * 100:.1f}% | Direction: {symbol_context.get('candidate_direction', 'LONG')}{swing_str}{deep_str}.\n"
            f"Symbol: {event.get('symbol', 'UNKNOWN')} | Type: {event.get('event_type', 'NONE')}\n"
            f"Headline: {event.get('headline', 'NO_CATALYST')} | Macro: {symbol_context.get('macro_headline', 'NONE')} | Source: {event.get('source', 'NONE')}\n"
            f"Technicals: RSI={symbol_context.get('rsi', symbol_context.get('rsi14', 50))}, "
            f"MACD_Hist={symbol_context.get('macd_hist', 0)}, BB%B={symbol_context.get('bb_pct_b', 0.5)}, "
            f"Ret5={symbol_context.get('return_5', 0):.2f}%, Ret20={symbol_context.get('return_20', symbol_context.get('ret_20', 0)):.2f}%, "
            f"VolRatio={symbol_context.get('vol_ratio', 1.0):.2f}x"
            f"{lessons_block}\n"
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

    @staticmethod
    def _lowercase_json_types(schema: Any) -> Any:
        """Convert Gemini upper-case JSON Schema types ('OBJECT') to OpenAI standard lowercase."""
        if isinstance(schema, dict):
            out = {}
            for k, v in schema.items():
                if k == "type" and isinstance(v, str):
                    out[k] = v.lower()
                else:
                    out[k] = AIDebateEngine._lowercase_json_types(v)
            return out
        if isinstance(schema, list):
            return [AIDebateEngine._lowercase_json_types(item) for item in schema]
        return schema

    async def _run_gemini_react(
        self,
        *,
        gemini_key: str,
        system_prompt: str,
        user_message: str,
        history: List[Dict[str, Any]],
        tool_declarations: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]],
        max_steps: int,
        temperature: float,
        max_output_tokens: int,
    ) -> Dict[str, Any] | None:
        """Execute a native Gemini function-calling ReAct loop preserving thoughtSignature turns."""
        import asyncio

        primary_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        contents: List[Dict[str, Any]] = []
        for item in history[-6:]:
            role = "model" if item.get("role") == "assistant" else "user"
            txt = str(item.get("text") or "").strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt[:600]}]})
        contents.append({"role": "user", "parts": [{"text": user_message}]})

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{primary_model}"
            f":generateContent?key={gemini_key}"
        )
        trace: List[Dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=14.0) as client:
            for _ in range(max_steps):
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                    "tools": [{"functionDeclarations": tool_declarations}],
                    "generationConfig": {
                        "temperature": temperature,
                        "maxOutputTokens": max_output_tokens,
                    },
                }
                try:
                    resp = await client.post(endpoint, json=payload)
                except httpx.HTTPError as exc:
                    logging.getLogger(__name__).warning("Gemini ReAct request failed: %s", exc)
                    return None
                if resp.status_code == 429:
                    self._gemini_cooldown_until = time.monotonic() + 45.0
                    return None
                if resp.status_code >= 400:
                    logging.getLogger(__name__).warning("Gemini ReAct HTTP %s: %s", resp.status_code, resp.text[:200])
                    return None

                data = resp.json()
                cands = data.get("candidates") or []
                if not cands:
                    return None
                content = cands[0].get("content") or {}
                parts = content.get("parts") or []
                fn_calls = [p for p in parts if isinstance(p, dict) and "functionCall" in p]
                if not fn_calls:
                    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and "text" in p).strip()
                    return {"reply": text, "provider": "gemini_react_tool_agent", "tool_calls_trace": trace} if text else None

                contents.append(content)
                call_specs = [
                    (
                        str(fc["functionCall"].get("name") or ""),
                        fc["functionCall"].get("args") if isinstance(fc["functionCall"].get("args"), dict) else {},
                    )
                    for fc in fn_calls
                ]
                results = await asyncio.gather(*(tool_executor(name, args) for name, args in call_specs))
                resp_parts: List[Dict[str, Any]] = []
                for (name, args), result in zip(call_specs, results):
                    trace.append({"tool": name, "args": args})
                    resp_parts.append({
                        "functionResponse": {
                            "name": name,
                            "response": {"result": result},
                        }
                    })
                contents.append({"role": "user", "parts": resp_parts})

            # Final synthesis pass if all steps spent calling tools
            try:
                final_resp = await client.post(
                    endpoint,
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": contents,
                        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens},
                    },
                )
                if final_resp.status_code == 200:
                    parts = (final_resp.json().get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and "text" in p).strip()
                    if text:
                        return {"reply": text, "provider": "gemini_react_tool_agent", "tool_calls_trace": trace}
            except httpx.HTTPError:
                pass
        return None

    async def _run_openai_compat_react(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        provider_name: str,
        system_prompt: str,
        user_message: str,
        history: List[Dict[str, Any]],
        tool_declarations: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]],
        max_steps: int,
        temperature: float,
        max_output_tokens: int,
        cooldown_on_auth_fail: bool = False,
    ) -> Dict[str, Any] | None:
        """Execute OpenAI-compatible /v1/chat/completions tool-calling ReAct loop."""
        import asyncio

        tools = [
            {
                "type": "function",
                "function": {
                    "name": td["name"],
                    "description": td.get("description", ""),
                    "parameters": self._lowercase_json_types(td.get("parameters", {"type": "object", "properties": {}})),
                },
            }
            for td in tool_declarations
        ]
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for item in history[-6:]:
            role = "assistant" if item.get("role") == "assistant" else "user"
            txt = str(item.get("text") or "").strip()
            if txt:
                messages.append({"role": role, "content": txt[:600]})
        messages.append({"role": "user", "content": user_message})
        trace: List[Dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=14.0) as client:
            for _ in range(max_steps):
                try:
                    resp = await client.post(
                        base_url,
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": model,
                            "messages": messages,
                            "tools": tools,
                            "temperature": temperature,
                            "max_tokens": max_output_tokens,
                        },
                    )
                except httpx.HTTPError:
                    return None
                if resp.status_code in (401, 402, 403, 429):
                    if cooldown_on_auth_fail:
                        self._freemodel_cooldown_until = time.monotonic() + 300.0
                    return None
                if resp.status_code >= 400:
                    return None

                msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    txt = str(msg.get("content") or "").strip()
                    return {"reply": txt, "provider": provider_name, "tool_calls_trace": trace} if txt else None

                messages.append(msg)
                call_specs = []
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            args = {}
                    except ValueError:
                        args = {}
                    call_specs.append((tc.get("id", "call"), str(fn.get("name") or ""), args))

                results = await asyncio.gather(*(tool_executor(name, args) for _, name, args in call_specs))
                for (tc_id, name, args), result in zip(call_specs, results):
                    trace.append({"tool": name, "args": args})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(result, default=str),
                    })
        return None

    async def run_tool_calling_agent(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: List[Dict[str, Any]],
        tool_declarations: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]],
        max_steps: int = 4,
        temperature: float = 0.15,
        max_output_tokens: int = 650,
    ) -> Dict[str, Any] | None:
        """Run an autonomous multi-step tool-calling AI agent across Gemini, OpenAI, or FreeModel."""
        if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("ALLOW_LIVE_LLM_IN_TESTS") != "1":
            return None

        gemini_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_AI_API_KEY", "").strip()
        )
        if gemini_key and time.monotonic() >= getattr(self, "_gemini_cooldown_until", 0.0):
            res = await self._run_gemini_react(
                gemini_key=gemini_key,
                system_prompt=system_prompt,
                user_message=user_message,
                history=history,
                tool_declarations=tool_declarations,
                tool_executor=tool_executor,
                max_steps=max_steps,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            if res is not None:
                return res

        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if openai_key:
            res = await self._run_openai_compat_react(
                api_key=openai_key,
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions").strip(),
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip(),
                provider_name="openai_react_tool_agent",
                system_prompt=system_prompt,
                user_message=user_message,
                history=history,
                tool_declarations=tool_declarations,
                tool_executor=tool_executor,
                max_steps=max_steps,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            if res is not None:
                return res

        fm_key = os.environ.get("FREEMODEL_API_KEY", "").strip()
        if fm_key and time.monotonic() >= getattr(self, "_freemodel_cooldown_until", 0.0):
            return await self._run_openai_compat_react(
                api_key=fm_key,
                base_url=os.environ.get("FREEMODEL_BASE_URL", "https://api.freemodel.dev/v1/chat/completions").strip(),
                model=os.environ.get("FREEMODEL_MODEL", "gpt-6.1-terra").strip() or "gpt-6.1-terra",
                provider_name="freemodel_react_tool_agent",
                system_prompt=system_prompt,
                user_message=user_message,
                history=history,
                tool_declarations=tool_declarations,
                tool_executor=tool_executor,
                max_steps=max_steps,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                cooldown_on_auth_fail=True,
            )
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
                "gemini-3.1-flash-lite",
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
            # Flow-only fallback: respect caller's calibrated ML threshold while guarding against overextended chasing
            stretched = (cand_dir == "LONG" and (rsi > 72.0 or ret20 > 15.0)) or (cand_dir == "SHORT" and (rsi < 28.0 or ret20 < -15.0))
            flow_floor = 0.56
            if symbol_context.get("ml_threshold") is not None:
                try:
                    flow_floor = max(0.38, min(0.65, float(symbol_context["ml_threshold"])))
                except (TypeError, ValueError):
                    flow_floor = 0.56
            decision = "TRADE" if (ml_probability >= flow_floor and not stretched) else ("TRADE" if ml_probability >= 0.40 and event.get("_legacy_threshold") else "NO_TRADE")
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
            return {
                "what_changed": "No material directional catalyst matched the headline.",
                "is_material": False,
                "expectation_gap": "LOW",
                "priced_in": "UNKNOWN",
                "bull_case": "No adverse catalyst flagged; rely on quantitative trend & risk filters.",
                "bear_case": "No verified fundamental catalyst supporting directional re-rating.",
                "invalidation_risk": "Unclassified headline fails deterministic catalyst gate.",
                "meta_confidence": 0.0,
                "quant_alignment": "NEUTRAL",
                "sentiment_label": "NEUTRAL",
                "impact_score": 0.0,
                "edge_exceeds_costs": False,
                "final_decision": "NO_TRADE",
            }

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

    def fetch_live_headlines(self, symbol: str, limit: int = 3) -> List[Dict[str, str]]:
        """Fetch recent live headlines via Yahoo Finance Search/RSS and Google News India RSS."""
        import email.utils
        import xml.etree.ElementTree as ET
        from urllib.parse import quote_plus

        clean_sym = symbol.strip().upper()
        max_n = max(1, min(limit, 8))

        # Check Redis / FakeRedis 5-minute TTL news cache before external HTTP requests
        r_client = None if os.environ.get("PYTEST_CURRENT_TEST") else self._get_cache_client()
        cache_key_r = f"apex:news_rss:{clean_sym}:{max_n}"
        if r_client is not None:
            try:
                cached = r_client.get(cache_key_r)
                if cached:
                    parsed_items = json.loads(cached)
                    if isinstance(parsed_items, list):
                        return parsed_items
            except Exception:
                pass

        seen: set[str] = set()
        out: List[Dict[str, str]] = []

        # Map NSE tickers cleanly so ambiguous tickers (e.g. TCS) don't match unrelated US companies
        alias_map = {}
        try:
            from intelligence.rss_ingester import AMBIGUOUS_TICKERS, COMPANY_ALIASES, NOISE_TERMS
            alias_map = COMPANY_ALIASES
            ambig = AMBIGUOUS_TICKERS
            noise = NOISE_TERMS
        except Exception:
            ambig, noise = set(), ()

        aliases = alias_map.get(clean_sym, ())
        is_ambig = clean_sym in ambig

        def _relevant(title: str) -> bool:
            low = title.lower()
            if any(term in low for term in noise):
                return False
            if is_ambig and aliases:
                return any(a in low for a in aliases)
            return True

        # 1. Try Yahoo Finance Search API first
        try:
            query_sym = "^NSEI" if clean_sym in ("NIFTY50", "NIFTY") else (clean_sym if clean_sym.endswith(".NS") else f"{clean_sym}.NS")
            url = f"https://query2.finance.yahoo.com/v1/finance/search?q={query_sym}&newsCount={max_n}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=3.5) as response:
                data = json.loads(response.read().decode())
                for item in (data.get("news") or []):
                    title = str(item.get("title") or "").strip()
                    if not title or title in seen or not _relevant(title):
                        continue
                    seen.add(title)
                    pub_ts = item.get("providerPublishTime")
                    pub_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(pub_ts))) if pub_ts else ""
                    out.append({
                        "headline": title,
                        "source": str(item.get("publisher") or "YahooFinanceLive"),
                        "published_at": pub_iso,
                    })
                    if len(out) >= max_n:
                        break
        except Exception:
            pass

        # 2. Fallback to Yahoo RSS + Google News India RSS (Moneycontrol / Economic Times India coverage)
        if len(out) < max_n:
            search_name = aliases[0] if aliases else ("NIFTY 50 India" if clean_sym in ("NIFTY50", "NIFTY") else f"{clean_sym} NSE stock")
            rss_urls = [
                ("YahooFinanceRSS", f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={'%5ENSEI' if clean_sym in ('NIFTY50', 'NIFTY') else clean_sym + '.NS'}"),
                ("GoogleNewsIndia", f"https://news.google.com/rss/search?q={quote_plus(search_name + ' NSE Moneycontrol OR Economic Times')}&hl=en-IN&gl=IN&ceid=IN:en"),
            ]
            for src_label, rss_url in rss_urls:
                if len(out) >= max_n:
                    break
                try:
                    req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=4.0) as resp:
                        root = ET.fromstring(resp.read())
                    for item in root.findall(".//item"):
                        title = str(item.findtext("title", default="") or "").strip()
                        if not title or title in seen or not _relevant(title):
                            continue
                        seen.add(title)
                        pub_raw = str(item.findtext("pubDate", default="") or "").strip()
                        pub_iso = ""
                        if pub_raw:
                            try:
                                pub_iso = email.utils.parsedate_to_datetime(pub_raw).isoformat()
                            except Exception:
                                pub_iso = pub_raw
                        source_el = item.findtext("source", default="") or src_label
                        out.append({
                            "headline": title,
                            "source": str(source_el),
                            "published_at": pub_iso,
                        })
                        if len(out) >= max_n:
                            break
                except Exception:
                    continue

        if r_client is not None and out:
            try:
                r_client.set(cache_key_r, json.dumps(out), ex=300)
            except Exception:
                pass
        return out

    def fetch_live_news(self, symbol: str) -> str:
        """Fetch live Yahoo Finance headline for an NSE symbol (15-min TTL cache)."""
        now = time.monotonic()
        cached_ts = getattr(self, "_live_news_ts", {}).get(symbol, 0.0)
        if symbol in self.live_news_cache and (cached_ts == 0.0 or (now - cached_ts) < 900.0):
            return self.live_news_cache[symbol]

        items = self.fetch_live_headlines(symbol, limit=1)
        headline = items[0]["headline"] if items else "NO_CATALYST"
        self.live_news_cache[symbol] = headline
        if hasattr(self, "_live_news_ts"):
            self._live_news_ts[symbol] = now
        return headline

    def _get_cache_client(self) -> Any:
        try:
            from services.ingestion import get_redis_client
            return get_redis_client()
        except Exception:
            return None

    def score_headlines_sentiment(
        self,
        headlines: List[Dict[str, Any]],
        symbol: str = "",
    ) -> Dict[str, Any]:
        """Aggregate multi-headline catalyst sentiment [-1, +1] plus 7-day rolling surprise score."""
        sym_u = str(symbol or "").strip().upper() or "MARKET"
        r_client = self._get_cache_client()

        def _surprise(current: float) -> tuple[float, float]:
            key = f"apex:news_hist:{sym_u}"
            history: list[float] = []
            if r_client is not None:
                try:
                    raw = r_client.get(key)
                    if raw:
                        history = [float(x) for x in json.loads(raw)]
                except Exception:
                    history = []
            baseline = float(sum(history) / len(history)) if history else 0.0
            surprise = round(max(-2.0, min(2.0, current - baseline)), 4)
            updated = (history + [round(current, 4)])[-42:]
            if r_client is not None and not os.environ.get("PYTEST_CURRENT_TEST"):
                try:
                    r_client.set(key, json.dumps(updated), ex=7 * 86400)
                except Exception:
                    pass
            return round(baseline, 4), surprise

        if not headlines:
            base_s, surp = _surprise(0.0)
            return {
                "score": 0.0,
                "baseline_7d": base_s,
                "surprise_score": surp,
                "sentiment": "NEUTRAL",
                "impact_score": 0.0,
                "headline": "No recent RSS catalyst",
                "headlines_count": 0,
                "material_count": 0,
                "hard_veto": False,
            }

        scores: list[float] = []
        veto_hit = False
        top_headline = ""
        material_hits = 0

        for item in headlines[:8]:
            hl = str(item.get("headline") or item.get("title") or "").strip()
            if not hl:
                continue
            if not top_headline:
                top_headline = hl
            if self._hard_veto_reason(hl):
                veto_hit = True
                scores.append(-0.85)
                material_hits += 1
                continue

            low = hl.lower()
            s = 0.0
            matched = False
            for phrase, weight in POSITIVE_CATALYST_TERMS:
                if phrase in low:
                    s += weight
                    matched = True
            for phrase, weight in NEGATIVE_CATALYST_TERMS:
                if phrase in low:
                    s += weight
                    matched = True
            if matched:
                material_hits += 1
            scores.append(max(-1.0, min(1.0, s)))

        if not scores:
            base_s, surp = _surprise(0.0)
            return {
                "score": 0.0,
                "baseline_7d": base_s,
                "surprise_score": surp,
                "sentiment": "NEUTRAL",
                "impact_score": 0.0,
                "headline": "No recent RSS catalyst",
                "headlines_count": 0,
                "material_count": 0,
                "hard_veto": False,
            }

        mat_scores = [x for x in scores if abs(x) > 1e-6]
        mean_score = float(sum(mat_scores) / len(mat_scores)) if mat_scores else 0.0
        mean_score = round(max(-1.0, min(1.0, mean_score)), 4)
        base_s, surp = _surprise(mean_score)
        label = "POSITIVE" if mean_score >= 0.15 else ("NEGATIVE" if mean_score <= -0.15 else "NEUTRAL")
        return {
            "score": mean_score,
            "baseline_7d": base_s,
            "surprise_score": surp,
            "sentiment": label,
            "impact_score": round(abs(mean_score), 4),
            "headline": top_headline,
            "headlines_count": len(scores),
            "material_count": material_hits,
            "hard_veto": veto_hit,
        }

    def analyze_event(
        self,
        event: Dict[str, Any],
        symbol_context: Dict[str, Any],
        ml_probability: float = 0.5,
        *,
        allow_llm_without_headline: bool = False,
    ) -> Dict[str, Any]:
        """Analyze catalyst + technical context, calling live LLM when configured or deterministic NLP otherwise."""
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
        llm_available = bool(openai_key or allow_gemini_or_freemodel)
        prompt = self.build_prompt(event, symbol_context, ml_probability)

        if has_real_headline and llm_available:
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

        if allow_llm_without_headline and llm_available:
            sw_key = round(float(symbol_context.get("predicted_15d_net_pct") or 0.0), 1)
            rsi_key = round(float(symbol_context.get("rsi", symbol_context.get("rsi14", 50.0)) or 50.0), 0)
            cache_key = f"QUANT|{event.get('symbol', '')}|{symbol_context.get('candidate_direction', 'LONG')}|{round(float(ml_probability), 2)}|{sw_key}|{rsi_key}"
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

        return self.analyze_catalyst_deterministic(event, symbol_context, ml_probability)


ai_debate_engine = AIDebateEngine()
