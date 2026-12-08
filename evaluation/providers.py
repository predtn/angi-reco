"""The three LLM providers compared for dish vectors, all with the production prompt and schema.

- openai: the production scorer's request (Chat Completions, strict JSON schema), LLM_API_KEY /
  LLM_MODEL of the service, or EVAL_OPENAI_API_KEY / EVAL_OPENAI_MODEL.
- gemini: Gemini's OpenAI-compatible endpoint with the same strict JSON schema
  (EVAL_GEMINI_API_KEY, EVAL_GEMINI_MODEL).
- claude: the Anthropic SDK, structured output (output_config.format) with the same schema
  (EVAL_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY; EVAL_CLAUDE_MODEL, default claude-opus-5-5).

Prices are USD per 1M tokens, set with EVAL_<PROVIDER>_PRICE_IN / _PRICE_OUT; without them the
report shows tokens only. Claude defaults to the published Opus 5.5 price.
"""

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

from app.services.dish_scorer import _RESPONSE_FORMAT, _SYSTEM_PROMPT
from evaluation.common import env

SCHEMA: dict[str, Any] = _RESPONSE_FORMAT["json_schema"]["schema"]
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CLAUDE_DEFAULT_MODEL = "claude-opus-5-5"
# Published Claude Opus 5.5 price (USD / 1M tokens): input 4, output 20.
CLAUDE_DEFAULT_PRICE = (4.0, 20.0)


def user_message(name: str, description: str | None) -> str:
    """The production scorer's user message (dish_scorer.OpenAIDishScorer.score)."""
    return f"Name: {name}\nDescription: {description or '(none)'}"


@dataclass
class Call:
    scores: dict[str, Any] | None
    error: str | None
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None


class Provider(Protocol):
    key: str
    model: str
    price: tuple[float, float] | None

    async def score(self, name: str, description: str | None) -> Call: ...


def _price(values: dict[str, str], key: str) -> tuple[float, float] | None:
    p_in = values.get(f"EVAL_{key.upper()}_PRICE_IN")
    p_out = values.get(f"EVAL_{key.upper()}_PRICE_OUT")
    if p_in and p_out:
        return float(p_in), float(p_out)
    return None


def _parse(content: str | None) -> dict[str, Any]:
    if not content:
        raise ValueError("empty content")
    raw = json.loads(content)
    if not isinstance(raw, dict):
        raise ValueError("JSON is not an object")
    return raw


class OpenAICompatible:
    """OpenAI, and Gemini through its OpenAI-compatible endpoint."""

    def __init__(self, key: str, api_key: str, model: str, base_url: str | None, price) -> None:
        from openai import AsyncOpenAI

        self.key = key
        self.model = model
        self.price = price
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=60, max_retries=2)

    async def score(self, name: str, description: str | None) -> Call:
        from openai import OpenAIError

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_message(name, description)},
                ],
                response_format=_RESPONSE_FORMAT,
            )
        except OpenAIError as exc:
            return Call(
                None, f"{type(exc).__name__}: {exc}", time.perf_counter() - started, None, None
            )
        latency = time.perf_counter() - started
        usage = response.usage
        tokens_in = usage.prompt_tokens if usage else None
        tokens_out = usage.completion_tokens if usage else None
        try:
            content = response.choices[0].message.content if response.choices else None
            return Call(_parse(content), None, latency, tokens_in, tokens_out)
        except (ValueError, json.JSONDecodeError) as exc:
            return Call(None, f"invalid output: {exc}", latency, tokens_in, tokens_out)


class Claude:
    def __init__(self, api_key: str, model: str, price) -> None:
        import anthropic

        self.key = "claude"
        self.model = model
        self.price = price
        self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=120, max_retries=2)

    async def score(self, name: str, description: str | None) -> Call:
        import anthropic

        started = time.perf_counter()
        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message(name, description)}],
                # Scoring 12 dimensions is a routine task: low effort keeps cost and latency down.
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": SCHEMA},
                },
            )
        except anthropic.APIStatusError as exc:
            return Call(
                None,
                f"{type(exc).__name__} {exc.status_code}: {exc.message}",
                time.perf_counter() - started,
                None,
                None,
            )
        except anthropic.APIConnectionError as exc:
            return Call(
                None, f"{type(exc).__name__}: {exc}", time.perf_counter() - started, None, None
            )
        latency = time.perf_counter() - started
        tokens_in = response.usage.input_tokens
        tokens_out = response.usage.output_tokens
        if response.stop_reason == "refusal":
            return Call(None, "refusal", latency, tokens_in, tokens_out)
        text = next((block.text for block in response.content if block.type == "text"), None)
        try:
            return Call(_parse(text), None, latency, tokens_in, tokens_out)
        except (ValueError, json.JSONDecodeError) as exc:
            return Call(None, f"invalid output: {exc}", latency, tokens_in, tokens_out)


def available() -> dict[str, Provider | str]:
    """Each provider, or the reason it cannot run (missing key or model)."""
    values = env()
    providers: dict[str, Provider | str] = {}

    key = values.get("EVAL_OPENAI_API_KEY") or values.get("LLM_API_KEY")
    model = values.get("EVAL_OPENAI_MODEL") or values.get("LLM_MODEL")
    if key and model:
        base = values.get("EVAL_OPENAI_BASE_URL") or values.get("LLM_BASE_URL") or None
        providers["openai"] = OpenAICompatible("openai", key, model, base, _price(values, "openai"))
    else:
        providers["openai"] = "LLM_API_KEY / LLM_MODEL (or EVAL_OPENAI_*) not set"

    key = values.get("EVAL_GEMINI_API_KEY")
    model = values.get("EVAL_GEMINI_MODEL")
    if key and model:
        providers["gemini"] = OpenAICompatible(
            "gemini", key, model, GEMINI_BASE_URL, _price(values, "gemini")
        )
    else:
        providers["gemini"] = "EVAL_GEMINI_API_KEY / EVAL_GEMINI_MODEL not set"

    key = values.get("EVAL_ANTHROPIC_API_KEY") or values.get("ANTHROPIC_API_KEY")
    if key:
        model = values.get("EVAL_CLAUDE_MODEL") or CLAUDE_DEFAULT_MODEL
        price = _price(values, "claude") or (
            CLAUDE_DEFAULT_PRICE if model == CLAUDE_DEFAULT_MODEL else None
        )
        providers["claude"] = Claude(key, model, price)
    else:
        providers["claude"] = "EVAL_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY) not set"
    return providers
