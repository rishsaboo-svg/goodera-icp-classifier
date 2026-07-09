"""
Pluggable LLM layer — bring your own key / provider.

The classifier's PROMPTS and Pydantic SCHEMAS live in icp_classifier.py and are
provider-agnostic. This module only handles TRANSPORT: it turns
(system, user, schema) -> a validated Pydantic object, using whichever provider is
selected via env vars. Switching providers is a config change, never a code change.

Selection (env):
    LLM_PROVIDER   "anthropic" (default) | "openai"
    LLM_MODEL      model id (default: claude-opus-4-8 for anthropic; required for openai)
    LLM_BASE_URL   optional OpenAI-compatible endpoint (Gemini / OpenRouter / Groq / Ollama / LiteLLM)
    key            ANTHROPIC_API_KEY | OPENAI_API_KEY | LLM_API_KEY (generic fallback, any provider)

"openai" here means "the OpenAI SDK", which speaks to any OpenAI-compatible endpoint
via LLM_BASE_URL — so one backend covers OpenAI, Gemini (compat), OpenRouter, Groq,
Together, Fireworks, local Ollama/LM Studio, LiteLLM, etc.
"""

from __future__ import annotations

import os
from typing import Type

from pydantic import BaseModel

MAX_TOKENS = 500


class _AnthropicLLM:
    """Native Anthropic SDK with structured outputs (messages.parse)."""

    def __init__(self) -> None:
        from anthropic import Anthropic  # lazy import

        self.model = os.environ.get("LLM_MODEL") or os.environ.get("ICP_MODEL") or "claude-opus-4-8"
        key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("LLM_API_KEY")
        self.client = Anthropic(api_key=key) if key else Anthropic()

    def structured(self, system: str, user: str, schema: Type[BaseModel]) -> BaseModel:
        r = self.client.messages.parse(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        return r.parsed_output


class _OpenAICompatLLM:
    """OpenAI SDK — also speaks to any OpenAI-compatible endpoint via LLM_BASE_URL."""

    def __init__(self) -> None:
        from openai import OpenAI  # lazy import

        self.model = os.environ.get("LLM_MODEL")
        if not self.model:
            raise ValueError(
                "Set LLM_MODEL for the 'openai' provider "
                "(e.g. gpt-4.1-mini, gemini-2.0-flash, llama-3.3-70b-versatile)."
            )
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        base = os.environ.get("LLM_BASE_URL")
        self.client = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)

    def structured(self, system: str, user: str, schema: Type[BaseModel]) -> BaseModel:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # Preferred: native structured parse (OpenAI + providers that support json_schema).
        try:
            r = self.client.beta.chat.completions.parse(
                model=self.model, messages=msgs, response_format=schema, max_tokens=MAX_TOKENS
            )
            parsed = r.choices[0].message.parsed
            if parsed is not None:
                return parsed
        except Exception:
            pass
        # Fallback for providers without json_schema support: ask for JSON, validate with Pydantic.
        msgs[0]["content"] = (
            system
            + "\n\nRespond with ONLY a JSON object matching this schema (no prose):\n"
            + str(schema.model_json_schema())
        )
        r = self.client.chat.completions.create(
            model=self.model,
            messages=msgs,
            response_format={"type": "json_object"},
            max_tokens=MAX_TOKENS,
        )
        return schema.model_validate_json(r.choices[0].message.content)


def get_llm():
    provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
    if provider == "anthropic":
        return _AnthropicLLM()
    if provider in ("openai", "openai-compatible", "compat"):
        return _OpenAICompatLLM()
    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. Use 'anthropic' (default) or 'openai' "
        f"(the OpenAI backend also serves any OpenAI-compatible endpoint via LLM_BASE_URL)."
    )
