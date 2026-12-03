"""Thin NVIDIA NIM client (OpenAI-compatible API at integrate.api.nvidia.com)."""
from __future__ import annotations

import time
from typing import Iterator

import config


class LLMError(RuntimeError):
    def __init__(self, message: str, retired: bool = False):
        super().__init__(message)
        self.retired = retired   # True for 404/410 (model missing or end-of-life)


class NvidiaLLM:
    def __init__(self, api_key: str, base_url: str = config.NVIDIA_BASE_URL):
        if not api_key:
            raise LLMError("Missing NVIDIA API key.")
        from openai import OpenAI  # imported lazily so the solver code runs without it
        self.client = OpenAI(base_url=base_url, api_key=api_key,
                             timeout=config.REQUEST_TIMEOUT, max_retries=0)

    def list_models(self) -> list[str] | None:
        """IDs currently served by the NVIDIA catalog (None if the lookup fails)."""
        try:
            return [m.id for m in self.client.models.list().data]
        except Exception:
            return None

    def chat(self, model: str, messages: list[dict], temperature: float = 0.3,
             max_tokens: int = 1024, retries: int = 3) -> str:
        last = None
        for attempt in range(retries):
            try:
                r = self.client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens)
                return (r.choices[0].message.content or "").strip()
            except Exception as exc:  # network, rate-limit, bad model id ...
                last = exc
                if _is_fatal(exc):
                    break
                time.sleep(1.5 * (2 ** attempt))
        raise LLMError(_explain(last, model), retired=_is_retired(last))

    def stream(self, model: str, messages: list[dict], temperature: float = 0.4,
               max_tokens: int = 1500, fallback_model: str | None = None) -> Iterator[str]:
        for m in [model] + ([fallback_model] if fallback_model and fallback_model != model else []):
            try:
                resp = self.client.chat.completions.create(
                    model=m, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, stream=True)
                for chunk in resp:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as exc:
                err = exc
                continue
        raise LLMError(_explain(err, model), retired=_is_retired(err))


def _is_retired(exc) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("410", "404", "end of life", "no longer available", "not found"))


def _is_fatal(exc: Exception) -> bool:
    text = str(exc).lower()
    return _is_retired(exc) or any(k in text for k in ("401", "403", "invalid api key", "unauthorized"))


def _explain(exc: Exception | None, model: str) -> str:
    text = str(exc) if exc else "unknown error"
    low = text.lower()
    if "401" in low or "unauthorized" in low or "api key" in low:
        return "NVIDIA API rejected the key (401/403). Check NVIDIA_API_KEY."
    if _is_retired(exc):
        return f"Model '{model}' is retired or unavailable (404/410). Pick another ID from build.nvidia.com in .env."
    if "429" in low or "rate" in low:
        return "NVIDIA API rate limit reached. Wait a moment and retry."
    return f"NVIDIA API error for '{model}': {text[:300]}"
