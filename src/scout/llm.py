"""Model access: one place that knows about providers, retries and fallbacks."""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from .config import Settings, settings

log = logging.getLogger(__name__)


def get_llm(cfg: Settings | None = None, temperature: float | None = None) -> BaseChatModel:
    """Return a chat model for the configured provider.

    groq:   GROQ_API_KEY   (free tier, default)
    openai: OPENAI_API_KEY
    """
    cfg = cfg or settings()
    key = "OPENAI_API_KEY" if cfg.provider == "openai" else "GROQ_API_KEY"
    if not os.getenv(key):
        raise StructuredOutputError("No model key configured")
    temp = cfg.temperature if temperature is None else temperature
    if cfg.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=cfg.model, temperature=temp, timeout=12, max_retries=0)
    from langchain_groq import ChatGroq

    return ChatGroq(model=cfg.model, temperature=temp, timeout=12, max_retries=0)


class StructuredOutputError(RuntimeError):
    pass


def _runner(llm: BaseChatModel, schema: type[BaseModel]):
    """Prefer JSON-schema structured output.

    On Groq, tool-calling structured output fails when a small model decides to
    answer in prose instead of calling the tool ("tool choice is required, but
    model did not call a tool"). json_schema mode makes the response format part
    of the request, so the model cannot answer in the wrong shape. Providers that
    do not support the method fall back to tool calling.
    """
    try:
        return llm.with_structured_output(schema, method="json_schema")
    except (TypeError, ValueError):
        return llm.with_structured_output(schema)


def structured(
    schema: type[BaseModel],
    messages: Sequence[BaseMessage] | str,
    llm: BaseChatModel | None = None,
    attempts: int = 4,
) -> BaseModel:
    """Structured output with one retry, then a clear failure.

    The retry exists because free-tier providers occasionally return a tool call
    that does not match the schema. Callers decide what to do when both attempts
    fail; the graph keeps going with the numbers it already has.
    """
    llm = llm or get_llm()
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            result = _runner(llm, schema).invoke(messages)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:  # provider error, validation error, rate limit
            last_error = exc
            log.warning("structured output attempt %s/%s failed: %s", attempt, attempts, type(exc).__name__)
            if _is_rate_limit(exc) and attempt < attempts:
                time.sleep(_retry_after(exc, default=6.0 * attempt))
                continue
    raise StructuredOutputError(str(last_error))


def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}"
    return "429" in text or "RateLimit" in text or "rate_limit" in text


def _retry_after(exc: Exception, default: float = 6.0) -> float:
    """Honour the provider's 'try again in Ns' hint when it gives one."""
    headers = getattr(getattr(exc, "response", None), "headers", {})
    try:
        seconds = float(headers.get("Retry-After", ""))
        if 0 <= seconds <= 20:
            return seconds + 0.25
    except (TypeError, ValueError):
        pass
    match = re.search(r"try again in ([0-9.]+)\s*(ms|s)\b", str(exc), re.I)
    if match:
        seconds = float(match.group(1)) / (1000 if match.group(2).lower() == "ms" else 1)
        return min(20.0, seconds + 0.5)
    return default


def invoke_tool_selection(model, messages, on_retry):
    """Retry a rate-limited model turn before falling back. No tool runs here."""
    for attempt in range(1, 4):
        try:
            return model.invoke(messages)
        except Exception as exc:
            if attempt == 3 or not _is_rate_limit(exc):
                raise
            delay = _retry_after(exc, default=2.0 * attempt)
            on_retry(attempt, delay)
            time.sleep(delay)


def tool_llm(tools: list[Any], cfg: Settings | None = None) -> BaseChatModel:
    """The chat model with the jobs API tool bound, for the fetch node."""
    return get_llm(cfg).bind_tools(tools)
