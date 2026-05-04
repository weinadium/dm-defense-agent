"""DeepSeek V4 Flash — β supervisor / behavior-tag classifier.

Per decision_log §4: high-frequency low-cost tier, used by supervisor for
intent triage and message-level behavior tagging.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from ..config import get_settings
from ._client import LLMError, chat_completion, parse_json_content
from .qwen import call_qwen_chat

logger = logging.getLogger(__name__)

# Time-based circuit breaker: when DeepSeek fails we mark it unavailable
# until `monotonic() >= _DEEPSEEK_UNAVAILABLE_UNTIL`. Subsequent supervisor
# calls bypass the 4 s timeout and go straight to Qwen until the window
# expires, then we re-probe DeepSeek automatically. Replaces an earlier
# permanent-latch design that locked the process into Qwen after a single
# transient failure.
_DEEPSEEK_UNAVAILABLE_UNTIL: float = 0.0
_DEEPSEEK_FAILURE_COOLDOWN_S: float = 60.0


async def call_deepseek_chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    response_format_json: bool = False,
    model: str | None = None,
    timeout_s: float = 30.0,
    attempts: int = 3,
) -> dict[str, Any]:
    s = get_settings()
    return await chat_completion(
        base_url=s.deepseek_base_url,
        api_key=s.deepseek_api_key,
        model=model or s.model_deepseek,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_json=response_format_json,
        timeout_s=timeout_s,
        attempts=attempts,
    )


async def call_deepseek_intent(
    *, system_prompt: str, user_prompt: str
) -> dict[str, Any]:
    """Supervisor intent classification — prefer DeepSeek, fast-fallback to Qwen."""
    global _DEEPSEEK_UNAVAILABLE_UNTIL
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    now = time.monotonic()
    if now < _DEEPSEEK_UNAVAILABLE_UNTIL:
        res = await call_qwen_chat(
            messages=messages,
            temperature=0.0,
            max_tokens=512,
            response_format_json=True,
        )
        res["fallback_model"] = "qwen"
        res["json"] = parse_json_content(res["content"])
        return res
    try:
        res = await call_deepseek_chat(
            messages=messages,
            temperature=0.0,
            max_tokens=512,
            response_format_json=True,
            timeout_s=4.0,
            attempts=1,
        )
    except (httpx.HTTPError, LLMError) as e:
        _DEEPSEEK_UNAVAILABLE_UNTIL = now + _DEEPSEEK_FAILURE_COOLDOWN_S
        logger.warning(
            "DeepSeek supervisor failed, falling back to Qwen for %ss: %s",
            _DEEPSEEK_FAILURE_COOLDOWN_S, e,
        )
        res = await call_qwen_chat(
            messages=messages,
            temperature=0.0,
            max_tokens=512,
            response_format_json=True,
        )
        res["fallback_model"] = "qwen"
    res["json"] = parse_json_content(res["content"])
    return res
