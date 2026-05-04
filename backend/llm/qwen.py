"""Qwen 3.6 Max — δ scam-judge / γ reply-gen.

Per decision_log §4: complex-judgement tier. Falls back to Qwen 3.5 Max if
the preview model returns 5xx (development_guide §11.1).
"""
from __future__ import annotations

import logging
from typing import Any

from ..config import get_settings
from ._client import LLMError, chat_completion, parse_json_content

logger = logging.getLogger(__name__)


async def call_qwen_chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1536,
    response_format_json: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    s = get_settings()
    primary = model or s.model_qwen
    try:
        return await chat_completion(
            base_url=s.dashscope_base_url,
            api_key=s.dashscope_api_key,
            model=primary,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format_json=response_format_json,
        )
    except LLMError as e:
        # Preview tier instability fallback per §11.1.
        if "503" in str(e) or "preview" in str(e).lower():
            logger.warning("Qwen %s failed, falling back to %s", primary, s.model_qwen_fallback)
            return await chat_completion(
                base_url=s.dashscope_base_url,
                api_key=s.dashscope_api_key,
                model=s.model_qwen_fallback,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format_json=response_format_json,
            )
        raise


async def call_qwen_judge(*, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """δ scam scenario judgement — JSON-mode."""
    res = await call_qwen_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=3072,
        response_format_json=True,
    )
    res["json"] = parse_json_content(res["content"])
    return res


async def call_qwen_reply(*, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """γ reply generation — natural-language, slightly higher temp."""
    return await call_qwen_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=256,
        response_format_json=False,
    )
