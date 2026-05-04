"""GLM-5.1 — third-vendor ablation only (decision_log §4 / §10).

Kept minimal because §10 lists this as the first thing to cut if time slips.
"""
from __future__ import annotations

from typing import Any

from ..config import get_settings
from ._client import chat_completion


async def call_glm_chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    response_format_json: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    s = get_settings()
    return await chat_completion(
        base_url=s.zhipu_base_url,
        api_key=s.zhipu_api_key,
        model=model or s.model_glm,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_json=response_format_json,
    )
