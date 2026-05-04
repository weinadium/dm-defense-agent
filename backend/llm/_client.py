"""Shared OpenAI-compatible HTTP client.

DeepSeek / Qwen-DashScope-compat / GLM all expose the OpenAI Chat Completions
schema, so we keep one tiny client and parameterize base_url + api_key + model.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


async def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1024,
    response_format_json: bool = False,
    timeout_s: float = 30.0,
    attempts: int = 3,
) -> dict[str, Any]:
    """Call an OpenAI-compatible /chat/completions endpoint.

    Returns dict with keys: ``content`` (str), ``raw`` (full response),
    ``usage`` (dict or None), ``latency_ms`` (int).
    """
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format_json:
        body["response_format"] = {"type": "json_object"}

    retryer = AsyncRetrying(
        reraise=True,
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((httpx.HTTPError, LLMError)),
    )
    async for attempt in retryer:
        with attempt:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(url, headers=headers, json=body)
                if resp.status_code >= 400:
                    raise LLMError(f"{model} HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()

            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError) as e:
                raise LLMError(f"{model} unexpected payload: {data}") from e

            return {
                "content": content,
                "raw": data,
                "usage": data.get("usage"),
                "latency_ms": int(resp.elapsed.total_seconds() * 1000),
            }
    raise LLMError(f"{model} failed after {attempts} attempts")


def parse_json_content(content: str) -> dict[str, Any]:
    """LLMs sometimes wrap JSON in ```json fences or prepend prose; strip both.

    Strategy: try strict json.loads first; on failure, fall back to extracting
    the first balanced ``{...}`` block. This handles models that emit a leading
    digit / bullet / "thinking" line before the JSON body.
    """
    text = content.strip()
    # Strip optional ``` fences (with or without ``json`` tag)
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: scan for first balanced { ... } using bracket counting.
    start = text.find("{")
    if start < 0:
        raise LLMError(f"no JSON object found in content: {content[:200]!r}")
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                return json.loads(candidate)
    raise LLMError(f"unbalanced JSON braces in content: {content[:200]!r}")
