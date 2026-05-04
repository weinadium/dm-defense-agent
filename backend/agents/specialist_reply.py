"""γ Reply specialist — Qwen 3.6 Max + persona archive + template fill."""
from __future__ import annotations

import json
import logging
import re

from ..llm import call_qwen_reply
from ..prompts import load_prompt
from ..tools import get_reply_template, read_persona
from ._routing import primary_intent
from .state import State

logger = logging.getLogger(__name__)


_NONCOMPLIANT_MARKERS = (
    "**",        # markdown bold
    "1.",        # numbered list opener
    "1)",
    "* ",        # markdown bullet
    "- ",
    "回复:",
    "回复：",
    "Output:",
    "Reply:",
    "分析",
    "Analyze",
    "Step ",
    "步骤",
)


def _sanitize_reply(raw: str, fallback_template: str) -> str:
    """LLMs (esp. proxied glm-5.1) sometimes dump reasoning instead of bare reply.
    Detect non-compliant output and fall back to the deterministic template text.
    """
    text = (raw or "").strip().strip("`").strip('"').strip()
    if not text:
        return ""

    too_long = len(text) > 80
    has_marker = any(m in text for m in _NONCOMPLIANT_MARKERS)
    multiline = "\n" in text

    if too_long or has_marker or multiline:
        last = text.splitlines()[-1].strip(" `\"'*-").strip()
        last_clean = re.sub(r"^[\d.)、]+\s*", "", last)
        if last_clean and len(last_clean) <= 60 and not any(
            m in last_clean for m in _NONCOMPLIANT_MARKERS
        ):
            return last_clean
        return fallback_template
    return text


async def specialist_reply_node(state: State) -> State:
    current = state.get("current_msg", "")
    history = state.get("messages", [])
    user_id = state.get("user_id", "default_user")

    persona = read_persona(user_id=user_id)
    state.setdefault("tool_calls", []).append({
        "node": "reply.read_persona",
        "args": {"user_id": user_id},
    })

    intent = primary_intent(state.get("intent_tags", [])) or "D1"
    template = get_reply_template(intent=intent, persona=persona)
    state["reply_template_id"] = template["template_id"]
    state["tool_calls"].append({
        "node": "reply.get_reply_template",
        "args": {"intent": intent},
        "result": template,
    })

    # D2 (已读不回型): 模板已经规定不回 -> 直接 short-circuit, 省 LLM 调用.
    if template.get("template_id") == "D2_no_reply":
        state["reply"] = ""
        state.setdefault("rationale", {})["reply"] = "D2 已读不回型, 不回复."
        return state

    sys = load_prompt("specialist_reply_gen")
    user_prompt = (
        f"用户人设档案:\n{json.dumps(persona, ensure_ascii=False)}\n\n"
        f"模板 hint:\n{json.dumps(template, ensure_ascii=False)}\n\n"
        f"当前对方消息:\n{current}\n\n"
        f"对话历史:\n{json.dumps(history, ensure_ascii=False)}"
    )

    res = await call_qwen_reply(system_prompt=sys, user_prompt=user_prompt)
    raw_reply = res.get("content") or ""
    sanitized = _sanitize_reply(raw_reply, template["template_text"])

    state["reply"] = sanitized
    used_fallback = sanitized != raw_reply.strip().strip("`").strip('"').strip()
    state.setdefault("rationale", {})["reply"] = (
        f"intent={intent} template={template['template_id']} "
        f"长度={template['style_constraints'].get('长度')}"
        f"{' [fallback→template]' if used_fallback else ''}"
    )
    state["tool_calls"].append({
        "node": "reply.qwen_reply",
        "model": "qwen3.6-max-preview",
        "latency_ms": res.get("latency_ms"),
        "usage": res.get("usage"),
        "fallback_used": used_fallback,
    })
    return state
