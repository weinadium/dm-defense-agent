"""β Supervisor node — DeepSeek V4 Flash intent triage."""
from __future__ import annotations

import json
import logging

from ..llm import call_deepseek_intent
from ..prompts import load_prompt
from ._routing import decide_route
from .state import State

logger = logging.getLogger(__name__)


async def supervisor_node(state: State) -> State:
    history = state.get("messages", [])
    current = state.get("current_msg", "")

    sys = load_prompt("supervisor_intent")
    # Re-use the same body as user prompt with placeholders filled — the system
    # message holds the schema, the user message holds the data.
    user_prompt = (
        f"历史对话:\n{json.dumps(history, ensure_ascii=False)}\n\n"
        f"当前消息:\n{current}"
    )

    res = await call_deepseek_intent(system_prompt=sys, user_prompt=user_prompt)
    j = res["json"]

    behavior = list(j.get("behavior_tags", []))
    intent = list(j.get("intent_tags", []))
    state["behavior_tags"] = behavior
    state["intent_tags"] = intent
    state["intent_confidence"] = dict(j.get("intent_confidence", {}))
    state["route"] = decide_route(intent)
    state.setdefault("rationale", {})["supervisor"] = j.get("rationale", "")
    state.setdefault("tool_calls", []).append({
        "node": "supervisor",
        "model": res.get("fallback_model", "deepseek"),
        "latency_ms": res.get("latency_ms"),
        "usage": res.get("usage"),
    })
    return state
