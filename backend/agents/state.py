"""LangGraph State TypedDict (development_guide §5.1).

We split this out from graph.py so unit tests can import the type without
triggering LangGraph's heavy import.
"""
from __future__ import annotations

from typing import Any, TypedDict


class State(TypedDict, total=False):
    # ----- inputs -----
    messages: list[dict[str, Any]]   # 对话历史 [{from, text, ts?, ...}]
    current_msg: str
    user_id: str

    # ----- supervisor outputs -----
    behavior_tags: list[str]         # 消息级行为标
    intent_tags: list[str]           # 对话级人设标
    intent_confidence: dict[str, float]
    route: str                       # "alert" | "managed" | "human"

    # ----- δ scam-specialist outputs -----
    scenario_match: dict[str, Any] | None
    evidence_chain: list[dict[str, Any]]
    rag_recall: list[dict[str, Any]]   # raw fingerprint hits (for debug panel)

    # ----- γ reply-specialist outputs -----
    reply: str | None
    reply_template_id: str | None

    # ----- observability -----
    tool_calls: list[dict[str, Any]]   # for debug panel
    rationale: dict[str, str]          # per-node rationale strings


def empty_state() -> State:
    return {
        "messages": [],
        "current_msg": "",
        "user_id": "default_user",
        "behavior_tags": [],
        "intent_tags": [],
        "intent_confidence": {},
        "route": "human",
        "scenario_match": None,
        "evidence_chain": [],
        "rag_recall": [],
        "reply": None,
        "reply_template_id": None,
        "tool_calls": [],
        "rationale": {},
    }
