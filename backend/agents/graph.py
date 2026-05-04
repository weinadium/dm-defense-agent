"""LangGraph supervisor-specialist orchestration (development_guide §5.1).

  supervisor (β)
       │
       ├── route == "alert"   → specialist_scam (δ)   → END
       ├── route == "managed" → specialist_reply (γ)  → END
       └── route == "human"                           → END
"""
from __future__ import annotations

import logging
from functools import lru_cache

from langgraph.graph import END, StateGraph

from .specialist_reply import specialist_reply_node
from .specialist_scam import specialist_scam_node
from .state import State, empty_state
from .supervisor import supervisor_node

logger = logging.getLogger(__name__)

__all__ = ["State", "empty_state", "build_agent", "get_agent"]


def _route_fn(state: State) -> str:
    route = state.get("route", "human")
    if route == "alert":
        return "scam"
    if route == "managed":
        return "reply"
    return "end"


def build_agent():
    """Compile a fresh LangGraph instance. Use `get_agent()` for the cached one."""
    graph = StateGraph(State)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("scam", specialist_scam_node)
    graph.add_node("reply", specialist_reply_node)

    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        _route_fn,
        {"scam": "scam", "reply": "reply", "end": END},
    )
    graph.add_edge("scam", END)
    graph.add_edge("reply", END)
    return graph.compile()


@lru_cache(maxsize=1)
def get_agent():
    return build_agent()
