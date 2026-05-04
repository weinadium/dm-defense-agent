"""Route decision for β supervisor.

Mapping (decision_log §1 三栏路由 + §3 16 标签):
  C* → "alert"   (🟥 δ scam specialist)
  D* → "managed" (🟨 γ reply specialist)
  A*/B* → "human" (🟩 真人区, 不调用 specialist)

When multiple intent classes co-occur, risk wins. C > D > B > A in priority.
"""
from __future__ import annotations


def decide_route(intent_tags: list[str]) -> str:
    if not intent_tags:
        return "human"
    classes = {t[0] for t in intent_tags if t}
    if "C" in classes:
        return "alert"
    if "D" in classes:
        return "managed"
    return "human"  # A or B


def primary_intent(intent_tags: list[str]) -> str | None:
    """Pick the highest-priority single tag for downstream routing/templates."""
    if not intent_tags:
        return None
    for prefix in ("C", "D", "B", "A"):
        for t in intent_tags:
            if t.startswith(prefix):
                return t
    return intent_tags[0]
