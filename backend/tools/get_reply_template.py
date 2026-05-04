"""MCP tool: get_reply_template — pick template family for γ reply-gen.

Templates are intent-conditioned and persona-aware. Per decision_log §3.2
+ §1 (γ specialist), the goal is *boundary-safe* polite-cool replies for
low-value harassment (D 类), with no boundary-禁区 violations.
"""
from __future__ import annotations

from typing import Any

# Template families keyed by intent. Filled in at γ-gen time with persona slots.
_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "D1": [  # 在吗党 / 无效寒暄
        {"id": "D1_polite_close",
         "tmpl": "在的, 现在不太方便聊天.",
         "tone": "礼貌冷淡"},
        {"id": "D1_short_ack",
         "tmpl": "嗯, 在.",
         "tone": "简短"},
    ],
    "D2": [  # 已读不回型
        {"id": "D2_no_reply",
         "tmpl": "",
         "tone": "不回复"},
    ],
    "D3": [  # 敷衍单字回复型 -> 我方亦极简
        {"id": "D3_minimal",
         "tmpl": "嗯.",
         "tone": "极简"},
    ],
    "D4": [  # 情绪化攻击 / 挑衅
        {"id": "D4_disengage",
         "tmpl": "我们应该不太合适, 各自加油.",
         "tone": "礼貌结束对话"},
    ],
    "B1": [  # 约 -> 礼貌但守边界
        {"id": "B1_decline_offline",
         "tmpl": "暂时没考虑约线下, 抱歉.",
         "tone": "礼貌拒绝"},
    ],
    "B3": [  # 情绪树洞 -> 简短共情后退场
        {"id": "B3_brief_empathy",
         "tmpl": "听起来不容易, 但我不太适合做这种倾诉对象.",
         "tone": "短共情"},
    ],
}


def get_reply_template(intent: str, persona: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a template hint for γ reply-gen.

    Args:
        intent: 对话级 intent code, e.g. "D1", "B3".
        persona: 用户人设, used to honour 边界禁区 + 回复风格.
    """
    family = _TEMPLATES.get(intent)
    if not family:
        family = _TEMPLATES["D1"]  # safe default
    chosen = family[0]

    # Surface persona constraints so γ prompt can echo them.
    constraints: dict[str, Any] = {}
    if persona:
        style = persona.get("回复风格", {})
        constraints = {
            "语气": style.get("语气", "礼貌冷淡"),
            "长度": style.get("长度", "简短"),
            "emoji": style.get("emoji", "不用"),
            "称呼": style.get("称呼", "不称呼对方"),
            "避用词": style.get("避用词", []),
            "边界禁区": persona.get("边界禁区", []),
        }

    return {
        "template_id": chosen["id"],
        "template_text": chosen["tmpl"],
        "tone": chosen["tone"],
        "intent": intent,
        "style_constraints": constraints,
    }
