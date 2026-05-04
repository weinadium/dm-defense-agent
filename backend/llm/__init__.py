"""LLM client layer.

Per decision_log.md §4 the project uses three OpenAI-compatible endpoints
(DeepSeek / Qwen via DashScope / GLM via 智谱).  Each `call_*` helper here
encodes the assignment from §4 — supervisor uses DeepSeek, scam-judge and
reply-gen use Qwen, GLM is reserved for ablation.
"""
from .deepseek import call_deepseek_chat, call_deepseek_intent
from .glm import call_glm_chat
from .qwen import call_qwen_chat, call_qwen_judge, call_qwen_reply

__all__ = [
    "call_deepseek_chat",
    "call_deepseek_intent",
    "call_qwen_chat",
    "call_qwen_judge",
    "call_qwen_reply",
    "call_glm_chat",
]
