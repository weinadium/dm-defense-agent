"""MCP tool surface (development_guide §5.3 / decision_log §4 'MCP 跨厂前瞻性').

Exposes three tools both as MCP server endpoints (for cross-vendor reuse)
and as direct Python callables that LangGraph nodes invoke in-process.

The dual-export pattern lets us:
- show MCP wiring on the resume / in PRD
- avoid an out-of-process IPC hop during normal runtime
"""
from .get_reply_template import get_reply_template
from .read_persona import read_persona
from .search_fingerprint import search_fingerprint

__all__ = [
    "search_fingerprint",
    "read_persona",
    "get_reply_template",
]
