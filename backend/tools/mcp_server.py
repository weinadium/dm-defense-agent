"""MCP server registration (decision_log §4 'MCP 跨厂前瞻性').

Run as: ``python -m backend.tools.mcp_server``

The same callables are also imported in-process by LangGraph nodes — this
file just exists so a Claude/OpenAI/任意 MCP client can hit our tools over
stdio without touching the agent stack.
"""
from __future__ import annotations

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as e:  # pragma: no cover - optional during dev
    raise SystemExit(
        "mcp package not installed. `pip install mcp` (see backend/pyproject.toml)."
    ) from e

from .get_reply_template import get_reply_template as _get_reply_template
from .read_persona import read_persona as _read_persona
from .search_fingerprint import search_fingerprint as _search_fingerprint

mcp = FastMCP("dm-defense-tools")


@mcp.tool()
def search_fingerprint(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Vector-recall 黑产话术指纹 (facts 层 RAG)."""
    return _search_fingerprint(query, top_k=top_k)


@mcp.tool()
def read_persona(user_id: str = "default_user") -> dict[str, Any]:
    """Read user persona archive (基本盘/兴趣锚点/边界禁区/回复风格)."""
    return _read_persona(user_id=user_id)


@mcp.tool()
def get_reply_template(intent: str, persona: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get persona-aware reply template hint for γ generation."""
    return _get_reply_template(intent=intent, persona=persona)


if __name__ == "__main__":
    mcp.run()
