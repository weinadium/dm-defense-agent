"""MCP tool: read_persona — direct read of structured user archive."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from ..rag.persona_store import PersonaStore


@lru_cache(maxsize=1)
def _store() -> PersonaStore:
    return PersonaStore()


def read_persona(user_id: str = "default_user") -> dict[str, Any]:
    """Read user persona archive (基本盘 / 兴趣锚点 / 边界禁区 / 回复风格).

    Args:
        user_id: defaults to demo persona '小红'.
    """
    return _store().read(user_id=user_id)
