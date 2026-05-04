"""MCP tool: search_fingerprint — vector recall over 黑产话术 facts layer."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from ..rag.fingerprint_store import FingerprintStore


@lru_cache(maxsize=1)
def _store() -> FingerprintStore:
    return FingerprintStore()


def search_fingerprint(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Semantic-search 黑产话术指纹.

    Args:
        query: 当前消息原文.
        top_k: 召回条数 (默认 5).

    Returns:
        list of {fp_id, text, scene_id, score, source}.
    """
    return [hit.to_dict() for hit in _store().search(query, top_k=top_k)]
