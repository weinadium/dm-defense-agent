"""Shared pytest fixtures.

Sets DM_DEFENSE_EMBED_STUB=1 so the embedder produces deterministic hash
vectors instead of loading the 4B Qwen weights — keeps `pytest` self-contained.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("DM_DEFENSE_EMBED_STUB", "1")
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test")
os.environ.setdefault("DASHSCOPE_API_KEY", "sk-test")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _reset_caches():
    """Clear lru_cache singletons between tests so monkeypatching works."""
    import importlib

    from backend.agents.graph import get_agent
    from backend.agents.specialist_scam import _scenario_store
    _sf_mod = importlib.import_module("backend.tools.search_fingerprint")

    get_agent.cache_clear()
    _scenario_store.cache_clear()
    _sf_mod._store.cache_clear()
    yield
    get_agent.cache_clear()
    _scenario_store.cache_clear()
    _sf_mod._store.cache_clear()
