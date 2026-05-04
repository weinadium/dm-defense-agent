"""Prompt template loader.

All prompts live as .md files (review-friendly diffs, easy to share with
non-engineers). `load_prompt(name)` reads + caches the markdown body.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    """Load `<name>.md` from this folder. `name` is stem only."""
    p = _DIR / f"{name}.md"
    if not p.exists():
        raise FileNotFoundError(f"prompt not found: {p}")
    return p.read_text(encoding="utf-8")
