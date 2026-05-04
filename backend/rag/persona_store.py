"""Persona layer — single-layer structured archive (decision_log §3.2).

No vectorization; field-direct read for γ reply-gen template填空.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..config import get_settings

logger = logging.getLogger(__name__)


class PersonaStore:
    def __init__(self, personas_dir: Path | str | None = None):
        s = get_settings()
        self.dir = Path(personas_dir or s.personas_dir)

    def read(self, user_id: str = "default_user") -> dict[str, Any]:
        # Filenames: default_user.json, u_xiaohong_001.json, ...
        candidates = [self.dir / f"{user_id}.json"]
        if user_id == "default_user":
            candidates.append(self.dir / "default_user.json")

        for p in candidates:
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    doc = json.load(f)
                # Strip authoring comments before handing to prompts.
                return {k: v for k, v in doc.items() if not k.startswith("_")}

        raise FileNotFoundError(f"persona '{user_id}' not found in {self.dir}")
