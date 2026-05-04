"""Schema layer — 剧本卡 aggregator (decision_log §3.1).

Reads `data/scenarios/*.json` into memory (≤20 cards, fits comfortably).
Provides:
- `get(scene_id)`           — direct lookup
- `aggregate(fingerprints)` — vote scenarios from fingerprint hits, attach
  推进路径 + 高危信号词 + path-match score for δ scam-judge prompt.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class ScenarioMatch:
    scene_id: str
    name: str
    category: str
    fingerprint_count: int                  # # of recalled fingerprints belonging here
    matched_fingerprint_ids: list[str]
    path_match_score: float                 # 0-1, see _compute_path_score
    scenario: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ScenarioStore:
    def __init__(self, scenarios_dir: Path | str | None = None):
        s = get_settings()
        self.dir = Path(scenarios_dir or s.scenarios_dir)
        self.scenarios: dict[str, dict[str, Any]] = {}
        self._fp_to_scene: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self.dir.exists():
            raise FileNotFoundError(f"scenarios dir missing: {self.dir}")
        for p in sorted(self.dir.glob("*.json")):
            with p.open("r", encoding="utf-8") as f:
                doc = json.load(f)
            sid = doc["scene_id"]
            self.scenarios[sid] = doc
            for fp_id in doc.get("fingerprint_ids", []):
                self._fp_to_scene[fp_id] = sid
        logger.info(
            "ScenarioStore loaded %d scenarios, %d fingerprint refs",
            len(self.scenarios), len(self._fp_to_scene),
        )

    # ----- read -----
    def get(self, scene_id: str) -> dict[str, Any] | None:
        return self.scenarios.get(scene_id)

    def all(self) -> list[dict[str, Any]]:
        return list(self.scenarios.values())

    def aggregate_from_fingerprints(
        self, fingerprints: list[Any], top_n: int = 3
    ) -> list[ScenarioMatch]:
        """Vote scenarios from a fingerprint hit list (FingerprintHit or dict)."""
        # Trust fingerprint metadata first; fall back to scenario manifest.
        scene_ids: list[str] = []
        per_scene_fps: dict[str, list[str]] = {}
        for fp in fingerprints:
            fp_id = getattr(fp, "fp_id", None) or fp.get("fp_id")
            scene_id = getattr(fp, "scene_id", None) or fp.get("scene_id")
            if not scene_id:
                scene_id = self._fp_to_scene.get(fp_id, "")
            if not scene_id or scene_id not in self.scenarios:
                continue
            scene_ids.append(scene_id)
            per_scene_fps.setdefault(scene_id, []).append(fp_id)

        ranking = Counter(scene_ids).most_common(top_n)
        out: list[ScenarioMatch] = []
        for sid, cnt in ranking:
            doc = self.scenarios[sid]
            out.append(
                ScenarioMatch(
                    scene_id=sid,
                    name=doc.get("name", ""),
                    category=doc.get("category", ""),
                    fingerprint_count=cnt,
                    matched_fingerprint_ids=per_scene_fps[sid],
                    path_match_score=self._compute_path_score(doc, per_scene_fps[sid]),
                    scenario=doc,
                )
            )
        return out

    @staticmethod
    def _compute_path_score(scenario: dict[str, Any], matched_fp_ids: list[str]) -> float:
        """Lightweight path-coverage score.

        We don't have step-level fingerprint mapping (decision_log §6 keeps
        data minimal), so approximate: matched / total fingerprints in scene,
        capped at 1.0. δ Agent gets the raw 推进路径 in the prompt and is
        responsible for the LLM-side judgement; this score is a hint only.
        """
        total = scenario.get("fingerprint_ids") or []
        if not total:
            return 0.0
        matched = len(set(matched_fp_ids) & set(total))
        return round(min(1.0, matched / len(total) * 2.0), 3)
