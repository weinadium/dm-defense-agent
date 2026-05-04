"""Shared evaluation utilities (decision_log §7 报告纪律).

- Metric primitives: per-class P/R/F1, macro-F1, recall@k, MRR
- Fixed top-level class taxonomy (4 大类) so we never report each细标签 P/R
  with ~3 samples per tag — guide §7.3 enforces this.
- JSONL loader for test_messages / test_dialogs
- JSON report writer that always emits to backend/eval/reports/<task>.json
"""
from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT

logger = logging.getLogger(__name__)

DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 4 大类 (decision_log §2). 二级标签前缀映射回这 4 大类用于主类 P/R.
PRIMARY_CLASSES = ["A", "B", "C", "D"]
PRIMARY_CLASS_NAMES = {
    "A": "真实交友意向",
    "B": "短期意图",
    "C": "风险预警",
    "D": "低价值",
}


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"missing dataset: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_test_messages() -> list[dict[str, Any]]:
    return load_jsonl(DATA_DIR / "test_messages.jsonl")


def load_test_dialogs() -> list[dict[str, Any]]:
    return load_jsonl(DATA_DIR / "test_dialogs.jsonl")


def load_stranger_scripts() -> list[dict[str, Any]]:
    return load_jsonl(DATA_DIR / "stranger_scripts.jsonl")


# ---------------------------------------------------------------------------
# Multi-label metrics (per-class then macro)
# ---------------------------------------------------------------------------
@dataclass
class TagMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def support(self) -> int:
        return self.tp + self.fn

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "support": self.support,
        }


@dataclass
class ClassificationReport:
    per_tag: dict[str, TagMetrics] = field(default_factory=dict)
    n_samples: int = 0

    def update(self, true_tags: Iterable[str], pred_tags: Iterable[str]) -> None:
        true_set = set(true_tags)
        pred_set = set(pred_tags)
        all_tags = true_set | pred_set
        for tag in all_tags:
            m = self.per_tag.setdefault(tag, TagMetrics())
            in_true, in_pred = tag in true_set, tag in pred_set
            if in_true and in_pred:
                m.tp += 1
            elif in_pred and not in_true:
                m.fp += 1
            elif in_true and not in_pred:
                m.fn += 1
        # Make sure tags that exist only in `true` (model didn't predict any)
        # contribute their FN even when they don't appear in pred_set above.
        for tag in true_set:
            if tag not in pred_set and tag not in all_tags:
                self.per_tag.setdefault(tag, TagMetrics()).fn += 1
        self.n_samples += 1

    # ----- aggregated views -----
    def macro_f1(self, restrict_to: Iterable[str] | None = None) -> float:
        keys = list(restrict_to) if restrict_to else list(self.per_tag.keys())
        if not keys:
            return 0.0
        return round(sum(self.per_tag[k].f1 for k in keys if k in self.per_tag) / len(keys), 4)

    def primary_class_metrics(self) -> dict[str, dict[str, Any]]:
        """Roll up 16 fine-grained tags into the 4 big classes (A/B/C/D)."""
        rolled: dict[str, TagMetrics] = {c: TagMetrics() for c in PRIMARY_CLASSES}
        for tag, m in self.per_tag.items():
            cls = tag[0] if tag else None
            if cls in rolled:
                rolled[cls].tp += m.tp
                rolled[cls].fp += m.fp
                rolled[cls].fn += m.fn
        return {c: rolled[c].to_dict() | {"name": PRIMARY_CLASS_NAMES[c]}
                for c in PRIMARY_CLASSES}

    def to_dict(self, *, include_per_tag: bool = False) -> dict[str, Any]:
        """Per guide §7.3, default is to suppress per-tag numbers."""
        out: dict[str, Any] = {
            "n_samples": self.n_samples,
            "n_tags_observed": len(self.per_tag),
            "macro_f1": self.macro_f1(),
            "primary_class": self.primary_class_metrics(),
        }
        if include_per_tag:
            out["per_tag"] = {k: v.to_dict() for k, v in sorted(self.per_tag.items())}
        return out


# ---------------------------------------------------------------------------
# Recall@k / MRR for retrieval
# ---------------------------------------------------------------------------
@dataclass
class RetrievalReport:
    n_queries: int = 0
    hits_at: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    rr_sum: float = 0.0  # Σ reciprocal rank

    def update(self, gold_ids: list[str], ranked_ids: list[str], ks: tuple[int, ...]) -> None:
        gold = set(gold_ids)
        if not gold:
            return  # skip queries with no ground truth (can't compute recall)
        self.n_queries += 1
        for k in ks:
            top = set(ranked_ids[:k])
            if top & gold:
                self.hits_at[k] += 1
        rr = 0.0
        for rank, fp_id in enumerate(ranked_ids, start=1):
            if fp_id in gold:
                rr = 1.0 / rank
                break
        self.rr_sum += rr

    def to_dict(self, ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, Any]:
        n = max(self.n_queries, 1)
        return {
            "n_queries": self.n_queries,
            **{f"recall@{k}": round(self.hits_at.get(k, 0) / n, 4) for k in ks},
            "mrr": round(self.rr_sum / n, 4),
        }


# ---------------------------------------------------------------------------
# Top-k accuracy (for scam scenario judgement)
# ---------------------------------------------------------------------------
@dataclass
class TopKAccuracyReport:
    n: int = 0
    top1: int = 0
    top3: int = 0
    evidence_hit: int = 0     # numerator: predicted evidence ∩ gold ≠ ∅
    evidence_total: int = 0   # denominator: dialogs that have gold fingerprints

    def update(
        self,
        *,
        gold_scene: str | None,
        ranked_scenes: list[str],
        gold_fps: list[str],
        pred_fps: list[str],
    ) -> None:
        if not gold_scene:
            return  # only score dialogs with a labeled scenario
        self.n += 1
        if ranked_scenes and ranked_scenes[0] == gold_scene:
            self.top1 += 1
        if gold_scene in ranked_scenes[:3]:
            self.top3 += 1
        if gold_fps:
            self.evidence_total += 1
            if set(pred_fps) & set(gold_fps):
                self.evidence_hit += 1

    def to_dict(self) -> dict[str, Any]:
        n = max(self.n, 1)
        ev = max(self.evidence_total, 1)
        return {
            "n_scored": self.n,
            "top1": round(self.top1 / n, 4),
            "top3": round(self.top3 / n, 4),
            "evidence_chain_hit_rate": round(self.evidence_hit / ev, 4),
            "evidence_n_scored": self.evidence_total,
        }


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------
def write_report(name: str, payload: dict[str, Any]) -> Path:
    """Persist a metrics blob to backend/eval/reports/<name>.json."""
    payload = {**payload, "_generated_at": int(time.time())}
    out = REPORTS_DIR / f"{name}.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info("wrote eval report: %s", out)
    return out


def read_report(name: str) -> dict[str, Any] | None:
    p = REPORTS_DIR / f"{name}.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)
