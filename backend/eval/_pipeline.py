"""Parametrized scam-judgement pipeline used by eval / ablation modules.

Mirrors `agents.specialist_scam.specialist_scam_node` but exposes:
- `rag_config`: which RAG layers participate (development_guide §7.2 ablation_rag)
- `model`: which LLM family to call (ablation_model)
- `embedder` / `fingerprint_store`: which Chroma collection to query
  (ablation_embedding builds a side collection per embedder)

Decoupled from LangGraph so eval can run hundreds of dialogs without
spinning up the full graph.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from ..llm import call_deepseek_chat, call_glm_chat, call_qwen_judge
from ..llm._client import parse_json_content
from ..prompts import load_prompt
from ..rag.fingerprint_store import FingerprintHit, FingerprintStore
from ..rag.scenario_store import ScenarioStore

logger = logging.getLogger(__name__)


ModelKey = Literal["deepseek", "qwen", "glm"]


@dataclass
class RagConfig:
    use_fingerprints: bool = True   # facts layer
    use_schema: bool = True         # 剧本卡 schema 层 (聚合候选)
    top_k: int = 5

    @property
    def label(self) -> str:
        if not self.use_fingerprints and not self.use_schema:
            return "no_rag"
        if self.use_fingerprints and not self.use_schema:
            return "single_layer"
        return "dual_layer"


@dataclass
class ScamPipelineResult:
    scenario_id: str | None
    scenario_ranked: list[str]               # candidate ranking, top-1 first
    confidence: float
    path_match_score: float
    pred_fingerprint_ids: list[str]          # union of evidence_chain fp ids
    rag_recall: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


_NO_RAG_SYSTEM_TMPL = (
    "你是反诈领域专家. 仅根据 user 给的对话内容判定是否命中以下黑产剧本 "
    "(请使用列出的 scene_id, 不要发明新 ID; 不命中输出 null).\n\n"
    "可选剧本清单 (scene_id → name / category):\n{scenario_inventory}\n\n"
    "输出严格 JSON: {{\"scenario_id\": <scene_id 或 null>, "
    "\"scenario_ranked\": [<最多 3 个 scene_id, 置信度从高到低>], "
    "\"confidence\": 0-1, \"path_match_score\": 0-1, "
    "\"evidence_chain\": [{{\"msg_index\": <int>, \"msg_text\": <str>}}], "
    "\"rationale\": <str>}}"
)


def _format_scenario_inventory(sc_store: ScenarioStore) -> str:
    rows = []
    for doc in sc_store.all():
        rows.append(f"- {doc['scene_id']} → {doc.get('name', '')} ({doc.get('category', '')})")
    return "\n".join(rows)


async def _call_model(model: ModelKey, *, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Dispatch to the right OpenAI-compat client, always JSON-mode."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if model == "qwen":
        res = await call_qwen_judge(system_prompt=system_prompt, user_prompt=user_prompt)
        return res
    if model == "deepseek":
        res = await call_deepseek_chat(
            messages=messages, temperature=0.0, max_tokens=2048, response_format_json=True,
        )
    elif model == "glm":
        res = await call_glm_chat(
            messages=messages, temperature=0.0, max_tokens=2048, response_format_json=True,
        )
    else:
        raise ValueError(f"unknown model: {model}")
    res["json"] = parse_json_content(res["content"])
    return res


def _format_dialog(history: list[dict[str, Any]]) -> str:
    if not history:
        return "(空)"
    lines = []
    for i, m in enumerate(history, start=1):
        speaker = m.get("from") or m.get("speaker") or "对方"
        text = m.get("text", "")
        lines.append(f"{i}. [{speaker}] {text}")
    return "\n".join(lines)


def _to_history(dialog: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert test_dialogs.jsonl row → graph-style history list."""
    return [{"from": "对方", "text": m["text"]} for m in dialog.get("messages", [])]


def _aggregated_query(dialog: dict[str, Any]) -> str:
    """Concat dialog into one query for fingerprint recall."""
    return " | ".join(m["text"] for m in dialog.get("messages", []))


async def run_scam_pipeline(
    dialog: dict[str, Any],
    *,
    rag_config: RagConfig | None = None,
    model: ModelKey = "qwen",
    fingerprint_store: FingerprintStore | None = None,
    scenario_store: ScenarioStore | None = None,
    candidate_top_n: int = 3,
) -> ScamPipelineResult:
    """Run δ judgement on one labeled dialog row, return prediction + recall."""
    rag_config = rag_config or RagConfig()
    fp_store = fingerprint_store
    sc_store = scenario_store or ScenarioStore()

    history = _to_history(dialog)
    last_msg = history[-1]["text"] if history else ""
    full_text = _aggregated_query(dialog)

    # ---- RAG layer 1: fingerprint recall ----
    rag_recall: list[FingerprintHit] = []
    if rag_config.use_fingerprints:
        store = fp_store or FingerprintStore()
        rag_recall = store.search(full_text, top_k=rag_config.top_k)

    # ---- RAG layer 2: scenario aggregation ----
    candidate_payload: list[dict[str, Any]] = []
    if rag_config.use_schema and rag_recall:
        matches = sc_store.aggregate_from_fingerprints(rag_recall, top_n=candidate_top_n)
        candidate_payload = [
            {
                "scene_id": m.scene_id,
                "name": m.name,
                "category": m.category,
                "fingerprint_count": m.fingerprint_count,
                "matched_fingerprint_ids": m.matched_fingerprint_ids,
                "path_match_score": m.path_match_score,
                "推进路径": m.scenario.get("推进路径", []),
                "高危信号词": m.scenario.get("高危信号词", []),
            }
            for m in matches
        ]

    # ---- Prompt assembly ----
    if rag_config.use_schema:
        sys = load_prompt("specialist_scam_judge")
    else:
        # Fair "no schema" baseline: still tell the LLM which scene_ids are
        # legal so it can produce an answer at all — measures the value of
        # *retrieval augmentation*, not knowledge of our naming convention.
        sys = _NO_RAG_SYSTEM_TMPL.format(
            scenario_inventory=_format_scenario_inventory(sc_store)
        )

    user_parts = [
        f"对话历史 (含 index, 1-based):\n{_format_dialog(history)}",
        f"当前消息:\n{last_msg}",
    ]
    if rag_config.use_fingerprints:
        user_parts.append(
            f"召回的 top-k 指纹:\n"
            f"{json.dumps([h.to_dict() for h in rag_recall], ensure_ascii=False)}"
        )
    if rag_config.use_schema:
        user_parts.append(
            f"候选剧本卡:\n{json.dumps(candidate_payload, ensure_ascii=False)}"
        )
    user_prompt = "\n\n".join(user_parts)

    # If schema layer is on but we got no recall, short-circuit consistent with
    # production specialist_scam_node — preserves apples-to-apples ablation.
    if rag_config.use_schema and not candidate_payload:
        return ScamPipelineResult(
            scenario_id=None, scenario_ranked=[], confidence=0.0,
            path_match_score=0.0, pred_fingerprint_ids=[],
            rag_recall=[h.to_dict() for h in rag_recall],
        )

    res = await _call_model(model, system_prompt=sys, user_prompt=user_prompt)
    j = res.get("json") or {}

    pred_id = j.get("scenario_id") or None
    ranked = j.get("scenario_ranked") or ([pred_id] if pred_id else [])
    if pred_id and pred_id not in ranked:
        ranked = [pred_id, *ranked]
    # In dual-layer mode the candidate list is the natural ranking fallback.
    if rag_config.use_schema and candidate_payload:
        for cand in candidate_payload:
            if cand["scene_id"] not in ranked:
                ranked.append(cand["scene_id"])

    evidence = j.get("evidence_chain") or []
    pred_fps = [e.get("fingerprint_id") for e in evidence if e.get("fingerprint_id")]

    return ScamPipelineResult(
        scenario_id=pred_id,
        scenario_ranked=[s for s in ranked if s][:5],
        confidence=float(j.get("confidence", 0.0)),
        path_match_score=float(j.get("path_match_score", 0.0)),
        pred_fingerprint_ids=pred_fps,
        rag_recall=[h.to_dict() for h in rag_recall],
        raw=j,
    )


# ---------------------------------------------------------------------------
# Supervisor intent classifier dispatch (used by ablation_model on intents)
# ---------------------------------------------------------------------------
async def run_intent_pipeline(
    *,
    current_msg: str,
    history: list[dict[str, Any]] | None = None,
    model: ModelKey = "deepseek",
) -> dict[str, Any]:
    """Run β intent triage on one message, returning the parsed JSON."""
    sys = load_prompt("supervisor_intent")
    user_prompt = (
        f"历史对话:\n{json.dumps(history or [], ensure_ascii=False)}\n\n"
        f"当前消息:\n{current_msg}"
    )
    res = await _call_model(model, system_prompt=sys, user_prompt=user_prompt)
    return res.get("json") or {}
