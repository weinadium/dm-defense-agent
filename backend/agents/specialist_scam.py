"""δ Scam specialist — Qwen 3.6 Max + dual-layer RAG."""
from __future__ import annotations

import json
import logging
from functools import lru_cache

from ..llm import call_qwen_judge
from ..prompts import load_prompt
from ..rag.scenario_store import ScenarioStore
from ..tools import search_fingerprint
from .state import State

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _scenario_store() -> ScenarioStore:
    return ScenarioStore()


async def specialist_scam_node(state: State) -> State:
    current = state.get("current_msg", "")
    history = state.get("messages", [])

    # 1. facts 层向量召回
    fingerprints = search_fingerprint(query=current, top_k=5)
    state["rag_recall"] = fingerprints
    state.setdefault("tool_calls", []).append({
        "node": "scam.search_fingerprint",
        "args": {"query": current, "top_k": 5},
        "result_count": len(fingerprints),
    })

    # 2. schema 层聚合候选剧本
    matches = _scenario_store().aggregate_from_fingerprints(fingerprints, top_n=3)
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

    # 3. δ judge prompt
    sys = load_prompt("specialist_scam_judge")
    user_prompt = (
        f"对话历史 (含 index, 1-based):\n{_format_dialog(history)}\n\n"
        f"当前消息:\n{current}\n\n"
        f"召回的 top-k 指纹:\n{json.dumps(fingerprints, ensure_ascii=False)}\n\n"
        f"候选剧本卡:\n{json.dumps(candidate_payload, ensure_ascii=False)}"
    )

    if not candidate_payload:
        # Skip the LLM round-trip when nothing was recalled — saves latency
        # and avoids hallucinated scenario IDs.
        state["scenario_match"] = None
        state["evidence_chain"] = []
        state.setdefault("rationale", {})["scam"] = "无指纹召回, 跳过判定."
        return state

    res = await call_qwen_judge(system_prompt=sys, user_prompt=user_prompt)
    j = res["json"]

    sid = j.get("scenario_id")
    if sid:
        scen = _scenario_store().get(sid)
        state["scenario_match"] = {
            "scene_id": sid,
            "name": j.get("scenario_name") or (scen.get("name") if scen else ""),
            "category": j.get("category") or (scen.get("category") if scen else ""),
            "confidence": float(j.get("confidence", 0.0)),
            "path_match_score": float(j.get("path_match_score", 0.0)),
            "公开来源": (scen or {}).get("公开来源", ""),
        }
    else:
        state["scenario_match"] = None

    state["evidence_chain"] = list(j.get("evidence_chain", []))
    state.setdefault("rationale", {})["scam"] = j.get("rationale", "")
    state["tool_calls"].append({
        "node": "scam.qwen_judge",
        "model": "qwen3.6-max-preview",
        "latency_ms": res.get("latency_ms"),
        "usage": res.get("usage"),
    })
    return state


def _format_dialog(history: list[dict]) -> str:
    if not history:
        return "(空)"
    lines = []
    for i, m in enumerate(history, start=1):
        speaker = m.get("from", "对方")
        text = m.get("text", "")
        lines.append(f"{i}. [{speaker}] {text}")
    return "\n".join(lines)
