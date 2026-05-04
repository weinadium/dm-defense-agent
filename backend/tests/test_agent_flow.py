"""End-to-end LangGraph flow with mocked LLM + stub embedder.

Three flows verified:
1. C1 杀猪盘虚拟币 → alert + scenario_match + evidence_chain
2. D1 在吗党       → managed + γ reply
3. A1 真心交友     → human, no specialist invoked
"""
from __future__ import annotations

import tempfile
from typing import Any

import pytest

from backend.agents.graph import empty_state
from backend.rag.embedder import Embedder
from backend.rag.fingerprint_store import FingerprintStore


@pytest.fixture(autouse=True)
def _isolate_chroma(monkeypatch):
    """Build a per-test temp Chroma so we don't pollute repo data."""
    # ignore_cleanup_errors=True works around Windows holding Chroma's hnsw
    # mmap file open after collection.close — the temp dir gets reaped at
    # interpreter exit instead.
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    emb = Embedder("stub-model", dim=64)
    store = FingerprintStore(
        embedder=emb,
        collection_name="fp_agent_test",
        persist_dir=tmp.name,
    )
    store.rebuild()

    # Patch the search_fingerprint singleton to point at our store.
    import importlib
    sf_mod = importlib.import_module("backend.tools.search_fingerprint")

    monkeypatch.setattr(sf_mod, "_store", lambda: store)
    yield
    try:
        tmp.cleanup()
    except (OSError, PermissionError):
        pass


def _patch_llms(monkeypatch, *, intent_json: dict[str, Any],
                judge_json: dict[str, Any] | None = None,
                reply_text: str = "嗯, 不太方便."):
    async def fake_intent(*, system_prompt: str, user_prompt: str):
        return {
            "content": "",
            "raw": {},
            "json": intent_json,
            "latency_ms": 1,
            "usage": None,
        }

    async def fake_judge(*, system_prompt: str, user_prompt: str):
        return {
            "content": "",
            "raw": {},
            "json": judge_json or {"scenario_id": None},
            "latency_ms": 1,
            "usage": None,
        }

    async def fake_reply(*, system_prompt: str, user_prompt: str):
        return {
            "content": reply_text,
            "raw": {},
            "latency_ms": 1,
            "usage": None,
        }

    from backend.agents import specialist_reply, specialist_scam, supervisor

    monkeypatch.setattr(supervisor, "call_deepseek_intent", fake_intent)
    monkeypatch.setattr(specialist_scam, "call_qwen_judge", fake_judge)
    monkeypatch.setattr(specialist_reply, "call_qwen_reply", fake_reply)


@pytest.mark.asyncio
async def test_alert_flow_for_C1_crypto_scam(monkeypatch):
    _patch_llms(
        monkeypatch,
        intent_json={
            "behavior_tags": ["T2", "P1"],
            "intent_tags": ["C1"],
            "intent_confidence": {"C1": 0.85},
            "rationale": "命中虚拟币话术 + 邀加微信",
        },
        judge_json={
            "scenario_id": "scam_crypto_001",
            "scenario_name": "杀猪盘-虚拟币版",
            "category": "C1",
            "confidence": 0.83,
            "path_match_score": 0.78,
            "evidence_chain": [
                {"msg_index": 1, "msg_text": "我做虚拟币挺赚的",
                 "fingerprint_id": "fp_032", "score": 0.82},
            ],
            "rationale": "命中虚拟币 + 邀微信",
        },
    )

    from backend.agents.graph import build_agent

    agent = build_agent()
    state = empty_state()
    state["current_msg"] = "我做虚拟币挺赚的, 跟我一起"
    state["messages"] = []

    out = await agent.ainvoke(state)

    assert out["route"] == "alert"
    assert "C1" in out["intent_tags"]
    assert out["scenario_match"] is not None
    assert out["scenario_match"]["scene_id"] == "scam_crypto_001"
    assert len(out["evidence_chain"]) >= 1
    assert len(out["rag_recall"]) > 0
    assert out["reply"] is None  # no γ in alert flow


@pytest.mark.asyncio
async def test_managed_flow_for_D1(monkeypatch):
    _patch_llms(
        monkeypatch,
        intent_json={
            "behavior_tags": [],
            "intent_tags": ["D1"],
            "intent_confidence": {"D1": 0.9},
            "rationale": "无效寒暄",
        },
        reply_text="在的, 不太方便聊.",
    )

    from backend.agents.graph import build_agent

    agent = build_agent()
    state = empty_state()
    state["current_msg"] = "在吗"
    out = await agent.ainvoke(state)

    assert out["route"] == "managed"
    assert out["scenario_match"] is None
    assert out["reply"] == "在的, 不太方便聊."
    assert out["reply_template_id"] == "D1_polite_close"


@pytest.mark.asyncio
async def test_human_flow_for_A1(monkeypatch):
    _patch_llms(
        monkeypatch,
        intent_json={
            "behavior_tags": [],
            "intent_tags": ["A1"],
            "intent_confidence": {"A1": 0.9},
            "rationale": "真心找对象",
        },
    )

    from backend.agents.graph import build_agent

    agent = build_agent()
    state = empty_state()
    state["current_msg"] = "想找个一起生活的人"
    out = await agent.ainvoke(state)

    assert out["route"] == "human"
    assert out["scenario_match"] is None
    assert out["reply"] is None  # no specialist invoked
    # supervisor still ran exactly one tool_call
    sup_calls = [c for c in out["tool_calls"] if c.get("node") == "supervisor"]
    assert len(sup_calls) == 1
