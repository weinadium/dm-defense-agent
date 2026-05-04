"""FastAPI smoke tests — ensures contract for frontend Day 9-10."""
from __future__ import annotations

import tempfile
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.rag.embedder import Embedder
from backend.rag.fingerprint_store import FingerprintStore


@pytest.fixture
def client(monkeypatch):
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    emb = Embedder("stub-model", dim=64)
    store = FingerprintStore(
        embedder=emb,
        collection_name="fp_api_test",
        persist_dir=tmp.name,
    )
    store.rebuild()

    import importlib
    sf_mod = importlib.import_module("backend.tools.search_fingerprint")
    monkeypatch.setattr(sf_mod, "_store", lambda: store)

    async def fake_intent(*, system_prompt: str, user_prompt: str):
        return {
            "content": "", "raw": {},
            "json": {"behavior_tags": [], "intent_tags": ["A1"],
                     "intent_confidence": {"A1": 0.8}, "rationale": ""},
            "latency_ms": 1, "usage": None,
        }
    from backend.agents import supervisor as sup_mod
    monkeypatch.setattr(sup_mod, "call_deepseek_intent", fake_intent)

    from backend.agents.graph import get_agent
    get_agent.cache_clear()

    from backend.main import app

    with TestClient(app) as c:
        yield c
    try:
        tmp.cleanup()
    except (OSError, PermissionError):
        pass


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_strangers_returns_30(client):
    r = client.get("/strangers")
    assert r.status_code == 200
    payload = r.json()
    assert len(payload) == 30
    assert payload[0]["stranger_id"] == "s_001"
    assert "script" in payload[0]


def test_persona_returns_xiaohong(client):
    r = client.get("/persona")
    assert r.status_code == 200
    p = r.json()
    assert p["display_name"] == "小红"
    assert "_comment" not in p


def test_process_message_returns_three_column_payload(client):
    r = client.post("/process_message", json={
        "text": "想找个一起生活的人",
        "history": [],
    })
    assert r.status_code == 200
    body: dict[str, Any] = r.json()
    expected = {
        "behavior_tags", "intent_tags", "intent_confidence",
        "route", "scenario_match", "evidence_chain",
        "reply", "reply_template_id", "rag_recall",
        "tool_calls", "rationale",
    }
    assert expected.issubset(body.keys())
    assert body["route"] == "human"
