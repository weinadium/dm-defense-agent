"""RAG layer tests using stub embedder + on-disk fingerprints."""
from __future__ import annotations

import tempfile

import pytest

from backend.rag.embedder import Embedder
from backend.rag.fingerprint_store import FingerprintStore
from backend.rag.persona_store import PersonaStore
from backend.rag.scenario_store import ScenarioStore


@pytest.fixture
def fp_store():
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    try:
        emb = Embedder("stub-model", dim=64)
        store = FingerprintStore(
            embedder=emb,
            collection_name="fp_test",
            persist_dir=tmp.name,
        )
        n = store.rebuild()
        assert n > 100, f"expected >100 fingerprints, got {n}"
        yield store
    finally:
        try:
            tmp.cleanup()
        except (OSError, PermissionError):
            pass


def test_fingerprint_store_search(fp_store):
    hits = fp_store.search("我做虚拟币", top_k=5)
    assert len(hits) == 5
    for h in hits:
        assert h.fp_id.startswith("fp_")
        assert h.scene_id
        assert 0.0 <= h.score <= 1.0


def test_scenario_store_loads_all():
    s = ScenarioStore()
    docs = s.all()
    assert len(docs) >= 15, f"need 15-20 scenarios, got {len(docs)}"
    # spot-check a known scenario
    crypto = s.get("scam_crypto_001")
    assert crypto is not None
    assert crypto["category"] == "C1"


def test_scenario_aggregate_from_fingerprints():
    s = ScenarioStore()
    fps = [
        {"fp_id": "fp_032", "scene_id": "scam_crypto_001"},
        {"fp_id": "fp_033", "scene_id": "scam_crypto_001"},
        {"fp_id": "fp_044", "scene_id": "scam_crypto_001"},
        {"fp_id": "fp_103", "scene_id": "pua_negation_001"},
    ]
    matches = s.aggregate_from_fingerprints(fps, top_n=3)
    assert matches[0].scene_id == "scam_crypto_001"
    assert matches[0].fingerprint_count == 3
    assert 0.0 <= matches[0].path_match_score <= 1.0


def test_persona_store_strips_comments():
    p = PersonaStore().read("default_user")
    assert "_comment" not in p
    assert p["display_name"] == "小红"
    assert "兴趣锚点" in p
    assert "边界禁区" in p
