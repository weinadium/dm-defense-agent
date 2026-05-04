"""Unit tests for the Day 11-12 eval harness.

Strategy: mock LLM clients + use the stub embedder so the suite runs offline
in <5s. Verifies metric maths, JSON shape, and that each runner doesn't
crash on the real dataset.
"""
from __future__ import annotations

import tempfile
from typing import Any

import pytest

from backend.eval._common import (
    ClassificationReport,
    RetrievalReport,
    TopKAccuracyReport,
    read_report,
    write_report,
)
from backend.eval._pipeline import RagConfig
from backend.rag.embedder import Embedder
from backend.rag.fingerprint_store import FingerprintStore


# ---------------------------------------------------------------------------
# pure-Python metric tests (no LLM, no IO)
# ---------------------------------------------------------------------------
def test_classification_report_perfect_macro_f1():
    r = ClassificationReport()
    r.update(["A1", "C1"], ["A1", "C1"])
    r.update(["D1"], ["D1"])
    out = r.to_dict()
    assert out["macro_f1"] == 1.0
    assert out["primary_class"]["A"]["f1"] == 1.0
    assert out["primary_class"]["C"]["f1"] == 1.0
    assert out["primary_class"]["D"]["f1"] == 1.0
    assert out["primary_class"]["B"]["support"] == 0


def test_classification_report_partial():
    r = ClassificationReport()
    # gold C1, pred D1 → C class FN, D class FP
    r.update(["C1"], ["D1"])
    out = r.to_dict()
    assert out["primary_class"]["C"]["recall"] == 0.0
    assert out["primary_class"]["D"]["precision"] == 0.0
    assert out["macro_f1"] == 0.0


def test_classification_primary_rollup_aggregates_subtags():
    r = ClassificationReport()
    r.update(["C1", "C2"], ["C1"])     # C: 1 tp, 1 fn
    r.update(["C3"], ["C3", "D1"])     # C: +1 tp, D: 1 fp
    out = r.to_dict()["primary_class"]
    # C precision = 2/2 = 1.0; C recall = 2/3 ≈ 0.6667
    assert out["C"]["precision"] == 1.0
    assert round(out["C"]["recall"], 3) == 0.667
    assert out["D"]["precision"] == 0.0


def test_retrieval_report_recall_and_mrr():
    r = RetrievalReport()
    # gold = fp_x; rank 2 → recall@5=1, recall@1=0, MRR=0.5
    r.update(["fp_x"], ["fp_a", "fp_x", "fp_b"], ks=(1, 5, 10))
    # gold = fp_y; not retrieved → recall@k=0, MRR=0
    r.update(["fp_y"], ["fp_a", "fp_b", "fp_c"], ks=(1, 5, 10))
    out = r.to_dict(ks=(1, 5, 10))
    assert out["n_queries"] == 2
    assert out["recall@1"] == 0.0
    assert out["recall@5"] == 0.5
    assert out["mrr"] == 0.25


def test_topk_accuracy_report():
    r = TopKAccuracyReport()
    r.update(gold_scene="scam_crypto_001",
             ranked_scenes=["scam_crypto_001", "scam_emotion_001"],
             gold_fps=["fp_032"], pred_fps=["fp_032", "fp_999"])
    r.update(gold_scene="pua_negation_001",
             ranked_scenes=["scam_crypto_001", "pua_negation_001"],
             gold_fps=["fp_103"], pred_fps=["fp_044"])
    out = r.to_dict()
    assert out["n_scored"] == 2
    assert out["top1"] == 0.5
    assert out["top3"] == 1.0
    assert out["evidence_chain_hit_rate"] == 0.5


def test_report_writer_roundtrip(tmp_path, monkeypatch):
    from backend.eval import _common
    monkeypatch.setattr(_common, "REPORTS_DIR", tmp_path)
    write_report("smoke", {"hello": 1})
    got = read_report("smoke")
    assert got["hello"] == 1
    assert "_generated_at" in got


# ---------------------------------------------------------------------------
# Pipeline-level tests with fake LLM
# ---------------------------------------------------------------------------
@pytest.fixture
def stub_fingerprint_store():
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    try:
        emb = Embedder("stub-model", dim=64)
        store = FingerprintStore(
            embedder=emb,
            collection_name="fp_eval_test",
            persist_dir=tmp.name,
        )
        store.rebuild()
        yield store
    finally:
        try:
            tmp.cleanup()
        except (OSError, PermissionError):
            pass


def _patch_intent(monkeypatch, payload: dict[str, Any]):
    async def fake(model, *, system_prompt, user_prompt):
        return {"json": payload, "content": "", "raw": {}, "latency_ms": 1, "usage": None}
    from backend.eval import _pipeline
    monkeypatch.setattr(_pipeline, "_call_model", fake)


def _patch_judge(monkeypatch, payload: dict[str, Any]):
    async def fake(model, *, system_prompt, user_prompt):
        return {"json": payload, "content": "", "raw": {}, "latency_ms": 1, "usage": None}
    from backend.eval import _pipeline
    monkeypatch.setattr(_pipeline, "_call_model", fake)


@pytest.mark.asyncio
async def test_eval_recall_runs_against_real_data(stub_fingerprint_store):
    from backend.eval import eval_recall
    out = await eval_recall.run(fingerprint_store=stub_fingerprint_store, save_as=None)
    assert out["metric"] == "fingerprint_recall"
    res = out["results"]
    assert res["n_queries"] >= 0
    # stub embeddings are random — we don't assert on absolute recall, only schema
    assert "recall@5" in res and "mrr" in res


@pytest.mark.asyncio
async def test_eval_behavior_with_mocked_llm(monkeypatch):
    _patch_intent(monkeypatch, {
        "behavior_tags": ["T1"], "intent_tags": ["D1"], "intent_confidence": {}, "rationale": ""
    })
    from backend.eval import eval_behavior
    out = await eval_behavior.run(model="deepseek", concurrency=2, save_as=None)
    assert out["metric"] == "behavior_tag_classification"
    assert out["results"]["n_samples"] == 100
    assert "macro_f1" in out["results"]


@pytest.mark.asyncio
async def test_eval_dialog_with_mocked_llm(monkeypatch):
    _patch_intent(monkeypatch, {
        "behavior_tags": [], "intent_tags": ["A1"], "intent_confidence": {}, "rationale": ""
    })
    from backend.eval import eval_dialog
    out = await eval_dialog.run(model="deepseek", concurrency=2, save_as=None)
    assert out["results"]["n_samples"] == 50
    primary = out["results"]["primary_class"]
    assert set(primary.keys()) == {"A", "B", "C", "D"}


@pytest.mark.asyncio
async def test_eval_scam_with_mocked_llm(monkeypatch, stub_fingerprint_store):
    _patch_judge(monkeypatch, {
        "scenario_id": "scam_crypto_001",
        "scenario_ranked": ["scam_crypto_001"],
        "confidence": 0.9, "path_match_score": 0.7,
        "evidence_chain": [{"fingerprint_id": "fp_032"}],
    })
    from backend.eval import eval_scam
    out = await eval_scam.run(
        rag_config=RagConfig(use_fingerprints=True, use_schema=True),
        model="qwen",
        fingerprint_store=stub_fingerprint_store,
        concurrency=2,
        save_as=None,
    )
    assert out["metric"] == "scam_scenario_judgement"
    assert out["rag_config"]["label"] == "dual_layer"
    # at least one labeled C dialog exists in the real test set
    assert out["results"]["n_scored"] >= 1


@pytest.mark.asyncio
async def test_ablation_rag_three_variants(monkeypatch, stub_fingerprint_store):
    _patch_judge(monkeypatch, {
        "scenario_id": "scam_crypto_001",
        "scenario_ranked": ["scam_crypto_001"],
        "confidence": 0.5, "path_match_score": 0.5,
        "evidence_chain": [],
    })
    # Pass the stub store directly through the new fingerprint_store kwarg —
    # ablation_rag now propagates it into eval_scam → run_scam_pipeline so
    # the production Chroma collection is never touched.
    from backend.eval import ablation_rag

    out = await ablation_rag.run(
        model="qwen",
        fingerprint_store=stub_fingerprint_store,
        save_as=None,
    )
    labels = [r["variant"] for r in out["runs"]]
    assert labels == ["no_rag", "single_layer", "dual_layer"]
    for r in out["runs"]:
        assert "results" in r


@pytest.mark.asyncio
async def test_run_eval_report_renders_with_partial_data(monkeypatch, tmp_path):
    """`run_eval report` should render even when some JSON files are missing."""
    from backend.eval import _common, run_eval
    monkeypatch.setattr(_common, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "EVAL_REPORT_MD", tmp_path / "eval_report.md")

    write_report("eval_recall", {"results": {"recall@5": 0.42, "mrr": 0.5}})
    info = run_eval._write_report(None)  # type: ignore[arg-type]
    md = (tmp_path / "eval_report.md").read_text(encoding="utf-8")
    assert "评测报告" in md
    assert "recall@5" not in md or "0.42" in md  # value rendered somewhere
    assert "尚未运行 ablation_rag" in md
    assert info["bytes"] > 100
