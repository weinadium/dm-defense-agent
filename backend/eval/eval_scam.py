"""Eval #4 — 黑产剧本判定 Hero 指标 (development_guide §7.1).

Filters `data/test_dialogs.jsonl` to rows with a labeled `hit_scenario`
(C 类对话子集) and runs the parametrized δ pipeline. Reports:

- top-1 / top-3 accuracy on scene_id
- evidence-chain hit rate (predicted fingerprint_id ∩ gold ≠ ∅)

Default config = dual-layer RAG + Qwen judge (production setting).
Ablations run this same module with overridden `rag_config` / `model`.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..rag.fingerprint_store import FingerprintStore
from ..rag.scenario_store import ScenarioStore
from ._common import TopKAccuracyReport, load_test_dialogs, write_report
from ._pipeline import ModelKey, RagConfig, run_scam_pipeline

logger = logging.getLogger(__name__)


async def _judge_one(
    dialog: dict[str, Any],
    *,
    rag_config: RagConfig,
    model: ModelKey,
    fp_store: FingerprintStore | None,
    sc_store: ScenarioStore | None,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        try:
            r = await run_scam_pipeline(
                dialog,
                rag_config=rag_config,
                model=model,
                fingerprint_store=fp_store,
                scenario_store=sc_store,
            )
            return {
                "dialog_id": dialog.get("dialog_id"),
                "gold_scene": dialog.get("hit_scenario"),
                "pred_scene": r.scenario_id,
                "scenario_ranked": r.scenario_ranked,
                "gold_fps": dialog.get("hit_fingerprints") or [],
                "pred_fps": r.pred_fingerprint_ids,
                "confidence": r.confidence,
            }
        except Exception as e:  # noqa: BLE001
            logger.warning("scam judge failed on %s: %s", dialog.get("dialog_id"), e)
            return {
                "dialog_id": dialog.get("dialog_id"),
                "gold_scene": dialog.get("hit_scenario"),
                "pred_scene": None,
                "scenario_ranked": [],
                "gold_fps": dialog.get("hit_fingerprints") or [],
                "pred_fps": [],
                "confidence": 0.0,
                "error": str(e)[:160],
            }


async def run(
    *,
    rag_config: RagConfig | None = None,
    model: ModelKey = "qwen",
    fingerprint_store: FingerprintStore | None = None,
    scenario_store: ScenarioStore | None = None,
    concurrency: int = 4,
    save_as: str | None = "eval_scam",
) -> dict[str, Any]:
    rag_config = rag_config or RagConfig()
    dialogs = [d for d in load_test_dialogs() if d.get("hit_scenario")]

    sem = asyncio.Semaphore(concurrency)
    judgements = await asyncio.gather(*[
        _judge_one(d, rag_config=rag_config, model=model,
                   fp_store=fingerprint_store, sc_store=scenario_store, sem=sem)
        for d in dialogs
    ])

    report = TopKAccuracyReport()
    for j in judgements:
        report.update(
            gold_scene=j["gold_scene"],
            ranked_scenes=j["scenario_ranked"],
            gold_fps=j["gold_fps"],
            pred_fps=j["pred_fps"],
        )

    out = {
        "metric": "scam_scenario_judgement",
        "rag_config": {
            "label": rag_config.label,
            "use_fingerprints": rag_config.use_fingerprints,
            "use_schema": rag_config.use_schema,
            "top_k": rag_config.top_k,
        },
        "model": model,
        "results": report.to_dict(),
        "n_total_eligible": len(dialogs),
    }
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
