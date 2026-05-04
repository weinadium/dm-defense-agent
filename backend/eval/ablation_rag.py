"""Ablation A — RAG depth (development_guide §7.2 / decision_log §7).

Three configs scored on the Hero metric (eval_scam):
    1. 无 RAG          (LLM 直判, 无指纹/无剧本卡)
    2. 单层 RAG       (只给 top-k 指纹, 无剧本卡聚合)
    3. 双层 RAG       (指纹 + 剧本卡, 生产配置)

All three share the same δ model (Qwen 3.6 Max) so the only varying axis is
RAG depth. Each result is logged to Langfuse for the dashboard.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..rag.fingerprint_store import FingerprintStore
from . import eval_scam
from ._common import write_report
from ._langfuse import log_experiment
from ._pipeline import ModelKey, RagConfig

logger = logging.getLogger(__name__)


CONFIGS: list[tuple[str, RagConfig]] = [
    ("no_rag",       RagConfig(use_fingerprints=False, use_schema=False)),
    ("single_layer", RagConfig(use_fingerprints=True,  use_schema=False)),
    ("dual_layer",   RagConfig(use_fingerprints=True,  use_schema=True)),
]


async def run(
    *,
    model: ModelKey = "qwen",
    fingerprint_store: FingerprintStore | None = None,
    save_as: str | None = "ablation_rag",
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for label, cfg in CONFIGS:
        logger.info("[ablation_rag] running variant=%s", label)
        # Propagating the same fingerprint_store across variants keeps the only
        # axis of variation the RAG depth (apples-to-apples) and lets tests
        # inject a stub store instead of touching the production Chroma.
        res = await eval_scam.run(
            rag_config=cfg,
            model=model,
            fingerprint_store=fingerprint_store,
            save_as=None,
        )
        runs.append({"variant": label, **res})
        log_experiment(
            experiment="ablation_rag",
            variant=label,
            metrics=res["results"],
            metadata={"model": model, "rag_label": cfg.label},
        )

    out = {
        "experiment": "ablation_rag",
        "model": model,
        "runs": runs,
    }
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
