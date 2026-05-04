"""Ablation C — Embedding 横评 (development_guide §7.2 / decision_log §7).

Build two side Chroma collections — one per embedder — and run eval_recall
against each, so we can compare recall@5/@10/MRR head-to-head.

Per development_guide §11.2: switching embeddings requires dropping the
collection (dim mismatch). We use a temp directory + distinct collection
name per variant so the production index at `data/chroma_store` is left
untouched.
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
from typing import Any

from ..rag.embedder import Embedder
from ..rag.fingerprint_store import FingerprintStore
from . import eval_recall
from ._common import write_report
from ._langfuse import log_experiment

logger = logging.getLogger(__name__)


VARIANTS: list[tuple[str, str]] = [
    ("Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-4B"),
    ("bge-m3",             "BAAI/bge-m3"),
]


async def run(
    *,
    save_as: str | None = "ablation_embedding",
    embedder_overrides: dict[str, Embedder] | None = None,
) -> dict[str, Any]:
    """Build per-embedder Chroma + run recall.

    `embedder_overrides` lets tests inject deterministic stub embedders so
    the suite runs without downloading 4B/m3 weights.
    """
    runs: list[dict[str, Any]] = []
    for label, model_name in VARIANTS:
        logger.info("[ablation_embedding] building Chroma for %s ...", label)
        emb = (embedder_overrides or {}).get(label) or Embedder(model_name)
        with tempfile.TemporaryDirectory() as tmp:
            store = FingerprintStore(
                embedder=emb,
                collection_name=f"fp_ablation_{label.replace('-', '_')}",
                persist_dir=tmp,
            )
            try:
                store.rebuild()
            except Exception as e:  # noqa: BLE001
                logger.warning("[ablation_embedding] %s rebuild failed: %s", label, e)
                runs.append({"variant": label, "error": str(e)[:200]})
                continue
            try:
                res = await eval_recall.run(fingerprint_store=store, save_as=None)
            except Exception as e:  # noqa: BLE001
                logger.warning("[ablation_embedding] %s recall failed: %s", label, e)
                runs.append({"variant": label, "error": str(e)[:200]})
                continue
        runs.append({"variant": label, **res})
        log_experiment(
            experiment="ablation_embedding",
            variant=label,
            metrics=res["results"],
            metadata={"embedding_model": model_name},
        )

    out = {"experiment": "ablation_embedding", "runs": runs}
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
