"""Eval #1 — 话术指纹召回 recall@k / MRR (development_guide §7.1).

Ground truth comes from `data/test_dialogs.jsonl` rows that carry
`hit_fingerprints`. We aggregate each dialog into one query (same as the
production δ pipeline does for vector recall) and check whether the gold
fingerprints appear in the top-k.

Note (RAG vs eval set isolation, decision_log §6 bullet '纪律'): RAG store
loads警方语料 (data/fingerprints.jsonl); test_dialogs.jsonl comes from
知乎反诈话题 + LLM 真人审核 — different sourcing, no leakage. We assert this
in `scripts/verify_isolation.py`, not here.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..rag.fingerprint_store import FingerprintStore
from ._common import RetrievalReport, load_test_dialogs, write_report

logger = logging.getLogger(__name__)


def _query_text(dialog: dict[str, Any]) -> str:
    return " | ".join(m["text"] for m in dialog.get("messages", []))


async def run(
    *,
    fingerprint_store: FingerprintStore | None = None,
    ks: tuple[int, ...] = (1, 5, 10),
    save_as: str | None = "eval_recall",
) -> dict[str, Any]:
    store = fingerprint_store or FingerprintStore()
    dialogs = load_test_dialogs()

    report = RetrievalReport()
    for d in dialogs:
        gold = list(d.get("hit_fingerprints") or [])
        if not gold:
            continue  # only score dialogs labeled with gold指纹
        hits = store.search(_query_text(d), top_k=max(ks))
        report.update(gold_ids=gold, ranked_ids=[h.fp_id for h in hits], ks=ks)

    out = {
        "metric": "fingerprint_recall",
        "ks": list(ks),
        "results": report.to_dict(ks=ks),
        "n_total_dialogs": len(dialogs),
    }
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
