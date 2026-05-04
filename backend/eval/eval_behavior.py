"""Eval #2 — 消息级行为标 macro-F1 + 主类 P/R (development_guide §7.1).

Runs the β supervisor (intent + behavior) on `data/test_messages.jsonl`,
compares predicted `behavior_tags` vs gold, then aggregates:

- macro-F1 across observed behavior tags (15 tags total per intent_taxonomy)
- 主类 P/R rolled up to A/B/C/D (decision_log §7.3 nondisclosure of per-tag
  P/R when sample size < 10)

Concurrency capped at 5 to stay under DeepSeek free-tier RPM.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ._common import ClassificationReport, load_test_messages, write_report
from ._pipeline import ModelKey, run_intent_pipeline

logger = logging.getLogger(__name__)


async def _classify(msg: dict[str, Any], model: ModelKey, sem: asyncio.Semaphore) -> dict[str, Any]:
    async with sem:
        try:
            j = await run_intent_pipeline(current_msg=msg["text"], history=[], model=model)
        except Exception as e:  # noqa: BLE001 - keep batch alive
            logger.warning("classify failed for %s: %s", msg.get("msg_id"), e)
            return {"behavior_tags": [], "intent_tags": []}
    return j


async def run(
    *,
    model: ModelKey = "deepseek",
    concurrency: int = 5,
    save_as: str | None = "eval_behavior",
) -> dict[str, Any]:
    msgs = load_test_messages()
    sem = asyncio.Semaphore(concurrency)
    preds = await asyncio.gather(*[_classify(m, model, sem) for m in msgs])

    report = ClassificationReport()
    for m, j in zip(msgs, preds, strict=True):
        report.update(
            true_tags=m.get("behavior_tags") or [],
            pred_tags=j.get("behavior_tags") or [],
        )

    out = {
        "metric": "behavior_tag_classification",
        "model": model,
        "results": report.to_dict(include_per_tag=False),
        "_note": "per-tag P/R suppressed (decision_log §7.3): 15 tags × 100 msgs ≈ 6.7/tag",
    }
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
