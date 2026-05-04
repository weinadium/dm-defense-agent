"""Eval #3 — 对话级人设标 macro-F1 + 主类 P/R (development_guide §7.1).

For each labeled dialog in `data/test_dialogs.jsonl` we feed the full
message stream into β supervisor (last message as `current_msg`, prior as
history), collect predicted `intent_tags`, then macro-F1 across the 16
对话级 tags + 4-class roll-up.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ._common import ClassificationReport, load_test_dialogs, write_report
from ._pipeline import ModelKey, run_intent_pipeline

logger = logging.getLogger(__name__)


async def _classify(dialog: dict[str, Any], model: ModelKey, sem: asyncio.Semaphore) -> list[str]:
    msgs = dialog.get("messages") or []
    if not msgs:
        return []
    history = [{"from": "对方", "text": m["text"]} for m in msgs[:-1]]
    current = msgs[-1]["text"]
    async with sem:
        try:
            j = await run_intent_pipeline(current_msg=current, history=history, model=model)
        except Exception as e:  # noqa: BLE001
            logger.warning("dialog classify failed for %s: %s", dialog.get("dialog_id"), e)
            return []
    return j.get("intent_tags") or []


async def run(
    *,
    model: ModelKey = "deepseek",
    concurrency: int = 5,
    save_as: str | None = "eval_dialog",
) -> dict[str, Any]:
    dialogs = load_test_dialogs()
    sem = asyncio.Semaphore(concurrency)
    preds = await asyncio.gather(*[_classify(d, model, sem) for d in dialogs])

    report = ClassificationReport()
    for d, pred in zip(dialogs, preds, strict=True):
        report.update(true_tags=d.get("dialog_intent") or [], pred_tags=pred)

    out = {
        "metric": "dialog_intent_classification",
        "model": model,
        "results": report.to_dict(include_per_tag=False),
        "_note": "per-tag P/R suppressed (decision_log §7.3): 16 tags × 50 dialogs ≈ 3/tag",
    }
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
