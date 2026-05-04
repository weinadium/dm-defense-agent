"""Ablation B — model横评 (development_guide §7.2 / decision_log §7).

Runs the dialog intent classifier (eval_dialog) under three OpenAI-compat
backends:
    deepseek   → DeepSeek V4 Flash
    qwen       → Qwen 3.6 Max
    glm        → GLM-5.1   (decision_log §10 第一砍, OK if missing key)

Skips a vendor automatically when its API key is the placeholder default,
so the ablation still produces a partial table on incomplete environments.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..config import get_settings
from . import eval_dialog
from ._common import write_report
from ._langfuse import log_experiment
from ._pipeline import ModelKey

logger = logging.getLogger(__name__)


def _key_present(model: ModelKey) -> bool:
    s = get_settings()
    if model == "deepseek":
        return bool(s.deepseek_api_key) and "replace-me" not in s.deepseek_api_key
    if model == "qwen":
        return bool(s.dashscope_api_key) and "replace-me" not in s.dashscope_api_key
    if model == "glm":
        return bool(s.zhipu_api_key) and "replace-me" not in s.zhipu_api_key
    return False


async def run(
    *,
    models: tuple[ModelKey, ...] = ("deepseek", "qwen", "glm"),
    save_as: str | None = "ablation_model",
    skip_missing_keys: bool = True,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for m in models:
        if skip_missing_keys and not _key_present(m):
            logger.warning("[ablation_model] skipping %s — API key missing", m)
            runs.append({"variant": m, "skipped": True, "reason": "api_key_missing"})
            continue
        logger.info("[ablation_model] running variant=%s", m)
        try:
            res = await eval_dialog.run(model=m, save_as=None)
        except Exception as e:  # noqa: BLE001
            logger.warning("[ablation_model] %s failed: %s", m, e)
            runs.append({"variant": m, "error": str(e)[:200]})
            continue
        runs.append({"variant": m, **res})
        log_experiment(
            experiment="ablation_model",
            variant=m,
            metrics=res["results"],
            metadata={"task": "dialog_intent_classification"},
        )

    out = {"experiment": "ablation_model", "runs": runs}
    if save_as:
        write_report(save_as, out)
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(run()))
