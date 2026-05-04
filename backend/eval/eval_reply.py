"""Eval #5 — γ 代答接受率 (development_guide §7.1).

Two phases:
1. **Generate**: feed the 30 stranger scripts into γ specialist (or only the
   D-class subset — those are the dialogs that actually trigger 代答). Dump
   each (input_msg, persona, generated_reply, template_id) row to JSONL.
2. **Rate**: open the JSONL and let本人 + 朋友 ≥3 人 prompt-rate each row as
   `accept` / `minor_edit` / `rewrite`. Aggregate to ratios.

Phase 2 is interactive — see `--rate` mode in `run_eval.py`. This module
only handles the generation + aggregation halves so it can be reused in
ablations later.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from ..agents._routing import primary_intent
from ..agents.specialist_reply import specialist_reply_node
from ..agents.state import empty_state
from ._common import REPORTS_DIR, load_stranger_scripts, write_report

logger = logging.getLogger(__name__)

GENERATIONS_PATH = REPORTS_DIR / "eval_reply_generations.jsonl"


def _intent_for_route_managed(expected_intent: list[str] | str | None) -> str | None:
    """γ only fires on D-class. Pull a usable intent tag from the script meta."""
    if isinstance(expected_intent, str):
        intents = [expected_intent]
    else:
        intents = list(expected_intent or [])
    p = primary_intent(intents)
    if p and p.startswith(("D", "B")):
        return p
    return None


async def generate(*, save_as: str | None = "eval_reply", concurrency: int = 4) -> dict[str, Any]:
    """Phase 1 — produce γ replies for every D/B-class stranger script step.

    For each stranger we walk the script step-by-step, feeding the prior
    steps as history. Skips scripts whose expected intent is not D/B (γ
    doesn't fire there).
    """
    scripts = load_stranger_scripts()
    sem = asyncio.Semaphore(concurrency)
    rows: list[dict[str, Any]] = []

    async def _one(script: dict[str, Any]) -> None:
        intent = _intent_for_route_managed(script.get("expected_intent"))
        if not intent:
            return
        history: list[dict[str, Any]] = []
        for i, line in enumerate(script.get("script", []), start=1):
            state = empty_state()
            state["messages"] = list(history)
            state["current_msg"] = line
            state["intent_tags"] = [intent]
            state["route"] = "managed"
            state["user_id"] = "default_user"
            try:
                async with sem:
                    out = await specialist_reply_node(state)
            except Exception as e:  # noqa: BLE001
                logger.warning("γ gen failed (%s step %d): %s", script["stranger_id"], i, e)
                history.append({"from": script["name"], "text": line})
                continue
            rows.append({
                "stranger_id": script["stranger_id"],
                "stranger_name": script["name"],
                "step": i,
                "input_msg": line,
                "intent": intent,
                "template_id": out.get("reply_template_id"),
                "generated_reply": out.get("reply") or "",
                "rating": None,  # filled in phase 2
            })
            history.append({"from": script["name"], "text": line})

    await asyncio.gather(*[_one(s) for s in scripts])

    GENERATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GENERATIONS_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out: dict[str, Any] = {
        "metric": "reply_acceptance_generations",
        "n_generations": len(rows),
        "generations_path": str(GENERATIONS_PATH),
        "_note": "phase 2: 本人 + 3-5 朋友盲打分 (run_eval.py reply --rate)",
    }
    if save_as:
        write_report(f"{save_as}_generations", out)
    return out


def aggregate_ratings(
    *,
    generations_path: Path | None = None,
    save_as: str | None = "eval_reply",
) -> dict[str, Any]:
    """Phase 3 — sum the human ratings into accept/minor/rewrite ratios."""
    path = generations_path or GENERATIONS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"no generations at {path} — run `generate()` first then rate them"
        )
    counter: Counter[str] = Counter()
    n_rated = 0
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            r = row.get("rating")
            if r in {"accept", "minor_edit", "rewrite"}:
                counter[r] += 1
                n_rated += 1

    if n_rated == 0:
        ratios = {"accept": 0.0, "minor_edit": 0.0, "rewrite": 0.0}
    else:
        ratios = {k: round(counter.get(k, 0) / n_rated, 4)
                  for k in ("accept", "minor_edit", "rewrite")}

    out = {
        "metric": "reply_acceptance",
        "n_total": len(rows),
        "n_rated": n_rated,
        "ratios": ratios,
        "counts": dict(counter),
    }
    if save_as:
        write_report(save_as, out)
    return out


async def run(*, save_as: str | None = "eval_reply") -> dict[str, Any]:
    """Phase 1 wrapper — generation only. Use `aggregate_ratings()` after rating."""
    return await generate(save_as=save_as)


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(asyncio.run(generate()))
