"""CLI entry for the Day 11-12 evaluation harness.

Usage examples (from repo root):

    python -m backend.eval.run_eval all
    python -m backend.eval.run_eval recall
    python -m backend.eval.run_eval scam --no-rag
    python -m backend.eval.run_eval ablation rag
    python -m backend.eval.run_eval reply --rate    # interactive rating phase

Reports land in `backend/eval/reports/<task>.json`. The `report` subcommand
fills `docs/eval_report.md` placeholders from those JSON files.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from . import (
    _common,
    ablation_embedding,
    ablation_model,
    ablation_rag,
    eval_behavior,
    eval_dialog,
    eval_recall,
    eval_reply,
    eval_scam,
)
from ._common import read_report
from ._pipeline import RagConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single-task runners
# ---------------------------------------------------------------------------
async def _run_recall(_: argparse.Namespace) -> dict[str, Any]:
    return await eval_recall.run()


async def _run_behavior(args: argparse.Namespace) -> dict[str, Any]:
    return await eval_behavior.run(model=args.model)


async def _run_dialog(args: argparse.Namespace) -> dict[str, Any]:
    return await eval_dialog.run(model=args.model)


async def _run_scam(args: argparse.Namespace) -> dict[str, Any]:
    cfg = RagConfig(
        use_fingerprints=not args.no_rag,
        use_schema=not args.no_rag and not args.single_layer,
    )
    return await eval_scam.run(rag_config=cfg, model=args.model)


async def _run_reply(args: argparse.Namespace) -> dict[str, Any]:
    if args.rate:
        return _rate_replies_interactive()
    if args.aggregate:
        return eval_reply.aggregate_ratings()
    return await eval_reply.generate()


def _rate_replies_interactive() -> dict[str, Any]:
    """Walk every generation row and capture accept / minor_edit / rewrite."""
    path = eval_reply.GENERATIONS_PATH
    if not path.exists():
        print(f"[!] no generations at {path} — run `reply` first", file=sys.stderr)
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    print(f"opening {len(rows)} generations for rating. q=quit s=skip a=accept e=edit r=rewrite")
    for i, r in enumerate(rows):
        if r.get("rating"):
            continue
        print("\n---")
        print(f"[{i+1}/{len(rows)}] {r['stranger_name']} step {r['step']}: {r['input_msg']!r}")
        print(f"  template={r['template_id']} reply={r['generated_reply']!r}")
        choice = input("  rate (a/e/r/s/q): ").strip().lower()
        if choice == "q":
            break
        if choice == "s":
            continue
        rating = {"a": "accept", "e": "minor_edit", "r": "rewrite"}.get(choice)
        if rating:
            r["rating"] = rating
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return eval_reply.aggregate_ratings()


# ---------------------------------------------------------------------------
# Ablation dispatcher
# ---------------------------------------------------------------------------
async def _run_ablation(args: argparse.Namespace) -> dict[str, Any]:
    kind = args.kind
    if kind == "rag":
        return await ablation_rag.run(model=args.model)
    if kind == "model":
        return await ablation_model.run()
    if kind == "embedding":
        return await ablation_embedding.run()
    raise ValueError(f"unknown ablation kind: {kind}")


# ---------------------------------------------------------------------------
# All-in-one
# ---------------------------------------------------------------------------
async def _run_all(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["recall"] = await eval_recall.run()
    out["behavior"] = await eval_behavior.run(model=args.model_intent)
    out["dialog"] = await eval_dialog.run(model=args.model_intent)
    out["scam"] = await eval_scam.run(model=args.model_judge)
    out["reply_generations"] = await eval_reply.generate()
    out["ablation_rag"] = await ablation_rag.run(model=args.model_judge)
    out["ablation_model"] = await ablation_model.run()
    out["ablation_embedding"] = await ablation_embedding.run()
    return out


# ---------------------------------------------------------------------------
# Markdown report writer (fills docs/eval_report.md placeholders)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_REPORT_MD = REPO_ROOT / "docs" / "eval_report.md"


def _fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{round(x * 100, 1)}%"


def _fmt_num(x: float | None, digits: int = 4) -> str:
    return "—" if x is None else f"{round(x, digits)}"


def _build_markdown() -> str:
    """Compose docs/eval_report.md from the latest JSON reports.

    Anything missing renders as `—` so a partially-run eval still produces
    a valid report.
    """
    rec = (read_report("eval_recall") or {}).get("results", {})
    beh = (read_report("eval_behavior") or {}).get("results", {})
    dia = (read_report("eval_dialog") or {}).get("results", {})
    scam = (read_report("eval_scam") or {}).get("results", {})
    reply = read_report("eval_reply") or {}

    abl_rag = read_report("ablation_rag") or {}
    abl_model = read_report("ablation_model") or {}
    abl_embed = read_report("ablation_embedding") or {}

    # ----- Hero table (RAG ablation) -----
    rag_rows: list[str] = []
    for r in abl_rag.get("runs", []):
        res = r.get("results", {})
        rag_rows.append(
            f"| {r.get('variant', '?')} | {_fmt_pct(res.get('top1'))} "
            f"| {_fmt_pct(res.get('top3'))} "
            f"| {_fmt_pct(res.get('evidence_chain_hit_rate'))} |"
        )
    if not rag_rows:
        rag_rows.append("| (尚未运行 ablation_rag) | — | — | — |")

    # ----- Model ablation -----
    model_rows: list[str] = []
    for r in abl_model.get("runs", []):
        if r.get("skipped") or r.get("error"):
            model_rows.append(f"| {r['variant']} | — | — | {r.get('reason', r.get('error', '—'))} |")
            continue
        res = r.get("results", {})
        model_rows.append(
            f"| {r['variant']} | {_fmt_num(res.get('macro_f1'))} | "
            f"{_fmt_num(res.get('n_samples'))} 样本 | {res.get('n_tags_observed', 0)} tags |"
        )
    if not model_rows:
        model_rows.append("| (尚未运行 ablation_model) | — | — | — |")

    # ----- Embedding ablation -----
    embed_rows: list[str] = []
    for r in abl_embed.get("runs", []):
        if r.get("error"):
            embed_rows.append(f"| {r['variant']} | — | — | — | {r['error'][:40]} |")
            continue
        res = r.get("results", {})
        embed_rows.append(
            f"| {r['variant']} | {_fmt_num(res.get('recall@1'))} | "
            f"{_fmt_num(res.get('recall@5'))} | {_fmt_num(res.get('recall@10'))} | "
            f"{_fmt_num(res.get('mrr'))} |"
        )
    if not embed_rows:
        embed_rows.append("| (尚未运行 ablation_embedding) | — | — | — | — |")

    # ----- Reply acceptance -----
    reply_ratios = reply.get("ratios", {})
    reply_table = (
        f"| 接受 | {_fmt_pct(reply_ratios.get('accept'))} |\n"
        f"| 小修 | {_fmt_pct(reply_ratios.get('minor_edit'))} |\n"
        f"| 重写 | {_fmt_pct(reply_ratios.get('rewrite'))} |"
    )
    rated = reply.get("n_rated", 0)
    total = reply.get("n_total", 0)
    if not rated:
        reply_note = (
            "_phase 2 未完成: 已生成 "
            f"{total} 条回复, 待本人 + 3-5 朋友盲打分._"
        )
    else:
        reply_note = f"_打分进度: {rated}/{total}._"

    return f"""# 评测报告 · DM Defense Agent

> Day 11-12 产出. 数据自 `backend/eval/reports/*.json` 自动回填.
> 报告纪律 (decision_log §7.3): 16 标签 × 50 对话 ≈ 3 样本/标签 →
> 只报 macro-F1 + 主类 (A/B/C/D) P/R, 不报每细标签 P/R 单值.

## 1. Hero 指标 — 黑产剧本判定 top-1 准确率

| 配置 | top-1 | top-3 | 引用链命中率 |
|------|-------|-------|--------------|
{chr(10).join(rag_rows)}

## 2. 模型横评 — 16 类对话级人设标 macro-F1

| 模型 | macro-F1 | 样本 | 观察到的标签数 |
|------|----------|------|----------------|
{chr(10).join(model_rows)}

## 3. Embedding 对比 — 话术指纹召回

| Embedding | recall@1 | recall@5 | recall@10 | MRR |
|-----------|----------|----------|-----------|-----|
{chr(10).join(embed_rows)}

## 4. 单任务指标速览

- **话术指纹召回 (生产 embedding)**: recall@5 = {_fmt_num(rec.get('recall@5'))} · MRR = {_fmt_num(rec.get('mrr'))}
- **消息级行为标 macro-F1**: {_fmt_num(beh.get('macro_f1'))} (n = {beh.get('n_samples', 0)})
- **对话级人设标 macro-F1**: {_fmt_num(dia.get('macro_f1'))} (n = {dia.get('n_samples', 0)})
- **黑产剧本判定 (双层 RAG)**: top-1 = {_fmt_pct(scam.get('top1'))} · top-3 = {_fmt_pct(scam.get('top3'))} · 引用链命中率 = {_fmt_pct(scam.get('evidence_chain_hit_rate'))}

## 5. 主类 P/R 速览 (对话级人设标)

| 主类 | 名称 | precision | recall | f1 | support |
|------|------|-----------|--------|----|---------|
{_render_primary_table(dia.get('primary_class', {}))}

## 6. γ 代答接受率 (人工评测, 本人 + 3-5 朋友盲打分)

| 评级 | 比例 |
|------|------|
{reply_table}

{reply_note}

## 7. 数据物理隔离声明

- RAG 库 (`data/fingerprints.jsonl` + `data/scenarios/`): 国家反诈中心 + 警方公众号
- 测试集 (`data/test_messages.jsonl` + `data/test_dialogs.jsonl`): 知乎反诈话题精华贴 + LLM 生成 + 真人审核
- 隔离校验脚本: `python scripts/verify_isolation.py`

## 8. Langfuse 实验链接

Langfuse `LANGFUSE_HOST` 配置后, 三组 ablation 自动写 trace.
Dashboard 路径: `<LANGFUSE_HOST>/project/<id>/traces?tag=ablation_rag` (其余同名).
"""


def _render_primary_table(primary: dict[str, Any]) -> str:
    if not primary:
        return "| — | — | — | — | — | — |"
    rows: list[str] = []
    for cls in ("A", "B", "C", "D"):
        m = primary.get(cls) or {}
        rows.append(
            f"| {cls} | {m.get('name', '—')} | {_fmt_num(m.get('precision'))} | "
            f"{_fmt_num(m.get('recall'))} | {_fmt_num(m.get('f1'))} | {m.get('support', 0)} |"
        )
    return "\n".join(rows)


def _write_report(_: argparse.Namespace) -> dict[str, Any]:
    """Render docs/eval_report.md from JSON reports.

    Refuses to overwrite a hand-edited placeholder when no metrics have
    been generated yet — otherwise running `report` before `all` would
    silently destroy the template tables that decision_log §7 specifies.
    """
    EVAL_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    has_any = any(_common.REPORTS_DIR.glob("*.json"))
    if not has_any:
        msg = (
            f"[skip] no JSON metrics under {_common.REPORTS_DIR} — "
            "run `recall|behavior|dialog|scam|reply|ablation|all` first."
        )
        print(msg, file=sys.stderr)
        return {"path": str(EVAL_REPORT_MD), "skipped": True, "reason": msg}
    md = _build_markdown()
    EVAL_REPORT_MD.write_text(md, encoding="utf-8")
    return {"path": str(EVAL_REPORT_MD), "bytes": len(md)}


# ---------------------------------------------------------------------------
# argparse wiring
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("backend.eval.run_eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("recall", help="话术指纹召回 recall@k / MRR")

    p_beh = sub.add_parser("behavior", help="消息级行为标 macro-F1")
    p_beh.add_argument("--model", default="deepseek", choices=["deepseek", "qwen", "glm"])

    p_dia = sub.add_parser("dialog", help="对话级人设标 macro-F1")
    p_dia.add_argument("--model", default="deepseek", choices=["deepseek", "qwen", "glm"])

    p_scam = sub.add_parser("scam", help="δ 黑产剧本判定 top-k + 引用链")
    p_scam.add_argument("--model", default="qwen", choices=["deepseek", "qwen", "glm"])
    p_scam.add_argument("--no-rag", action="store_true", help="禁用 RAG 直判")
    p_scam.add_argument("--single-layer", action="store_true", help="仅 fingerprint 层")

    p_reply = sub.add_parser("reply", help="γ 代答 — 生成 / 评分 / 聚合")
    p_reply.add_argument("--rate", action="store_true", help="交互式打分")
    p_reply.add_argument("--aggregate", action="store_true", help="只聚合已有打分")

    p_abl = sub.add_parser("ablation", help="3 组 ablation")
    p_abl.add_argument("kind", choices=["rag", "model", "embedding"])
    p_abl.add_argument("--model", default="qwen", choices=["deepseek", "qwen", "glm"])

    p_all = sub.add_parser("all", help="跑全部 5 张表 + 3 组 ablation")
    p_all.add_argument("--model-intent", default="deepseek")
    p_all.add_argument("--model-judge", default="qwen")

    sub.add_parser("report", help="把 reports/*.json 渲染成 docs/eval_report.md")

    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
    )
    args = _build_parser().parse_args(argv)

    cmd = args.cmd
    handlers_async = {
        "recall": _run_recall,
        "behavior": _run_behavior,
        "dialog": _run_dialog,
        "scam": _run_scam,
        "reply": _run_reply,
        "ablation": _run_ablation,
        "all": _run_all,
    }
    if cmd in handlers_async:
        result = asyncio.run(handlers_async[cmd](args))
    elif cmd == "report":
        result = _write_report(args)
    else:
        raise SystemExit(f"unknown cmd: {cmd}")

    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(f"\nreports → {_common.REPORTS_DIR}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
