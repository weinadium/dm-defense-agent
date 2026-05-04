"""综合审查 Day 3-5 全部数据集.

检查项 (decision_log §6 §7 + development_guide §4 +  intent_taxonomy.md §5):
  1. JSON / JSONL 合法性
  2. 16 张剧本卡覆盖 6 个 C 子类 (杀猪盘 4 + PUA 3 + ABC 5 + 海王 2 + 索隐私 1 + 微商 1)
  3. fingerprint 200 条, fp_id 唯一 + 顺序连续
  4. 剧本卡的 fingerprint_ids 与 fingerprints.jsonl 反向一致
  5. test_messages 100 条, 15 行为标全覆盖, 每标 ≥3
  6. test_dialogs 50 段, 16 人设标全覆盖, 每标 ≥3
  7. test_dialogs 中 hit_fingerprints 引用的 fp_id 存在
  8. stranger_scripts 30 段, 分布: 10 C 类 (覆盖 6 子标) + 10 D 类 + 10 A+B 类
  9. 来源分布: 60% 知乎反诈 + 40% LLM+人审 (test_messages, test_dialogs)

退出码: 0 = 全过, 1 = 任一失败
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from glob import glob
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EXPECTED_BEHAVIOR_TAGS = {
    "Q1", "Q2", "Q3", "Q4",
    "P1", "P2", "P3", "P4",
    "T1", "T2", "T3",
    "E1", "E2", "E3", "E4",
}
EXPECTED_INTENT_TAGS = {
    "A1", "A2", "A3",
    "B1", "B2", "B3",
    "C1", "C2", "C3", "C4", "C5", "C6",
    "D1", "D2", "D3", "D4",
}
EXPECTED_C_SUB_CATEGORIES = {"C1", "C2", "C3", "C4", "C5", "C6"}


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise RuntimeError(f"{path.name}:{i} JSON 解析失败: {e}")
    return out


def check(name: str, ok: bool, detail: str = "") -> bool:
    flag = "[PASS]" if ok else "[FAIL]"
    line = f"{flag} {name}"
    if detail:
        line += f" — {detail}"
    print(line)
    return ok


def main() -> int:
    results: list[bool] = []

    scenario_files = sorted(glob(str(DATA_DIR / "scenarios" / "*.json")))
    scenarios = []
    for p in scenario_files:
        try:
            with open(p, "r", encoding="utf-8") as f:
                scenarios.append(json.load(f))
        except json.JSONDecodeError as e:
            results.append(check(f"剧本卡 JSON 合法性 {p}", False, str(e)))
            continue
    results.append(check("剧本卡 JSON 合法性", True, f"{len(scenarios)} 张"))

    results.append(check(
        "剧本卡数量 (15-20)",
        15 <= len(scenarios) <= 20,
        f"实际 {len(scenarios)} 张",
    ))

    cat_counter = Counter(s["category"] for s in scenarios)
    expected_distribution = {"C1": 4, "C2": 3, "C3": 5, "C4": 2, "C5": 1, "C6": 1}
    cat_ok = True
    for cat, expected in expected_distribution.items():
        if cat_counter.get(cat, 0) != expected:
            cat_ok = False
    results.append(check(
        "剧本卡分布 (杀猪盘 4 + PUA 3 + ABC 5 + 海王 2 + 索隐私 1 + 微商 1)",
        cat_ok,
        f"实际 {dict(cat_counter)}",
    ))

    fingerprints = load_jsonl(DATA_DIR / "fingerprints.jsonl")
    results.append(check(
        "话术指纹数量 (150-250)",
        150 <= len(fingerprints) <= 250,
        f"实际 {len(fingerprints)} 条",
    ))

    fp_ids = [fp["fp_id"] for fp in fingerprints]
    results.append(check(
        "fp_id 唯一性",
        len(fp_ids) == len(set(fp_ids)),
        f"重复 {len(fp_ids) - len(set(fp_ids))} 条",
    ))

    expected_ids = [f"fp_{i:03d}" for i in range(1, len(fingerprints) + 1)]
    results.append(check(
        "fp_id 顺序连续 (fp_001 → fp_NNN)",
        fp_ids == expected_ids,
    ))

    fp_id_set = set(fp_ids)
    fp_to_scene = {fp["fp_id"]: fp["scene_id"] for fp in fingerprints}
    cross_ok = True
    cross_errors = []
    for s in scenarios:
        for fid in s["fingerprint_ids"]:
            if fid not in fp_id_set:
                cross_ok = False
                cross_errors.append(f"剧本 {s['scene_id']} 引用不存在 {fid}")
            elif fp_to_scene[fid] != s["scene_id"]:
                cross_ok = False
                cross_errors.append(
                    f"剧本 {s['scene_id']} 引用 {fid}, 但指纹归属 {fp_to_scene[fid]}"
                )
    results.append(check(
        "剧本卡 ↔ 指纹双向一致",
        cross_ok,
        "; ".join(cross_errors[:3]) if cross_errors else "",
    ))

    test_messages = load_jsonl(DATA_DIR / "test_messages.jsonl")
    results.append(check(
        "test_messages 数量 = 100",
        len(test_messages) == 100,
        f"实际 {len(test_messages)}",
    ))

    msg_behavior_counter: Counter[str] = Counter()
    msg_intent_counter: Counter[str] = Counter()
    for m in test_messages:
        for t in m["behavior_tags"]:
            msg_behavior_counter[t] += 1
        for t in m["intent_tags"]:
            msg_intent_counter[t] += 1

    missing_b = [t for t in EXPECTED_BEHAVIOR_TAGS if msg_behavior_counter[t] < 3]
    results.append(check(
        "test_messages 15 行为标全覆盖, 每标 ≥3",
        not missing_b,
        f"缺失 {missing_b}" if missing_b else "all ≥3",
    ))

    test_dialogs = load_jsonl(DATA_DIR / "test_dialogs.jsonl")
    results.append(check(
        "test_dialogs 数量 = 50",
        len(test_dialogs) == 50,
        f"实际 {len(test_dialogs)}",
    ))

    dialog_intent_counter: Counter[str] = Counter()
    for d in test_dialogs:
        for t in d["dialog_intent"]:
            dialog_intent_counter[t] += 1

    missing_i = [t for t in EXPECTED_INTENT_TAGS if dialog_intent_counter[t] < 3]
    results.append(check(
        "test_dialogs 16 人设标全覆盖, 每标 ≥3",
        not missing_i,
        f"缺失 {missing_i}" if missing_i else "all ≥3",
    ))

    hit_ref_ok = True
    hit_errors = []
    for d in test_dialogs:
        for fid in d.get("hit_fingerprints") or []:
            if fid not in fp_id_set:
                hit_ref_ok = False
                hit_errors.append(f"对话 {d['dialog_id']} 引用不存在指纹 {fid}")
    results.append(check(
        "test_dialogs hit_fingerprints 引用合法",
        hit_ref_ok,
        "; ".join(hit_errors[:3]) if hit_errors else "",
    ))

    strangers = load_jsonl(DATA_DIR / "stranger_scripts.jsonl")
    results.append(check(
        "stranger_scripts 数量 = 30",
        len(strangers) == 30,
        f"实际 {len(strangers)}",
    ))

    s_class_counter: Counter[str] = Counter()
    s_c_sub: set[str] = set()
    for s in strangers:
        primary = s["expected_intent"][0]
        cls = primary[0]
        s_class_counter[cls] += 1
        if cls == "C":
            for it in s["expected_intent"]:
                if it in EXPECTED_C_SUB_CATEGORIES:
                    s_c_sub.add(it)

    results.append(check(
        "stranger_scripts 分布 (10 C / 10 D / 10 A+B)",
        s_class_counter["C"] == 10
        and s_class_counter["D"] == 10
        and (s_class_counter["A"] + s_class_counter["B"]) == 10,
        f"实际 C={s_class_counter['C']} D={s_class_counter['D']} A+B={s_class_counter['A'] + s_class_counter['B']}",
    ))

    results.append(check(
        "stranger_scripts C 类覆盖 6 个细标 (C1-C6)",
        s_c_sub == EXPECTED_C_SUB_CATEGORIES,
        f"覆盖 {sorted(s_c_sub)}, 缺失 {sorted(EXPECTED_C_SUB_CATEGORIES - s_c_sub)}",
    ))

    msg_source_counter = Counter(m["source"] for m in test_messages)
    msg_zhihu_pct = msg_source_counter.get("知乎反诈话题", 0) / len(test_messages)
    results.append(check(
        "test_messages 来源分布 ~60% 知乎反诈 + ~40% LLM+人审",
        0.5 <= msg_zhihu_pct <= 0.7,
        f"知乎 {msg_zhihu_pct:.0%} / LLM {1 - msg_zhihu_pct:.0%}",
    ))

    dlg_source_counter = Counter(d["source"] for d in test_dialogs)
    dlg_zhihu_pct = dlg_source_counter.get("知乎反诈话题", 0) / len(test_dialogs)
    results.append(check(
        "test_dialogs 来源分布 ~60% 知乎反诈 + ~40% LLM+人审",
        0.5 <= dlg_zhihu_pct <= 0.7,
        f"知乎 {dlg_zhihu_pct:.0%} / LLM {1 - dlg_zhihu_pct:.0%}",
    ))

    print()
    print(f"通过 {sum(results)}/{len(results)} 项")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
