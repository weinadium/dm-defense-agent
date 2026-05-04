"""验证 RAG (fingerprints.jsonl) 与测试集 (test_messages.jsonl, test_dialogs.jsonl) 无字面重叠.

decision_log.md §6 / development_guide.md §4.4 铁律:
  RAG 数据 (国家反诈中心 + 警方公众号) 与测试集 (知乎反诈 + LLM+人审) 物理隔离,
  防止数据泄漏导致评测虚高.

退出码: 0 = 通过, 1 = 检测到重叠
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def normalize(text: str) -> str:
    """去除空格、标点变体, 统一比对."""
    return "".join(text.split()).lower()


def load_fingerprints() -> set[str]:
    fps: set[str] = set()
    with (DATA_DIR / "fingerprints.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            fps.add(normalize(obj["text"]))
    return fps


def load_test_message_texts() -> list[tuple[str, str]]:
    """返回 (msg_id, normalized_text) 列表."""
    out: list[tuple[str, str]] = []
    with (DATA_DIR / "test_messages.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            out.append((obj["msg_id"], normalize(obj["text"])))
    return out


def load_test_dialog_texts() -> list[tuple[str, str]]:
    """返回 (dialog_id::idx, normalized_text) 列表."""
    out: list[tuple[str, str]] = []
    with (DATA_DIR / "test_dialogs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            for i, msg in enumerate(obj["messages"]):
                out.append((f"{obj['dialog_id']}::{i}", normalize(msg["text"])))
    return out


def main() -> int:
    fingerprints = load_fingerprints()
    msg_pairs = load_test_message_texts()
    dlg_pairs = load_test_dialog_texts()

    overlaps: list[tuple[str, str, str]] = []
    for ref_id, text in msg_pairs:
        if text in fingerprints:
            overlaps.append(("test_messages", ref_id, text))
    for ref_id, text in dlg_pairs:
        if text in fingerprints:
            overlaps.append(("test_dialogs", ref_id, text))

    print(f"RAG 指纹数: {len(fingerprints)}")
    print(f"测试单消息数: {len(msg_pairs)}")
    print(f"测试对话句子数: {len(dlg_pairs)}")
    print(f"字面重叠: {len(overlaps)}")

    if overlaps:
        print("\n[FAIL] 检测到字面重叠 (违反物理隔离铁律):")
        for source, ref_id, text in overlaps:
            print(f"  - {source} {ref_id}: {text}")
        return 1

    print("\n[PASS] 物理隔离通过. RAG 指纹与测试集无字面重叠.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
