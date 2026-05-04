"""One-shot Chroma index builder.

Usage:
    python scripts/build_rag_index.py                   # uses Qwen3-Embedding-4B
    DM_DEFENSE_EMBED_STUB=1 python scripts/build_rag_index.py   # offline test
    python scripts/build_rag_index.py --embedding bge   # ablation rebuild
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make `backend` importable when run from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import get_settings  # noqa: E402
from backend.rag.embedder import Embedder  # noqa: E402
from backend.rag.fingerprint_store import FingerprintStore  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("build_rag_index")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding",
        choices=["qwen", "bge"],
        default="qwen",
        help="qwen=Qwen3-Embedding-4B (主), bge=bge-m3 (baseline ablation)",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="override Chroma collection name (defaults from .env)",
    )
    args = parser.parse_args()

    s = get_settings()
    model_name = s.embedding_model if args.embedding == "qwen" else s.baseline_embedding
    embedder = Embedder(model_name)
    store = FingerprintStore(embedder=embedder, collection_name=args.collection)
    n = store.rebuild(s.fingerprints_path)
    log.info("done. embedding=%s collection=%s rows=%d", model_name, store.collection_name, n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
