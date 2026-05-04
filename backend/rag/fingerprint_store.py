"""Facts layer — vector store of 黑产话术指纹 (decision_log §3.1).

Reads `data/fingerprints.jsonl`, stores in Chroma persistent collection.
Build via `scripts/build_rag_index.py`; query via `FingerprintStore().search()`.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import get_settings
from .embedder import Embedder, get_embedder

logger = logging.getLogger(__name__)


@dataclass
class FingerprintHit:
    fp_id: str
    text: str
    scene_id: str
    score: float  # similarity (1 - cosine distance) ∈ [0, 1]
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FingerprintStore:
    """Chroma-backed nearest-neighbour search over 150-250 fingerprints."""

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        collection_name: str | None = None,
        persist_dir: str | None = None,
    ):
        s = get_settings()
        self.embedder = embedder or get_embedder()
        self.collection_name = collection_name or s.chroma_collection_fingerprint
        self.persist_dir = persist_dir or s.chroma_dir
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        # `Any` because chromadb is a heavy lazy import and its types live in
        # a private module — we don't want to pin to chromadb internals here.
        self._client: Any = None
        self._col: Any = None

    # ----- lazy chroma init (heavy import) -----
    def _col_handle(self):
        if self._col is not None:
            return self._col
        import chromadb  # noqa: PLC0415

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._col = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._col

    # ----- write -----
    def rebuild(self, fingerprints_path: Path | str | None = None) -> int:
        """Drop + recreate collection from `fingerprints.jsonl`. Returns row count."""
        s = get_settings()
        path = Path(fingerprints_path or s.fingerprints_path)
        if not path.exists():
            raise FileNotFoundError(f"fingerprints file missing: {path}")

        # Drop & recreate so embedding-dim changes don't pollute the index.
        import chromadb  # noqa: PLC0415

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:  # noqa: BLE001 -- collection may not exist yet
            pass
        self._col = self._client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ids.append(row["fp_id"])
                docs.append(row["text"])
                metas.append({
                    "scene_id": row["scene_id"],
                    "source": row.get("source", ""),
                })

        if not ids:
            return 0

        embs = self.embedder.encode(docs)
        # Chroma chokes on huge single batches — chunk to 64.
        for i in range(0, len(ids), 64):
            self._col.add(
                ids=ids[i : i + 64],
                embeddings=embs[i : i + 64],
                documents=docs[i : i + 64],
                metadatas=metas[i : i + 64],
            )
        logger.info("FingerprintStore rebuilt: %d rows", len(ids))
        return len(ids)

    def count(self) -> int:
        return int(self._col_handle().count())

    def _search_lexical(self, query: str, top_k: int) -> list[FingerprintHit]:
        col = self._col_handle()
        rows = col.get(include=["documents", "metadatas"])
        ids = rows.get("ids", [])
        docs = rows.get("documents", [])
        metas = rows.get("metadatas", [])
        query_terms = _terms(query)
        scored: list[FingerprintHit] = []
        for fp_id, doc, meta in zip(ids, docs, metas, strict=False):
            doc_terms = _terms(doc)
            overlap = len(query_terms & doc_terms)
            if overlap == 0:
                continue
            denom = max(len(query_terms), 1)
            score = round(overlap / denom, 4)
            scored.append(
                FingerprintHit(
                    fp_id=fp_id,
                    text=doc,
                    scene_id=str(meta.get("scene_id", "")),
                    score=score,
                    source=meta.get("source") or None,
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

    # ----- read -----
    def search(self, query: str, top_k: int = 5) -> list[FingerprintHit]:
        col = self._col_handle()
        if self.embedder.is_stub:
            return self._search_lexical(query, top_k)
        emb = self.embedder.encode(query)[0]
        if self.embedder.is_stub:
            return self._search_lexical(query, top_k)
        res = col.query(query_embeddings=[emb], n_results=top_k)

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        hits: list[FingerprintHit] = []
        for fp_id, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
            score = max(0.0, 1.0 - float(dist))
            hits.append(
                FingerprintHit(
                    fp_id=fp_id,
                    text=doc,
                    scene_id=str(meta.get("scene_id", "")),
                    score=round(score, 4),
                    source=meta.get("source") or None,
                )
            )
        return hits


def _terms(text: str) -> set[str]:
    latin = {m.group(0).lower() for m in re.finditer(r"[a-zA-Z0-9_]+", text)}
    han = {ch for ch in text if "一" <= ch <= "鿿"}
    return latin | han
