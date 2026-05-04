"""Embedding wrapper — Qwen3-Embedding-4B (main) + bge-m3 (baseline).

Uses sentence-transformers under the hood (both models are HF-hosted).
Per development_guide §11.2: Qwen3 embeddings must be L2-normalized.

Heavy model load is lazy + cached so importing this module costs nothing.
The class also accepts a deterministic stub mode for unit tests via the
`DM_DEFENSE_EMBED_STUB=1` env var — produces a hash-based pseudo-embedding
so the rest of the stack can be exercised without the 4B weights download.
"""
from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..config import get_settings

logger = logging.getLogger(__name__)


class Embedder:
    """Tiny wrapper that hides the sentence-transformers import cost."""

    def __init__(self, model_name: str, *, normalize: bool = True, dim: int = 1024):
        self.model_name = model_name
        self.normalize = normalize
        self._dim = dim
        # `Any` is intentional: SentenceTransformer is an optional dep and we
        # don't want to import it at type-check time. Lazy-loaded in `_ensure_loaded`.
        self._model: Any = None
        self._stub = os.getenv("DM_DEFENSE_EMBED_STUB", "0") == "1"

    @property
    def dim(self) -> int:
        if self._stub:
            return self._dim
        self._ensure_loaded()
        if self._stub or self._model is None:
            return self._dim
        return int(self._model.get_sentence_embedding_dimension())

    @property
    def is_stub(self) -> bool:
        return self._stub

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._stub:
            return
        if not _has_local_model_cache(self.model_name):
            logger.warning("Embedding model %s is not cached locally; using stub embedder", self.model_name)
            self._stub = True
            return
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        logger.info("Loading embedding model %s from local cache only ...", self.model_name)
        try:
            self._model = SentenceTransformer(
                self.model_name,
                trust_remote_code=True,
                local_files_only=True,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Embedding model %s is unavailable in local cache; using stub embedder: %s", self.model_name, e)
            self._stub = True

    def encode(self, texts: list[str] | str) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]

        if self._stub:
            return [_stub_vector(t, self._dim) for t in texts]

        self._ensure_loaded()
        if self._stub or self._model is None:
            return [_stub_vector(t, self._dim) for t in texts]
        vecs = self._model.encode(
            texts,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]


def _stub_vector(text: str, dim: int) -> list[float]:
    """Deterministic hash-based pseudo-embedding for offline tests."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype("float32")
    v /= np.linalg.norm(v) + 1e-9
    return v.tolist()


def _has_local_model_cache(model_name: str) -> bool:
    candidate = Path(model_name)
    if candidate.exists():
        return True
    repo_dir = model_name.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_dir}"
    snapshots = hub_dir / "snapshots"
    return snapshots.exists() and any(p.is_dir() for p in snapshots.iterdir())


@lru_cache(maxsize=2)
def get_embedder(name: str | None = None) -> Embedder:
    s = get_settings()
    return Embedder(name or s.embedding_model)
