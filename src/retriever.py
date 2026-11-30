"""Embedding-based semantic retrieval for research-paper chunks."""

from __future__ import annotations

import re
from typing import Any

import numpy as np


DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
REFERENCE_HEADING = re.compile(r"^\s*(?:\d+\s+)?references\b", re.IGNORECASE)


def load_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    local_files_only: bool = False,
) -> Any:
    """Load the tested default snapshot, preferring the local cache."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Semantic search requires sentence-transformers. Install it "
            "with: conda run -n gap-ai python -m pip install "
            "sentence-transformers"
        ) from error

    revision = DEFAULT_MODEL_REVISION if model_name == DEFAULT_MODEL_NAME else None
    try:
        return SentenceTransformer(model_name, revision=revision, local_files_only=True)
    except OSError:
        if local_files_only:
            raise
        return SentenceTransformer(model_name, revision=revision)


class SemanticRetriever:
    """Build a reusable cosine-similarity index over text chunks."""

    def __init__(
        self,
        chunks: list[dict],
        model_name: str = DEFAULT_MODEL_NAME,
        model: Any | None = None,
        exclude_references: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a retriever with no chunks.")

        self.chunks = self._content_chunks(chunks) if exclude_references else list(chunks)
        if not self.chunks:
            raise ValueError("No searchable chunks remain after filtering references.")
        self.model_name = model_name
        self.model = model or load_embedding_model(model_name)

        texts = [chunk["text"] for chunk in self.chunks]
        self.chunk_embeddings = self.model.encode_document(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    @staticmethod
    def _content_chunks(chunks: list[dict]) -> list[dict]:
        """Exclude the bibliography, which otherwise dominates some queries."""
        for index, chunk in enumerate(chunks):
            if REFERENCE_HEADING.match(chunk["text"]):
                return list(chunks[:index])
        return list(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return chunks ranked by cosine similarity to the query."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_embedding = self.model.encode_query(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        # L2-normalized vectors make the dot product equal cosine similarity.
        scores = np.dot(self.chunk_embeddings, query_embedding)
        top_indices = np.argsort(scores)[::-1][: min(top_k, len(self.chunks))]

        results = []
        for index in top_indices:
            result = self.chunks[int(index)].copy()
            result["score"] = float(scores[index])
            results.append(result)

        return results


def search_chunks(query: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    """One-off semantic search; reuse SemanticRetriever for many queries."""
    return SemanticRetriever(chunks).search(query, top_k)
