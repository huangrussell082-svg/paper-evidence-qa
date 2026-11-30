"""Re-rank retrieved passages with a CrossEncoder."""

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RerankingRetriever:
    """Retrieve candidates first, then re-rank them by query relevance."""

    def __init__(
        self,
        retriever: Any,
        model_name: str = DEFAULT_RERANKER_MODEL_NAME,
        model: Any | None = None,
        candidate_k: int = 10,
    ) -> None:
        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1.")

        self.retriever = retriever
        self.model_name = model_name
        self.candidate_k = candidate_k
        self.model = model or self._load_model(model_name)

    @staticmethod
    def _load_model(model_name: str) -> Any:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "Reranking requires sentence-transformers. Install it "
                "with: conda run -n gap-ai python -m pip install "
                "sentence-transformers"
            ) from error

        try:
            return CrossEncoder(model_name, local_files_only=True)
        except OSError:
            return CrossEncoder(model_name)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve candidates and return them by CrossEncoder score."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        candidate_count = max(top_k, self.candidate_k)
        candidates = self.retriever.search(
            query,
            top_k=candidate_count,
        )

        return self.rerank(query, candidates)[:top_k]

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """Score a supplied pool without rerunning retrieval."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if not candidates:
            return []
        pairs = [(query, candidate["text"]) for candidate in candidates]
        scores = np.asarray(
            self.model.predict(
                pairs,
                show_progress_bar=False,
            )
        ).reshape(-1)

        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Reranker must return one finite score per candidate.")
        reranked = []
        for candidate, score in zip(candidates, scores):
            result = candidate.copy()
            result["rerank_score"] = float(score)
            reranked.append(result)

        reranked.sort(
            key=lambda result: result["rerank_score"],
            reverse=True,
        )
        return reranked