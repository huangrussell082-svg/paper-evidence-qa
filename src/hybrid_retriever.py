"""Hybrid retrieval using Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any

from src.retriever import SemanticRetriever
from src.tfidf_retriever import TfidfRetriever


class HybridRetriever:
    """Combine TF-IDF and embedding rankings using RRF."""

    def __init__(
        self,
        chunks: list[dict],
        rrf_k: int = 1,
        fusion_depth: int = 10,
        semantic_model: Any | None = None,
        *,
        exclude_references: bool = True,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        if fusion_depth < 1:
            raise ValueError("fusion_depth must be at least 1.")

        self.rrf_k = rrf_k
        self.fusion_depth = fusion_depth

        self.tfidf = TfidfRetriever(chunks, exclude_references=exclude_references)
        self.semantic = SemanticRetriever(
            chunks,
            model=semantic_model,
            exclude_references=exclude_references,
        )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        depth = max(top_k, self.fusion_depth)
        tfidf_results = self.tfidf.search(query, top_k=depth)
        semantic_results = self.semantic.search(query, top_k=depth)

        fused: dict[tuple[int, int], dict] = {}

        self._add_results(
            fused,
            tfidf_results,
            source="tfidf",
        )
        self._add_results(
            fused,
            semantic_results,
            source="embedding",
        )

        ranked_results = sorted(
            fused.values(),
            key=lambda result: result["rrf_score"],
            reverse=True,
        )

        for result in ranked_results:
            # Keep the same public score field used by other retrievers.
            result["score"] = result["rrf_score"]

        return ranked_results[:top_k]

    def _add_results(
        self,
        fused: dict[tuple[int, int], dict],
        results: list[dict],
        source: str,
    ) -> None:
        for rank, result in enumerate(results, start=1):
            key = (
                result["page_number"],
                result["chunk_index"],
            )

            if key not in fused:
                fused[key] = result.copy()
                fused[key]["rrf_score"] = 0.0
                fused[key]["tfidf_rank"] = None
                fused[key]["embedding_rank"] = None
                fused[key]["tfidf_score"] = None
                fused[key]["embedding_score"] = None

            fused[key]["rrf_score"] += 1.0 / (self.rrf_k + rank)
            fused[key][f"{source}_rank"] = rank
            fused[key][f"{source}_score"] = result["score"]