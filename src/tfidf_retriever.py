"""TF-IDF retrieval baseline for research-paper chunks."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

REFERENCE_HEADING = re.compile(
    r"^\s*(?:\d+\s+)?references\b",
    re.IGNORECASE,
)


class TfidfRetriever:
    """Rank text chunks using lexical TF-IDF cosine similarity."""

    def __init__(
        self,
        chunks: list[dict],
        exclude_references: bool = True,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a retriever with no chunks.")

        self.chunks = (
            self._content_chunks(chunks)
            if exclude_references
            else list(chunks)
        )
        if not self.chunks:
            raise ValueError(
                "No searchable chunks remain after filtering references."
            )

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.chunk_vectors = self.vectorizer.fit_transform(
            chunk["text"] for chunk in self.chunks
        )

    @staticmethod
    def _content_chunks(chunks: list[dict]) -> list[dict]:
        for index, chunk in enumerate(chunks):
            if REFERENCE_HEADING.match(chunk["text"]):
                return list(chunks[:index])
        return list(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_vector = self.vectorizer.transform([query])

        # TfidfVectorizer normalizes vectors by default, so this dot
        # product is cosine similarity.
        scores = (self.chunk_vectors @ query_vector.T).toarray().ravel()
        top_indices = np.argsort(scores)[::-1][
            : min(top_k, len(self.chunks))
        ]

        results = []
        for index in top_indices:
            result = self.chunks[int(index)].copy()
            result["score"] = float(scores[index])
            results.append(result)

        return results