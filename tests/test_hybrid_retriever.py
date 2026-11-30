import unittest

import numpy as np

from src.chunker import chunk_pages
from src.hybrid_retriever import HybridRetriever


class StubRetriever:
    """Return fixed results so RRF tests are deterministic."""

    def __init__(self, results: list[dict]) -> None:
        self.results = results

    def search(self, _query: str, top_k: int = 3) -> list[dict]:
        return [
            result.copy()
            for result in self.results[:top_k]
        ]


def make_result(
    page_number: int,
    chunk_index: int,
    text: str,
    score: float,
) -> dict:
    return {
        "page_number": page_number,
        "chunk_index": chunk_index,
        "text": text,
        "score": score,
    }


class HybridRetrieverTests(unittest.TestCase):
    def make_retriever(self) -> HybridRetriever:
        chunk_a = make_result(1, 1, "chunk A", 100.0)
        chunk_b = make_result(2, 1, "chunk B", 0.2)
        chunk_c = make_result(3, 1, "chunk C", 0.1)

        # TF-IDF ranks: A, B, C
        tfidf_results = [
            chunk_a,
            chunk_b,
            chunk_c,
        ]

        # Embedding ranks: B, C, A
        embedding_results = [
            chunk_b,
            chunk_c,
            chunk_a,
        ]

        # Bypass the expensive real indexes. This test targets only
        # the RRF fusion logic.
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.rrf_k = 1
        retriever.fusion_depth = 3
        retriever.tfidf = StubRetriever(tfidf_results)
        retriever.semantic = StubRetriever(embedding_results)

        return retriever

    def test_combines_rankings_and_records_provenance(self):
        retriever = self.make_retriever()

        results = retriever.search("test query", top_k=3)

        # Chunk B: TF-IDF rank 2 and embedding rank 1.
        # RRF = 1 / (1 + 2) + 1 / (1 + 1)
        self.assertEqual(results[0]["page_number"], 2)
        self.assertEqual(results[0]["tfidf_rank"], 2)
        self.assertEqual(results[0]["embedding_rank"], 1)
        self.assertAlmostEqual(
            results[0]["rrf_score"],
            1 / 3 + 1 / 2,
        )
        self.assertEqual(
            results[0]["score"],
            results[0]["rrf_score"],
        )

    def test_uses_rank_instead_of_raw_similarity_scale(self):
        retriever = self.make_retriever()

        results = retriever.search("test query", top_k=3)

        # Chunk A has a deliberately huge TF-IDF score of 100,
        # but RRF uses its ranks (1 and 3), not that raw score.
        self.assertEqual(
            [result["page_number"] for result in results],
            [2, 1, 3],
        )

    def test_rejects_invalid_search_arguments(self):
        retriever = self.make_retriever()

        with self.assertRaisesRegex(ValueError, "empty"):
            retriever.search("   ")

        with self.assertRaisesRegex(ValueError, "at least 1"):
            retriever.search("test query", top_k=0)

    def test_indexes_body_and_appendix_after_page_level_reference_filter(self):
        chunks = chunk_pages([
            {"page_number": 1, "text": "References to prior work motivate the experiment."},
            {"page_number": 2, "text": "References\nA bibliographic citation."},
            {"page_number": 3, "text": "Appendix A: Experiment details\nThe split is by topic."},
        ])

        class Encoder:
            def encode_document(self, texts, **_kwargs):
                return np.eye(len(texts))

            def encode_query(self, texts, **_kwargs):
                return np.array([[0.0, 1.0]])

        retriever = HybridRetriever(chunks, semantic_model=Encoder(), exclude_references=False)
        results = retriever.search("split by topic", top_k=2)

        self.assertEqual([result["page_number"] for result in results], [3, 1])
        self.assertTrue(all(result["tfidf_rank"] and result["embedding_rank"] for result in results))

    def test_rejects_invalid_fusion_settings(self):
        chunks = [
            {
                "page_number": 1,
                "chunk_index": 1,
                "text": "test chunk",
            }
        ]

        with self.assertRaisesRegex(ValueError, "rrf_k"):
            HybridRetriever(chunks, rrf_k=0)

        with self.assertRaisesRegex(ValueError, "fusion_depth"):
            HybridRetriever(chunks, fusion_depth=0)


if __name__ == "__main__":
    unittest.main()