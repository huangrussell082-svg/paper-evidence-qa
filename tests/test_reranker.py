import unittest

from src.reranker import RerankingRetriever


class StubRetriever:
    """Return fixed candidates without building real indexes."""

    def __init__(self, results: list[dict]) -> None:
        self.results = results
        self.last_query = None
        self.last_top_k = None

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        self.last_query = query
        self.last_top_k = top_k
        return [
            result.copy()
            for result in self.results[:top_k]
        ]


class StubCrossEncoder:
    """Return fixed scores without loading a real model."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.last_pairs = None
        self.show_progress_bar = None

    def predict(
        self,
        pairs: list[tuple[str, str]],
        show_progress_bar: bool = True,
    ) -> list[float]:
        self.last_pairs = pairs
        self.show_progress_bar = show_progress_bar
        return self.scores[:len(pairs)]


def make_result(
    page_number: int,
    text: str,
    rrf_score: float,
) -> dict:
    return {
        "page_number": page_number,
        "chunk_index": 1,
        "text": text,
        "score": rrf_score,
        "rrf_score": rrf_score,
        "tfidf_rank": page_number,
        "embedding_rank": page_number,
    }


class RerankingRetrieverTests(unittest.TestCase):
    def test_reranks_candidates_and_preserves_provenance(self):
        candidates = [
            make_result(1, "passage A", 0.60),
            make_result(2, "passage B", 0.50),
            make_result(3, "passage C", 0.45),
        ]
        retriever = StubRetriever(candidates)
        model = StubCrossEncoder([0.1, 0.9, 0.5])
        reranker = RerankingRetriever(
            retriever,
            model=model,
            candidate_k=10,
        )

        results = reranker.search("test question", top_k=2)

        self.assertEqual(
            [result["page_number"] for result in results],
            [2, 3],
        )
        self.assertEqual(results[0]["rerank_score"], 0.9)
        self.assertEqual(results[0]["rrf_score"], 0.50)
        self.assertEqual(results[0]["tfidf_rank"], 2)
        self.assertNotIn("rerank_score", candidates[1])

    def test_requests_candidate_pool_and_builds_query_pairs(self):
        candidates = [
            make_result(1, "passage A", 0.60),
            make_result(2, "passage B", 0.50),
        ]
        retriever = StubRetriever(candidates)
        model = StubCrossEncoder([0.2, 0.8])
        reranker = RerankingRetriever(
            retriever,
            model=model,
            candidate_k=10,
        )

        reranker.search("test question", top_k=1)

        self.assertEqual(retriever.last_query, "test question")
        self.assertEqual(retriever.last_top_k, 10)
        self.assertEqual(
            model.last_pairs,
            [
                ("test question", "passage A"),
                ("test question", "passage B"),
            ],
        )
        self.assertFalse(model.show_progress_bar)

    def test_rejects_invalid_arguments(self):
        retriever = StubRetriever([])
        model = StubCrossEncoder([])

        with self.assertRaisesRegex(ValueError, "candidate_k"):
            RerankingRetriever(
                retriever,
                model=model,
                candidate_k=0,
            )

        reranker = RerankingRetriever(
            retriever,
            model=model,
        )

        with self.assertRaisesRegex(ValueError, "empty"):
            reranker.search("   ")

        with self.assertRaisesRegex(ValueError, "at least 1"):
            reranker.search("test question", top_k=0)


    def test_reranks_an_explicit_pool_without_retrieving_again(self):
        retriever = StubRetriever([])
        model = StubCrossEncoder([0.3, 0.9])
        ranker = RerankingRetriever(retriever, model=model)
        result = ranker.rerank("method", [make_result(1, "one", 0.5), make_result(2, "two", 0.4)])
        self.assertIsNone(retriever.last_query)
        self.assertEqual([r["page_number"] for r in result], [2, 1])

    def test_invalid_score_count_and_nonfinite_scores_are_rejected(self):
        candidates = [make_result(1, "one", 0.5), make_result(2, "two", 0.4)]
        for scores in [[0.5], [0.5, float("nan")], [0.5, float("inf")]]:
            with self.subTest(scores=scores):
                ranker = RerankingRetriever(StubRetriever([]), model=StubCrossEncoder(scores))
                with self.assertRaisesRegex(ValueError, "finite score"):
                    ranker.rerank("query", candidates)

    def test_empty_explicit_pool_does_not_call_the_model(self):
        model = StubCrossEncoder([])
        ranker = RerankingRetriever(StubRetriever([]), model=model)
        self.assertEqual(ranker.rerank("query", []), [])
        self.assertIsNone(model.last_pairs)


if __name__ == "__main__":
    unittest.main()