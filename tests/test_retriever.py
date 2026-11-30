import numpy as np
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from src.retriever import DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, SemanticRetriever, load_embedding_model


class FakeEmbeddingModel:
    """A deterministic encoder so unit tests never download a model."""

    vectors = {
        "cats chase mice": [1.0, 0.0],
        "dogs enjoy walks": [0.0, 1.0],
        "30 References paper citations": [1.0, 0.0],
        "feline question": [1.0, 0.0],
    }

    def encode_document(self, texts, **_kwargs):
        return np.array([self.vectors[text] for text in texts])

    def encode_query(self, texts, **_kwargs):
        return np.array([self.vectors[text] for text in texts])


class SemanticRetrieverTests(unittest.TestCase):
    def test_default_uses_pinned_revision_even_on_download_fallback(self):
        model = FakeEmbeddingModel()
        factory = Mock(side_effect=[OSError("not cached"), model])
        with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            self.assertIs(load_embedding_model(), model)

        self.assertEqual(factory.call_args_list, [
            call(DEFAULT_MODEL_NAME, revision=DEFAULT_MODEL_REVISION, local_files_only=True),
            call(DEFAULT_MODEL_NAME, revision=DEFAULT_MODEL_REVISION),
        ])

    def test_offline_default_reports_cache_miss_without_retrying_online(self):
        factory = Mock(side_effect=OSError("not cached"))
        with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            with self.assertRaisesRegex(OSError, "not cached"):
                load_embedding_model(local_files_only=True)

        factory.assert_called_once_with(
            DEFAULT_MODEL_NAME, revision=DEFAULT_MODEL_REVISION, local_files_only=True,
        )

    def test_returns_ranked_chunk_copies(self):
        chunks = [
            {"page_number": 1, "chunk_index": 1, "text": "cats chase mice"},
            {"page_number": 2, "chunk_index": 1, "text": "dogs enjoy walks"},
        ]
        retriever = SemanticRetriever(chunks, model=FakeEmbeddingModel())

        results = retriever.search("feline question", top_k=2)

        self.assertEqual([result["page_number"] for result in results], [1, 2])
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertNotIn("score", chunks[0])

    def test_rejects_invalid_search_arguments(self):
        retriever = SemanticRetriever(
            [{"page_number": 1, "chunk_index": 1, "text": "cats chase mice"}],
            model=FakeEmbeddingModel(),
        )

        with self.assertRaisesRegex(ValueError, "empty"):
            retriever.search("   ")
        with self.assertRaisesRegex(ValueError, "at least 1"):
            retriever.search("feline question", top_k=0)

    def test_excludes_reference_section_by_default(self):
        chunks = [
            {"page_number": 1, "chunk_index": 1, "text": "cats chase mice"},
            {
                "page_number": 30,
                "chunk_index": 1,
                "text": "30 References paper citations",
            },
        ]

        retriever = SemanticRetriever(chunks, model=FakeEmbeddingModel())

        self.assertEqual(len(retriever.chunks), 1)
        self.assertEqual(retriever.search("feline question")[0]["page_number"], 1)


if __name__ == "__main__":
    unittest.main()
