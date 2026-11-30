import unittest
from types import SimpleNamespace

from src.generator import OllamaGenerator


class FakeClient:
    """Record generation calls without contacting Ollama."""

    def __init__(self, response_text: str = "Grounded answer."):
        self.response_text = response_text
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(response=self.response_text)


class OllamaGeneratorTests(unittest.TestCase):
    def make_results(self) -> list[dict]:
        return [
            {
                "page_number": 19,
                "chunk_index": 1,
                "text": "Majority voting was used.",
            },
            {
                "page_number": 20,
                "chunk_index": 1,
                "text": "Samples without a majority were removed.",
            },
        ]

    def test_builds_prompt_and_calls_ollama(self):
        client = FakeClient("  Majority voting was used [Page 19].  ")
        generator = OllamaGenerator(
            model="test-model",
            num_ctx=2048,
            temperature=0.1,
            client=client,
        )

        answer = generator.generate(
            "How were disagreements resolved?",
            self.make_results(),
        )

        self.assertEqual(
            answer,
            "Majority voting was used [Page 19].",
        )
        self.assertEqual(len(client.calls), 1)

        call = client.calls[0]
        self.assertEqual(call["model"], "test-model")
        self.assertFalse(call["think"])
        self.assertFalse(call["stream"])
        self.assertEqual(
            call["options"],
            {
                "num_ctx": 2048,
                "temperature": 0.1,
            },
        )
        self.assertIn(
            "Question:\nHow were disagreements resolved?",
            call["prompt"],
        )
        self.assertIn(
            '<passage physical_page="19">',
            call["prompt"],
        )
        self.assertNotIn("[Source", call["prompt"])

    def test_rejects_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "Model name"):
            OllamaGenerator(model="   ")

        with self.assertRaisesRegex(ValueError, "host"):
            OllamaGenerator(host="   ")

        with self.assertRaisesRegex(ValueError, "Context length"):
            OllamaGenerator(num_ctx=0)

        with self.assertRaisesRegex(ValueError, "Temperature"):
            OllamaGenerator(temperature=-0.1)

    def test_rejects_empty_model_answer(self):
        for response_text in ("", "   "):
            with self.subTest(response_text=response_text):
                generator = OllamaGenerator(
                    client=FakeClient(response_text),
                )

                with self.assertRaisesRegex(
                    RuntimeError,
                    "empty answer",
                ):
                    generator.generate(
                        "Valid question",
                        self.make_results(),
                    )


    def test_obviously_oversized_questions_never_reach_the_model(self):
        for question in ("method " * 8000, "x" * 3000, "\u5b57" * 1000):
            with self.subTest(question_length=len(question)):
                client = FakeClient()
                with self.assertRaisesRegex(ValueError, "Question is too long"):
                    OllamaGenerator(client=client).generate(question, self.make_results())
                self.assertEqual(client.calls, [])

    def test_whole_prompt_size_is_checked_including_evidence(self):
        for text in ("evidence " * 3000, "x" * 20000):
            with self.subTest(evidence_length=len(text)):
                client = FakeClient()
                results = [{"page_number": 1, "chunk_index": 1, "text": text}]
                with self.assertRaisesRegex(ValueError, "Prompt is too large"):
                    OllamaGenerator(client=client).generate("Explain the method?", results)
                self.assertEqual(client.calls, [])

    def test_size_guard_preserves_bounded_expansion_but_respects_smaller_context(self):
        results = [{"page_number": 1, "chunk_index": i,
                    "text": " ".join(["retrieval"] * 200)} for i in range(6)]
        client = FakeClient("Supported [Page 1].")
        answer = OllamaGenerator(client=client).generate("Explain the method?", results)
        self.assertEqual(answer, "Supported [Page 1].")
        self.assertEqual(len(client.calls), 1)
        with self.assertRaisesRegex(ValueError, "Prompt is too large"):
            OllamaGenerator(client=client, num_ctx=2048).generate("Explain the method?", results)
        self.assertEqual(len(client.calls), 1)

if __name__ == "__main__":
    unittest.main()
