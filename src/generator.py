"""Generate grounded answers with a local Ollama model."""

from __future__ import annotations

from typing import Any
from math import isfinite

from httpx import TimeoutException, TransportError

from ollama import Client

from src.prompt_builder import build_answer_prompt, INSUFFICIENT_EVIDENCE_MESSAGE
from src.answer_checks import check_percentile_evidence


DEFAULT_GENERATION_MODEL_NAME = "qwen3.5:4b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_TEMPERATURE = 0.0
DEFAULT_REQUEST_TIMEOUT = 300.0
MAX_QUESTION_WORDS = 200
MAX_QUESTION_UTF8_BYTES = 2000


def validate_question_size(query: str) -> None:
    """Reject obvious oversized input before retrieval or generation."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")
    if (len(query.split()) > MAX_QUESTION_WORDS
            or len(query.encode("utf-8")) > MAX_QUESTION_UTF8_BYTES):
        raise ValueError(
            "Question is too long. Use at most 200 words and 2,000 UTF-8 bytes; "
            "split it into shorter questions."
        )


def validate_prompt_size(query: str, prompt: str, *, num_ctx: int = DEFAULT_CONTEXT_LENGTH) -> dict:
    """Apply approximate size limits without modifying the supplied prompt.

    Two tokens per word / four UTF-8 bytes per token are size heuristics,
    not tokenizer bounds. Leave a nominal response margin but never claim
    this proves the absence of truncation or limits the generated answer.
    """
    validate_question_size(query)
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
        raise ValueError("Context length must be a positive integer.")
    reserve = min(512, num_ctx // 4)
    available = num_ctx - reserve
    words, utf8_bytes = len(prompt.split()), len(prompt.encode("utf-8"))
    if words > available // 2 or utf8_bytes > available * 4:
        raise ValueError(
            "Prompt is too large for the configured input-size guard. "
            "Shorten the question or reduce the evidence. "
            "This approximate guard does not count model tokens."
        )
    return {
        "rule": "heuristic_input_size_v1", "token_count_verified": False,
        "prompt_words": words, "prompt_utf8_bytes": utf8_bytes,
        "max_prompt_words": available // 2, "max_prompt_utf8_bytes": available * 4,
        "nominal_response_margin": reserve,
    }


class OllamaGenerator:
    """Generate evidence-grounded answers through a local Ollama server."""

    def __init__(
        self,
        model: str = DEFAULT_GENERATION_MODEL_NAME,
        host: str = DEFAULT_OLLAMA_HOST,
        num_ctx: int = DEFAULT_CONTEXT_LENGTH,
        temperature: float = DEFAULT_TEMPERATURE,
        client: Any | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ):
        if not model.strip():
            raise ValueError("Model name cannot be empty.")
        if not host.strip():
            raise ValueError("Ollama host cannot be empty.")
        if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
            raise ValueError("Context length must be a positive integer.")
        if temperature < 0:
            raise ValueError("Temperature cannot be negative.")

        if (isinstance(request_timeout, bool) or not isinstance(request_timeout, (int, float))
                or not isfinite(request_timeout) or request_timeout <= 0):
            raise ValueError("Request timeout must be a finite positive number of seconds.")

        self.request_timeout = request_timeout
        self.model = model.strip()
        self.host = host.strip()
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.last_answer_source: str | None = None
        self.client = (
            client
            if client is not None
            else Client(host=self.host, timeout=self.request_timeout)
        )

    def generate(
        self,
        query: str,
        results: list[dict],
    ) -> str:
        """Generate a grounded answer from retrieved passages."""
        self.last_answer_source = None
        prompt = build_answer_prompt(query, results)
        validate_prompt_size(query, prompt, num_ctx=self.num_ctx)
        if check_percentile_evidence(query, results)["blocked"]:
            self.last_answer_source = "evidence_guard"
            return INSUFFICIENT_EVIDENCE_MESSAGE
        self.last_answer_source = "ollama"

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                think=False,
                stream=False,
                options={
                    "num_ctx": self.num_ctx,
                    "temperature": self.temperature,
                },
            )
        except TimeoutException as error:
            raise RuntimeError(
                "The local answer service timed out. Please try this question again."
            ) from error
        except TransportError as error:
            raise RuntimeError(
                "The connection to the local answer service was interrupted. "
                "Please try this question again."
            ) from error

        answer = response.response
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Ollama returned an empty answer.")

        return answer.strip()