"""Build citation-ready context from retrieved passages."""

from __future__ import annotations


REQUIRED_RESULT_FIELDS = (
    "page_number",
    "chunk_index",
    "text",
)


def build_context(results: list[dict]) -> str:
    """Format passages without exposing IDs that resemble page citations."""
    if not results:
        raise ValueError("Cannot build context with no results.")

    blocks = []

    for source_number, result in enumerate(results, start=1):
        missing_fields = [
            field
            for field in REQUIRED_RESULT_FIELDS
            if field not in result
        ]
        if missing_fields:
            missing = ", ".join(missing_fields)
            raise ValueError(
                f"Result {source_number} is missing fields: {missing}"
            )

        text = result["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Result {source_number} has no usable text."
            )

        # PDF extraction often introduces repeated spaces and line breaks.
        clean_text = " ".join(text.split())

        blocks.append(
            f'<passage physical_page="{result["page_number"]}">\n'
            f"{clean_text}\n"
            "</passage>"
        )

    return "\n\n".join(blocks)
