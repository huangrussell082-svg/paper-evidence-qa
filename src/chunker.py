from src.document_sections import exclude_bibliography


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[dict]:
    """Split each PDF page into overlapping word-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []

    for page in exclude_bibliography(pages):
        words = page["text"].split()
        start = 0
        chunk_index = 1

        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])

            chunks.append(
                {
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                }
            )

            if end == len(words):
                break

            start = end - overlap
            chunk_index += 1

    return chunks
