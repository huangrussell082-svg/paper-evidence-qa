"""Select a compact evidence set that balances relevance and coverage."""

from __future__ import annotations

from numbers import Real
import re
from typing import Any

from src.context_builder import build_context


def word_count(sources: list[dict[str, Any]]) -> int:
    return sum(len(source["text"].split()) for source in sources)


def expand_same_page(
    base: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    *,
    max_extra_words: int = 600,
    max_context_words: int = 1200,
) -> list[dict[str, Any]]:
    """Keep Top 3 untouched and append whole, previously unselected chunks."""
    if not base:
        raise ValueError("Base evidence cannot be empty.")
    if max_extra_words < 0 or max_context_words < 1:
        raise ValueError("Word limits must be nonnegative and positive, respectively.")
    build_context(base)
    base_words = word_count(base)
    if base_words > max_context_words:
        raise ValueError("Base evidence exceeds max_context_words; refusing to truncate it.")

    lookup = {(chunk["page_number"], chunk["chunk_index"]): chunk for chunk in all_chunks}
    base_keys = set()
    page_rank: dict[int, int] = {}
    for rank, source in enumerate(base):
        key = (source["page_number"], source["chunk_index"])
        if key in base_keys or key not in lookup:
            raise ValueError(f"Missing or duplicate base chunk: {key}.")
        if source["text"] != lookup[key]["text"]:
            raise ValueError(f"Saved evidence does not match PDF chunk: {key}.")
        base_keys.add(key)
        page_rank.setdefault(source["page_number"], rank)

    candidates = [
        chunk for chunk in all_chunks
        if chunk["page_number"] in page_rank
        and (chunk["page_number"], chunk["chunk_index"]) not in base_keys
    ]
    candidates.sort(key=lambda chunk: (page_rank[chunk["page_number"]], chunk["chunk_index"]))
    result = [source.copy() for source in base]
    extra_words = 0
    for chunk in candidates:
        count = len(chunk["text"].split())
        if count and extra_words + count <= max_extra_words and base_words + extra_words + count <= max_context_words:
            result.append(chunk.copy())
            extra_words += count
    return result


def select_diverse_evidence(
    reranked_results: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Keep the best reranker result, then fill by RRF with page diversity.

    The first result preserves the CrossEncoder's strongest relevance signal.
    Remaining positions prefer high-RRF candidates from pages not yet selected.
    If there are too few distinct pages, skipped same-page candidates are used
    as a deterministic fallback.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not reranked_results:
        return []

    indexed_results: list[tuple[int, dict[str, Any]]] = []
    for index, result in enumerate(reranked_results):
        page_number = result.get("page_number")
        rrf_score = result.get("rrf_score")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
        ):
            raise ValueError(
                "Every candidate must contain a positive integer page_number."
            )
        if isinstance(rrf_score, bool) or not isinstance(rrf_score, Real):
            raise ValueError(
                "Every candidate must contain a numeric rrf_score."
            )
        indexed_results.append((index, result))

    limit = min(top_k, len(indexed_results))
    selected = [indexed_results[0]]
    selected_indices = {indexed_results[0][0]}
    selected_pages = {int(indexed_results[0][1]["page_number"])}

    rrf_order = sorted(
        indexed_results,
        key=lambda item: (-float(item[1]["rrf_score"]), item[0]),
    )

    for index, result in rrf_order:
        if len(selected) == limit:
            break
        page_number = int(result["page_number"])
        if index in selected_indices or page_number in selected_pages:
            continue
        selected.append((index, result))
        selected_indices.add(index)
        selected_pages.add(page_number)

    for index, result in rrf_order:
        if len(selected) == limit:
            break
        if index in selected_indices:
            continue
        selected.append((index, result))
        selected_indices.add(index)

    return [result.copy() for _, result in selected]


def expand_relevant_same_page(
    query: str,
    base: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    reranker: Any,
    *,
    max_extra_words: int = 600,
    max_context_words: int = 1200,
) -> list[dict[str, Any]]:
    """Preserve Top 3 and rank same-page supplements by the actual question.

    No reference answers or gold pages are accepted. Whole supplements compete
    for the same word budget; original evidence is never reranked or removed.
    """
    return _expand_ranked_pages(
        query, base, all_chunks, reranker, page_radius=0,
        max_extra_words=max_extra_words, max_context_words=max_context_words,
    )


def expand_relevant_adjacent_pages(
    query: str,
    base: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    reranker: Any,
    *,
    max_extra_words: int = 600,
    max_context_words: int = 1200,
) -> list[dict[str, Any]]:
    """Experimental: rank supplements from hit pages and physical neighbours.

    The radius is exactly one physical page in either direction. Missing pages
    are not bridged (e.g. a removed bibliography); gold annotations are never
    supplied. This policy is not the application's default or --expand-evidence.
    """
    return _expand_ranked_pages(
        query, base, all_chunks, reranker, page_radius=1,
        max_extra_words=max_extra_words, max_context_words=max_context_words,
    )


def _expand_ranked_pages(
    query: str, base: list[dict[str, Any]], all_chunks: list[dict[str, Any]],
    reranker: Any, *, page_radius: int, max_extra_words: int, max_context_words: int,
) -> list[dict[str, Any]]:
    if not query.strip():
        raise ValueError("Query cannot be empty.")
    if max_extra_words < 0:
        raise ValueError("max_extra_words must be nonnegative.")
    result = expand_same_page(
        base, all_chunks, max_extra_words=0, max_context_words=max_context_words,
    )
    if max_extra_words == 0:
        return result
    selected = {(s["page_number"], s["chunk_index"]) for s in base}
    pages = {s["page_number"] + offset for s in base
             for offset in range(-page_radius, page_radius + 1)}
    candidates = [
        c for c in all_chunks
        if c["page_number"] in pages
        and (c["page_number"], c["chunk_index"]) not in selected
    ]
    if not candidates:
        return result
    ranked = reranker.rerank(query, candidates)
    expected = {(c["page_number"], c["chunk_index"]): c["text"] for c in candidates}
    keys = [(c["page_number"], c["chunk_index"]) for c in ranked]
    if len(keys) != len(expected) or set(keys) != set(expected):
        raise ValueError("Supplement reranking changed the candidate set.")
    if any(c["text"] != expected[(c["page_number"], c["chunk_index"])] for c in ranked):
        raise ValueError("Supplement reranking changed source text.")
    base_words, extra_words = word_count(base), 0
    for chunk in ranked:
        count = len(chunk["text"].split())
        if count and extra_words + count <= max_extra_words and base_words + extra_words + count <= max_context_words:
            result.append(chunk.copy())
            extra_words += count
    return result


def expand_continuation_evidence(
    query: str,
    base: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    reranker: Any,
    *,
    max_extra_words: int = 600,
    max_context_words: int = 1200,
) -> list[dict[str, Any]]:
    """Experimental: restore a cut-off passage before ranking supplements.

    For the first unfinished Top-3 anchor, append up to two following chunks,
    using at most 400 extra words. Already-selected chunks count toward the
    two-step window. Then rank remaining chunks on original hit pages +/-1.
    Sentence-end punctuation is a heuristic; PDF footers can obscure it.
    """
    if not query.strip() or max_extra_words < 0:
        raise ValueError("A query and nonnegative extra-word budget are required.")
    result = expand_same_page(base, all_chunks, max_extra_words=0,
                              max_context_words=max_context_words)
    if max_extra_words == 0:
        return result
    ordered = sorted(all_chunks, key=lambda c: (c["page_number"], c["chunk_index"]))
    positions = {(c["page_number"], c["chunk_index"]): i for i, c in enumerate(ordered)}
    selected = {(s["page_number"], s["chunk_index"]) for s in base}
    continuation_words = 0
    for anchor in base:
        # Closing brackets/quotes after sentence punctuation do not make it cut off.
        tail = anchor["text"].strip().rstrip(')]}\"\'’”')
        if tail.endswith((".", "?", "!")):
            continue
        start = positions[(anchor["page_number"], anchor["chunk_index"])] + 1
        appended = False
        previous = anchor
        for chunk in ordered[start:start + 2]:
            page_delta = chunk["page_number"] - previous["page_number"]
            if page_delta not in (0, 1) or chunk["page_number"] > anchor["page_number"] + 1:
                break
            if page_delta == 0 and chunk["chunk_index"] != previous["chunk_index"] + 1:
                break
            if page_delta == 1 and chunk["chunk_index"] != 1:
                break
            previous = chunk
            key = (chunk["page_number"], chunk["chunk_index"])
            if key in selected:
                continue
            count = len(chunk["text"].split())
            if (count and continuation_words + count <= min(400, max_extra_words)
                    and word_count(result) + count <= max_context_words):
                result.append(chunk.copy())
                selected.add(key)
                continuation_words += count
                appended = True
        if appended:
            break
    # Keep eligibility tied to ORIGINAL hit pages; appended pages cannot expand it again.
    eligible_pages = {s["page_number"] + offset for s in base for offset in (-1, 0, 1)}
    eligible = [c for c in all_chunks if c["page_number"] in eligible_pages]
    return _expand_ranked_pages(query, result, eligible, reranker, page_radius=1,
        max_extra_words=max_extra_words-continuation_words, max_context_words=max_context_words)
