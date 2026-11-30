import argparse
from pathlib import Path
import sys

from ollama import ResponseError
from pypdf.errors import PdfReadError, FileNotDecryptedError, DependencyError

from src.answer_checks import citation_format_details, extract_cited_pages, has_refusal_after_text
from src.chunker import chunk_pages
from src.evidence_selector import expand_same_page, word_count
from src.generator import (
    DEFAULT_GENERATION_MODEL_NAME,
    OllamaGenerator,
    validate_question_size,
)
from src.hybrid_retriever import HybridRetriever
from src.pdf_fractions import restore_fraction_notation
from src.pdf_reader import extract_pages
from src.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE
from src.retriever import DEFAULT_MODEL_NAME
from src.reranker import (
    DEFAULT_RERANKER_MODEL_NAME,
    RerankingRetriever,
)


ANSWER_TOP_K = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ask evidence-grounded questions about a research paper "
            "using local Hybrid RAG."
        )
    )
    parser.add_argument(
        "--pdf",
        required=True,
        type=Path,
        help="Path to the research paper PDF.",
    )
    parser.add_argument(
        "--expand-evidence",
        action="store_true",
        help="Add extra passages from the pages already selected by the reranker.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # PDF text can contain symbols unavailable in the Windows GBK console.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = parse_args(argv)
    pdf_path = args.pdf.expanduser().resolve()

    if not pdf_path.is_file():
        print(f"PDF not found: {pdf_path}")
        return 1

    if pdf_path.suffix.lower() != ".pdf":
        print(f"Input file must be a PDF: {pdf_path}")
        return 1

    if args.expand_evidence:
        print("Evidence mode = Top 3 + same-page expansion")
    else:
        print("Evidence mode = Top 3 (default)")
        print("Enable same-page expansion by adding --expand-evidence at startup.")

    try:
        pages = extract_pages(pdf_path, include_fractions=True)
        chunks = chunk_pages(pages)
        fractions_by_page = {page["page_number"]: page["fractions"] for page in pages if "fractions" in page}
    except FileNotDecryptedError:
        print("PDF is encrypted or requires a password; provide an unlocked copy.")
        return 1
    except (PdfReadError, DependencyError, OSError, ValueError) as error:
        print(f"Could not read PDF: {error}")
        return 1

    if not chunks:
        print(
            "No extractable text was found. "
            "The PDF may be scanned and require OCR."
        )
        return 1

    print(f"Successfully read: {pdf_path.name}")
    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")

    try:
        print(
            f"\nLoading {DEFAULT_MODEL_NAME} "
            "and building the hybrid retrieval indexes..."
        )
        retriever = HybridRetriever(chunks, exclude_references=False)

        print(f"Loading reranker {DEFAULT_RERANKER_MODEL_NAME}...")
        reranker = RerankingRetriever(retriever)

        print(
            f"Preparing local answer model "
            f"{DEFAULT_GENERATION_MODEL_NAME}..."
        )
        generator = OllamaGenerator()

    except (OSError, RuntimeError, ValueError) as error:
        print(f"Could not prepare local models: {error}")
        return 1

    print(
        f"Indexed {len(retriever.semantic.chunks)} content chunks "
        f"with TF-IDF + embedding "
        f"(RRF k={retriever.rrf_k}, depth={retriever.fusion_depth})."
    )
    print("Press Enter to quit.")

    try:
        while True:
            query = input("\nAsk a question about the paper: ").strip()
            if not query:
                break

            try:
                validate_question_size(query)
            except ValueError as error:
                print(f"Question rejected: {error}")
                continue

            try:
                results = reranker.search(
                    query,
                    top_k=ANSWER_TOP_K,
                )
            except (OSError, RuntimeError, ValueError) as error:
                print(f"Retrieval failed: {error}")
                continue

            print("\n--- Most relevant passages ---")
            for rank, result in enumerate(results, start=1):
                tfidf_source = (
                    f"rank {result['tfidf_rank']} "
                    f"(score {result['tfidf_score']:.3f})"
                    if result["tfidf_rank"] is not None
                    else f"outside top {retriever.fusion_depth}"
                )
                embedding_source = (
                    f"rank {result['embedding_rank']} "
                    f"(score {result['embedding_score']:.3f})"
                    if result["embedding_rank"] is not None
                    else f"outside top {retriever.fusion_depth}"
                )

                print(
                    f"\n[{rank}] Page {result['page_number']} "
                    f"| Reranker score: {result['rerank_score']:.3f} "
                    f"| RRF score: {result['rrf_score']:.5f}"
                )
                print(
                    f"Sources: TF-IDF {tfidf_source} "
                    f"| embedding {embedding_source}"
                )
                print(result["text"][:600])

            try:
                evidence = results
                if args.expand_evidence:
                    evidence = expand_same_page(results, chunks)
                    extra = evidence[len(results):]
                    print(f"\nSame-page expansion added {len(extra)} passage(s).")
                    for passage in extra:
                        print(f"\n[Supplement] Page {passage['page_number']}")
                        print(passage["text"][:600])

                evidence = restore_fraction_notation(evidence, fractions_by_page)
                evidence_pages = sorted({source["page_number"] for source in evidence})
                print(
                    f"\nSelected evidence = {len(evidence)} passages, "
                    f"{word_count(evidence)} words, pages {evidence_pages}.",
                    flush=True,
                )
                answer = generator.generate(query, evidence)
            except (
                ConnectionError,
                ResponseError,
                RuntimeError,
                ValueError,
            ) as error:
                print(f"Generation failed: {error}")
                continue

            answer_source = generator.model
            if generator.last_answer_source == "evidence_guard":
                answer_source = "local evidence rule"
            print(f"\n--- Answer ({answer_source}) ---")
            print(answer)
            if has_refusal_after_text(answer):
                print(
                    "Answer warning: the model included other text before its insufficient-evidence response. "
                    "Check the claims against the PDF.",
                    file=sys.stderr,
                )
            cited_pages = set(extract_cited_pages(answer))
            outside_pages = sorted(cited_pages - set(evidence_pages))
            if outside_pages:
                print(
                    f"Citation warning: pages {outside_pages} are outside the supplied "
                    "evidence. Check the cited claims against the PDF.",
                    file=sys.stderr,
                )
            if answer.strip() != INSUFFICIENT_EVIDENCE_MESSAGE:
                if not cited_pages:
                    print(
                        "Citation warning: the answer has no physical page reference. "
                        "Check the claims against the PDF.",
                        file=sys.stderr,
                    )
                elif not citation_format_details(answer)[0]:
                    print(
                        "Citation format warning: use exactly [Page N] for each reference. "
                        "Check the claims against the PDF.",
                        file=sys.stderr,
                    )
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
