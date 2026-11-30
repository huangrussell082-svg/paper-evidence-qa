"""Freeze and compare adjacent-page supplementation against saved Top 3.

Reuses the previously pinned questions and retrieval results. Preparation is
strictly offline, and no model/service installation or startup is performed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from compare_cross_document_evidence import digest, local_runtime, write_new
from compare_evidence_policies import ROOT, fingerprints, generate, load_case, model_input
from compare_same_page_expansion import passage_coverage
from src.chunker import chunk_pages
from src.evidence_selector import expand_same_page, expand_relevant_adjacent_pages, expand_continuation_evidence, word_count
from src.pdf_reader import extract_pages
from src.page_continuations import extract_page_continuations, supplement_with_continuation

MODES = ("top3", "page_order", "adjacent_ranked")


def prepare(baseline_path: Path, spec_path: Path, output: Path, *, policy="adjacent") -> None:
    if output.exists():
        raise FileExistsError(output)
    if policy not in ("adjacent", "continuation", "boundary"):
        raise ValueError("Unknown evidence policy.")
    candidate_mode = f"{policy}_ranked"
    candidate_selector = expand_relevant_adjacent_pages if policy == "adjacent" else expand_continuation_evidence
    modes = ("top3", "page_order", candidate_mode)
    previous = json.loads(baseline_path.read_text(encoding="utf-8"))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if digest(spec_path.read_bytes()) != previous["spec_sha256"]:
        raise ValueError("Pinned paper/case specification changed.")
    for name, expected in previous["source_sha256"].items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"Pinned PDF/cases changed: {name}")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from sentence_transformers import CrossEncoder
    from src.reranker import RerankingRetriever, DEFAULT_RERANKER_MODEL_NAME
    frozen = fingerprints()
    # Only rerank a supplied candidate pool. No embedding index or new retrieval.
    ranker = RerankingRetriever(None, model=CrossEncoder(DEFAULT_RERANKER_MODEL_NAME, local_files_only=True))
    records, boundaries = [], {}
    for paper in spec["papers"]:
        pdf_path = ROOT / paper["pdf"]
        chunks = chunk_pages(extract_pages(pdf_path))
        bridges = extract_page_continuations(pdf_path) if policy == "boundary" else []
        if policy == "boundary":
            boundaries[paper["paper_id"]] = bridges
        rows = [r for r in previous["records"] if r["paper"] == paper["paper_id"]]
        for row in rows:
            question = row["case"]["question"]
            base = row["inputs"]["top3"]["sources"]
            # This also verifies saved chunk identity against the current PDF.
            variants = {"top3": model_input(question, expand_same_page(base, chunks, max_extra_words=0), "top3")}
            started = perf_counter()
            same_page = expand_same_page(base, chunks)
            same_page_seconds = perf_counter() - started
            variants["page_order"] = model_input(question, same_page, "page_order", same_page_seconds)
            started = perf_counter()
            if policy == "boundary":
                selected = supplement_with_continuation(question, same_page, bridges, ranker)
            else:
                selected = candidate_selector(question, base, chunks, ranker)
            candidate_seconds = perf_counter() - started
            if policy == "boundary":
                candidate_seconds += same_page_seconds
            variants[candidate_mode] = model_input(question, selected, candidate_mode, candidate_seconds)
            if selected[:3] != base or word_count(selected) > 1200 or word_count(selected[3:]) > 600:
                raise ValueError("Original evidence or word limits changed.")
            for mode in ("top3", "page_order"):
                if variants[mode]["prompt_sha256"] != row["inputs"][mode]["prompt_sha256"]:
                    raise ValueError("Baseline prompt/evidence changed.")
            # Reference annotations are used only after all evidence is selected.
            case = load_case(row["case"])
            records.append({"paper": row["paper"], "case": row["case"], "inputs": variants,
                            "coverage": {m: passage_coverage(case, x["sources"]) for m, x in variants.items()}})
            print(f"Prepared {paper['paper_id']} {case.case_id}", flush=True)
    if fingerprints() != frozen:
        raise ValueError("Code changed during preparation.")
    write_new(output, {
        "kind": "frozen_adjacent_policy_inputs", "modes": list(modes),
        "code_sha256": frozen, "source_sha256": previous["source_sha256"],
        "baseline_inputs_sha256": digest(baseline_path.read_bytes()),
        "spec_sha256": digest(spec_path.read_bytes()), "runtime": local_runtime(),
        "records": records, "warmups": previous["warmups"],
        "page_continuations": boundaries,
        "protocol": {
            "candidate": policy,
            "selection": ("Rank each reconstructed two-page passage touching a Top 3 page against the Top 3. Add at most one passing passage before old same-page extras, with original physical page labels." if policy == "boundary" else "Original hit pages +/-1; query-ranked whole chunks. Continuation policy first reserves <=400 words for <=2 next chunks after the first unfinished Top-3 anchor, including already-selected steps."),
            "limits": "Original Top 3 retained. Extra <=600 words; total <=1200 words.",
            "generation": "Same answer prompt, qwen3.5:4b, context4096, temperature0, thinkFalse; existing percentile guard active in every mode.",
            "design": "24 existing cases; 3 modes; 2 repeats; all six request orders balanced; 3 warmups excluded.",
            "review": "Complete only if all requested supported parts are correct; no unsupported claims. Check claim-level physical-page citations separately.",
            "a5_annotation_caveat": "Old signature coverage measures dataset-name presence only. The single-hop association also needs its heading/continuation (physical pages5-6) or an explicit alternative passage.",
            "limitations": "Development regression on known questions, not blind validation or evidence for arbitrary PDFs. No automatic promotion on literal signature coverage alone.",
            "promotion": "Require end-to-end improvement without regression on formerly complete cases; retain all failures if rejected.",
        },
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, help="Previous frozen policy inputs.")
    group.add_argument("--generate", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--policy", choices=("adjacent", "continuation", "boundary"), default="adjacent")
    parser.add_argument("--json-output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.prepare:
        if args.spec is None:
            parser.error("--spec is required for preparation")
        prepare(args.prepare, args.spec, args.json_output, policy=args.policy)
    else:
        generate(args.generate, args.json_output)


if __name__ == "__main__":
    main()
