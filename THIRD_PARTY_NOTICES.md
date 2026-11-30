# Third-party materials and release scope

Initially checked on 2026-11-10. The embedding entry was updated on 2026-11-25
and the pypdf entry on 2026-11-26. This inventory records sources reviewed for
the proposed source-code release. It is not a complete transitive-dependency,
patent, trademark, vulnerability or legal-compliance audit.

The project's [MIT License](LICENSE) applies to original project contributions.
Dependencies, model weights, paper excerpts and other upstream materials retain
their original terms. No package distributions, model weights, paper PDFs, private
thesis, raw retrieved text or full local execution reports are included in
the release list.

## Direct Python dependencies

The following declarations were read from package metadata for the versions
listed in requirements.txt. Preserve upstream notices when redistributing
their software or building a bundled/container distribution.

| Package | Checked version | Declared license | Upstream |
|---|---|---|---|
| NumPy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | [NumPy](https://github.com/numpy/numpy) |
| Ollama Python client | 0.6.2 | MIT | [ollama-python](https://github.com/ollama/ollama-python) |
| pypdf | 7.1.1 | BSD-3-Clause | [pypdf 7.1.1](https://pypi.org/project/pypdf/7.1.1/) |
| scikit-learn | 1.9.1 | BSD-3-Clause | [scikit-learn](https://github.com/scikit-learn/scikit-learn) |
| sentence-transformers | 6.1.0 | Apache-2.0 | [Sentence Transformers](https://github.com/huggingface/sentence-transformers) |

NumPy's installed distribution also contains separate bundled-component
license files. The sentence-transformers distribution includes an upstream
NOTICE. This table is an inventory, not a replacement for those files.
Transitive packages and their notices have not been exhaustively audited.

## Separately downloaded runtime models

| Referenced model | Finding | Source |
|---|---|---|
| Qwen/Qwen3.5-4B, used through the qwen3.5:4b Ollama tag | Official model card declares Apache-2.0. Ollama packaging and individual artifacts still require their own notices. | [Official model card](https://huggingface.co/Qwen/Qwen3.5-4B) |
| cross-encoder/ms-marco-MiniLM-L6-v2 | Official model card declares Apache-2.0. | [Model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) |
| BAAI/bge-small-en-v1.5 | The publisher marks the model MIT. The application pins revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a. | [Model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [reviewed revision](https://huggingface.co/BAAI/bge-small-en-v1.5/commit/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) |

The reranker snapshot inspected locally was
233902d25c440f23af6f7d6e94d2946bac0bee0a. Model weights are downloaded
separately and excluded from the source release.

Historical evaluations used `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`
at revision `b207367332321f8e44f96e224ef15bc607f4dbf0`. The upstream model
card and repository did not declare an explicit license for that checkpoint.
It is referenced for historical provenance. See the [historical model card](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1).

## Paper-derived evaluation annotations

The case questions, reference paraphrases and scoring design were written
for this project. Short evidence signatures select text from the cited
paper; they retain that paper's terms. Tables below identify the original
authors and pinned versions. Selection, PDF extraction and whitespace
normalization may change formatting. These annotations are not official
benchmarks or author endorsements.

| Paper and authors | Version inspected | License linked by the version's arXiv page | Included case files |
|---|---|---|---|
| Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection — Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi | [2310.11511v1](https://arxiv.org/abs/2310.11511v1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | self_rag_public_cases.json, self_rag_table_cases.json, self_rag_table_holdout_cases.json |
| Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity — Soyeong Jeong et al. | [2403.14403v2](https://arxiv.org/abs/2403.14403v2) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | adaptive_rag_table_holdout_cases.json |
| RAFT: Adapting Language Model to Domain Specific RAG — Tianjun Zhang et al. | [2403.10131v2](https://arxiv.org/abs/2403.10131v2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | raft_table_holdout_cases.json |
| RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems — Robert Friel, Masha Belyi, Atindriyo Sanyal | [2407.11005v2](https://arxiv.org/abs/2407.11005v2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | ragbench_table_holdout_cases.json |

Retain attribution, the original-paper links, license links and this change
description when reusing paper-derived signatures. The project's own code
license does not replace the papers' licenses. No original PDF is shipped.

## Material retained locally and excluded from release

- CRAG v3: [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884v3),
  Shi-Qi Yan, Jia-Chen Gu, Yun Zhu and Zhen-Hua Ling. Its page links the
  [arXiv non-exclusive distribution license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html).
  This grants distribution rights to arXiv; it is not treated here as a
  blanket third-party redistribution grant. All three local CRAG case files
  are withheld from this release list pending permission/reuse review.
  This is a conservative project release decision, not a determination that
  numerical facts or independently written questions are themselves forbidden.
- src/pdf_extract.py and src/chunking.py: early exercises importing PyMuPDF.
  They are unused by the current pypdf application and are retained locally.
  [PyMuPDF declares AGPL/commercial licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright).
  These scripts and PyMuPDF are excluded from the release list.
- The private thesis, private question sets, raw reports, machine-specific
  protocol, environment files and unrelated day/AWS exercises are local only.

Historical CRAG findings remain in local records and may be discussed as
project-generated aggregate results. They do not imply redistribution of
the corresponding paper or case files. Their original results and hashes
are preserved.

## Outstanding checks

- Review all transitive dependencies and bundled artifacts before any future
  binary/container/hosted distribution.
- Run a dedicated secret/vulnerability scan when separately authorized and
  available; the standard-library release checker is a limited guard.
- Review the exact staged bytes and public Git author identity before
  committing or publishing.
