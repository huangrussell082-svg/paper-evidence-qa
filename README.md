# GAP AI Prep: Local Hybrid RAG for Research Papers

A local, evidence-grounded question-answering system for research papers. The
project reads a PDF, retrieves relevant page-aware passages with lexical and
semantic search, reranks them with a CrossEncoder, and asks a local Ollama
model to answer with page citations.

The application accepts a user-supplied PDF instead of shipping with a fixed
document. Document-specific evaluation questions and source files can remain
private while the retrieval, generation, and evaluation code stays reusable.

## Quick start

After [setting up the environment and local models](#setup), run the app with
a text-extractable English PDF. Press Enter on an empty question to exit.

```powershell
conda run --no-capture-output -n gap-ai python -B main.py --pdf "D:\Documents\paper.pdf"
```

For a first demo, use the Self-RAG v1 PDF linked in the [public cases](examples/self_rag_public_cases.json).
At the prompt, ask *Which tokens are prediction targets during generator training, and which
retrieved material is excluded from the loss?* Check the answer against
physical page 5, counting the title page as page 1.
See [Use your own paper](docs/USE_YOUR_OWN_PAPER.md) for the full workflow.

## Why this project exists

This project was built to demonstrate an end-to-end retrieval-augmented
generation workflow that is:

- local-first: the default workflow uses local embeddings and a local Ollama
  endpoint; model setup can require network access;
- inspectable: retrieved passages and their physical PDF pages are visible,
  and the CLI flags missing or out-of-range page references;
- evaluated: retrieval methods and local generation models are compared under
  fixed conditions;
- reproducible: model names, retrieval depths, chunking settings, and
  generation settings are explicit in the code.

It also provides practical experience with information retrieval, embeddings,
reranking, grounded prompting, local inference, and evaluation design.

## System architecture

```mermaid
flowchart LR
    A[Research paper PDF] --> B[Page-preserving extraction]
    B --> C[200-word chunks<br/>40-word overlap]
    C --> D[TF-IDF retrieval]
    C --> E[Embedding retrieval]
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[CrossEncoder reranking]
    G --> H[Top 3 cited passages]
    H --> I[Local Ollama model]
    I --> J[Grounded answer<br/>with page citations]
```

### Retrieval pipeline

1. `pypdf` extracts text while retaining physical PDF page numbers.
2. Each page is split into 200-word chunks with a 40-word overlap.
3. TF-IDF provides lexical retrieval using English stop-word removal,
   unigram/bigram features, and sublinear term frequency.
4. `BAAI/bge-small-en-v1.5` provides semantic retrieval without a query prefix.
5. Reciprocal Rank Fusion combines the two rankings with `k=1` over a
   candidate depth of 10.
6. `cross-encoder/ms-marco-MiniLM-L6-v2` reranks 10 candidates.
7. The top three passages provide evidence for the answer step.

Recognizable standalone bibliography headings are handled before word
chunking removes PDF line structure. Content before the heading is retained,
and indexing resumes at recognized appendix headings with physical page
numbers preserved. This heuristic does not parse every PDF layout; material
before a detected appendix heading on a transition page can remain excluded.
The application indexes those cleaned chunks directly, including ordinary prose
that begins with the word "References".

### Generation pipeline

The prompt treats retrieved passages as untrusted reference text and requires
the model to:

- answer only from the supplied evidence;
- cite each factual claim as `[Page N]`;
- use all relevant page citations for multi-source claims;
- separate claims supported by different pages;
- return a fixed refusal sentence when the evidence is insufficient.

The default generator is `qwen3.5:4b` through Ollama with a 4,096-token context
window and temperature `0.0`.

## Evaluation

The historical generation and same-page expansion results below used
`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`. Before switching the
default, an offline comparison using four public papers checked whether the
Top 3 included at least one annotated supporting page. BGE without a query
prefix matched the earlier model on Self-RAG, RAFT, and RAGBench, and moved
Adaptive-RAG from 6/8 to 7/8 questions with a supporting page. This
comparison measured retrieval evidence.

A follow-up CLI check used the pinned BGE model and `pypdf` 6.19.0 with
Self-RAG and Adaptive-RAG.
Self-RAG S4 retained its correct Page 5 answer, and SR2 returned the local
evidence-rule refusal. S3 still omitted Page 5 and misdescribed GPT-4's role.
For Adaptive-RAG ART8, the selected Page 7 passage contained both table
values, but Qwen answered 1.50 percentage points. The reference difference
is 1.00 percentage point (34.00% minus 33.00%).

### Local acceptance

A six-paper check covered Self-RAG, CRAG, Adaptive-RAG, RAFT, RAGBench and
a multimodal sarcasm detection paper. All 12 CLI sessions completed in
the default and same-page evidence modes. Eleven of the twelve answers
used the expected page-reference format, and the cited pages were within
the supplied evidence. A separate missing-p99 question was correctly
refused. Answer review found incomplete facts and one missing citation,
which led to the current CLI warning.

The [Self-RAG evaluation](docs/evaluations/self_rag_current_same_page_20261110.md)
also compares completeness, citations and refusal behavior under fixed
retrieval conditions. See [known limitations](#known-limitations) for
complex tables, equations and questions with evidence on several pages.

### Retrieval metrics

`compare_retrievers.py` evaluates TF-IDF, embedding, Hybrid RRF, Hybrid +
Reranker, and an experimental diversity-aware selection strategy at the
physical-PDF-page level. Each method produces one Top 10 ranking per answerable
case; the console keeps the output readable by showing only its Top 3 passages.
The script reports per-query results and aggregate:

- Hit@1: whether the first result matches any manually verified supporting
  page;
- Hit@3: whether at least one of the first three results matches a supporting
  page;
- MRR@10: the reciprocal rank of the first supporting page in the first ten
  results, averaged across evaluated questions;
- Claim Recall@3: the proportion of manually annotated atomic claims whose
  acceptable evidence pages appear in the Top 3;
- Full Evidence Coverage@3: the proportion of questions for which the Top 3
  covers every annotated atomic claim.

Cases marked `should_refuse: true` are excluded from these ranking metrics
because they intentionally have no relevant page. Claim-level metrics are
reported only for cases that provide optional `evidence_groups`. Each evidence
group contains one atomic claim and one or more acceptable physical PDF pages.

For cases with manually annotated `passage_signatures`,
`compare_evidence_coverage.py` audits the actual saved Top 3 passage text.
Within one signature, every phrase must occur in the same passage on a
supporting page; alternative signatures are allowed. This catches cases where
the correct page was retrieved but the selected chunk omitted the key sentence.
It is an exact evidence-presence check, not a semantic entailment score.

`compare_same_page_expansion.py` is an offline evidence A/B experiment. It
retains the saved Top 3 in order, then adds whole chunks from only those same
physical PDF pages, up to 600 extra words and 1,200 total evidence words by
default. The experiment reuses fixed saved retrieval results and the shared
expansion function used by the interactive application's `--expand-evidence`
option. Both experiment variants use the same concise prompt and local model.
The report records actual prompt token counts as well as answer, refusal,
citations, latency, and passage-signature coverage. The word limits are an
approximate size guard, not a tokenizer-based context guarantee.

For current-application validation, use `compare_cross_document_evidence.py`.
It uses the application's current prompt and direct Reranker Top 3, freezes
retrieval before generation, and calls the same bounded expansion function.
It runs two balanced repeats with two separate warm-up requests and saves
full prompts, evidence, token counts, timings, errors, and a response journal.
Reference answers and page annotations are used only after selection and
generation. Hash checks reject changed questions, evidence, or frozen
production files. Historical concise-prompt experiments remain available
through the earlier runner.

Before the bibliography-preprocessing fix, a preregistered Self-RAG v1 run
with the current prompt and Reranker Top 3 completed two repeats. Assistant-reviewed complete answers improved from
1/6 to 3/6, literal evidence-anchor coverage from 14/27 to 17/27, and both
modes gave exact refusals on 2/2 controls in each repeat. Several method
questions remained incomplete. See the [full findings and retained failures](docs/evaluations/self_rag_current_same_page_20261110.md)
for scoring limits, context sizes and timings. A separately frozen regression
after the bibliography fix reproduced the same 32 submitted prompts and raw
answers on the reused questions. It is not a fresh blind validation. Expansion
remains optional.

The experimental selector keeps the reranker's first result, then fills the
remaining positions by RRF score while preferring pages not already selected.
It reuses the same reranked candidates, so the comparison does not require an
additional model call. The interactive application continues to use the plain
reranker until the strategy is validated on a larger case set.

### Generation model evaluation

Both evaluation scripts load the same document-specific cases from a JSON
file supplied with `--cases`. `compare_generators.py` precomputes one fixed set
of Hybrid + Reranker Top 3 passages per question so every generation model
receives identical evidence. Cases marked with `should_refuse: true` can be
included to test grounded refusal.

The evaluator records:

- raw model output and the final answer after any `<think>` block;
- retrieved and cited pages;
- citations outside the retrieved evidence;
- strict `[Page N]` format compliance;
- unexpected and required refusals;
- leaked thinking output;
- end-to-end generation time;
- placeholders for human content and citation review.

### Qwen comparison

The following measurements were collected on an NVIDIA RTX 5070 Ti against a
private nine-case research-paper evaluation set, with both models running
fully on the GPU. The first question includes model loading; the warm average
excludes that first call.

| Metric | `qwen3.5:4b` | `qwen3.5:9b` |
| --- | ---: | ---: |
| Completed cases | 9/9 | 9/9 |
| Generation failures | 0 | 0 |
| Unexpected refusals | 0 | 0 |
| Required refusal | Pass | Pass |
| Leaked thinking outputs | 0 | 0 |
| Strict citation format | 8/8 | 5/8 |
| Citations outside retrieved evidence | 0 | 0 |
| Total generation time | 7.297 s | 10.565 s |
| Median generation time | 0.423 s | 0.763 s |
| Warm mean generation time | 0.443 s | 0.710 s |

Both Qwen models answered seven of the eight answerable cases correctly. One
multi-part case was only partially answered because its most explicit
supporting passage did not enter the retrieved Top 3. The 4B model combined
two claims with imperfect citation attribution. The 9B model grounded the
claims it made more precisely, but used non-compliant source-header citations
on three cases. Raw reports are intentionally kept outside version control
because they contain source passages from the evaluated document.

### DeepSeek-R1 comparison

`deepseek-r1:8b` was also evaluated. In the saved run it:

- exposed `<think>...</think>` output on all 9 questions;
- took 36.373 seconds in total, with a 4.128-second median;
- unexpectedly refused Q1 despite deriving relevant evidence internally;
- correctly refused the unanswerable control question after thinking;
- fully complied with the citation format on only 5 of 8 answerable questions;
- added an unsupported comparison to one response.

The reasoning output initially confused refusal and citation metrics. The
evaluator was subsequently changed to preserve the raw response while scoring
only the final answer after `</think>`. Raw reports remain private.

### Model decision

`qwen3.5:4b` remains the default model. It matched the larger Qwen model on
answer correctness for this evaluation set, followed the required citation
format more reliably, refused unsupported questions correctly, and had lower
latency. `qwen3.5:9b` is retained as a quality comparison. DeepSeek-R1 is not
used in the main pipeline because its reasoning overhead, output contract
violations, and instability did not produce a compensating quality gain.

This is a project-level decision based on a small, document-specific
evaluation, not a general ranking of the models.

### Public-paper table holdouts (offline experiment)

The deterministic table-parsing and exact-arithmetic scripts are separate
experiments; `main.py` does not call them. Public case files cover CRAG,
Self-RAG, RAFT, Adaptive-RAG, and RAGBench. They test different table layouts
with small, manually annotated sets, not a representative paper benchmark.

On the independent RAGBench v2 set, the correct table page reached the fresh
Hybrid + Reranker Top 3 for all 10 questions. The frozen table pipeline passed
2/10 overall: 0/8 answerable comparisons and 2/2 required refusals. All 10
decisions refused because the tables were not unambiguously parsed; the two
refusal passes therefore do **not** demonstrate field-aware missing-evidence
detection. This result does not measure the interactive application's answer
quality on RAGBench.

All public table-holdout case files pin the source PDF and validator hash.
RAFT, Adaptive-RAG, and RAGBench also record parser and harness hashes; the
older CRAG and Self-RAG cases contain only the validator pin. The runner
checks the PDF hash and requires matching validator, parser, and harness
hashes for an original holdout. Missing or changed rule hashes require
`--regression`. Reports record the original and current hashes for all three
components, plus `protocol_hashes_match`.

## Example

```text
Question:
Which evaluation metric does the paper use for model selection?

Answer:
The paper selects the model using validation macro F1 [Page 8].
```

## Project structure

```text
gap-ai-prep/
├── .github/workflows/tests.yml    # Python 3.11 unit-test CI
├── main.py                        # Interactive end-to-end application
├── compare_retrievers.py          # Retrieval comparison for supplied cases
├── compare_generators.py          # Local model and refusal evaluation
├── compare_evidence_coverage.py   # Offline passage-level evidence audit
├── compare_same_page_expansion.py  # Offline bounded evidence A/B experiment
├── compare_table_holdout.py       # Fresh-retrieval, offline table holdout
├── compare_structured_table_evidence.py  # Conservative PDF-table parser
├── compare_validated_table_calculation.py # Field checks and exact arithmetic
├── examples/
│   ├── evaluation_cases.example.json  # Public case-file template
│   ├── self_rag_public_cases.json  # Public-paper prose and refusal cases
│   └── *_table_holdout_cases.json  # Small public-paper table case sets
├── src/
│   ├── pdf_reader.py              # Page-preserving PDF extraction
│   ├── chunker.py                 # Word-based overlapping chunks
│   ├── evaluation_cases.py        # JSON case loading and validation
│   ├── tfidf_retriever.py         # Lexical baseline
│   ├── retriever.py               # Embedding retriever
│   ├── hybrid_retriever.py        # Reciprocal Rank Fusion
│   ├── reranker.py                # CrossEncoder reranking
│   ├── evidence_selector.py       # Diversity-aware evidence selection
│   ├── context_builder.py         # Citation-ready source blocks
│   ├── prompt_builder.py          # Grounding and citation rules
│   └── generator.py               # Ollama generation client
└── tests/                          # Unit tests with offline test doubles
```

## Requirements

The project has been tested with:

- Windows;
- Python 3.11;
- Conda;
- Ollama 0.34.2;
- `ollama` Python package 0.6.2;
- `sentence-transformers` 6.1.0;
- `pypdf` 7.1.1 (verified in an isolated PDF compatibility check);
- `scikit-learn` 1.9.1;
- `numpy` 2.4.6.

An NVIDIA GPU is optional but strongly recommended for local generation and
CrossEncoder inference. CPU execution will be substantially slower.

## Setup

Create and activate an isolated environment:

```powershell
conda create -n gap-ai python=3.11
conda activate gap-ai
```

Install the core dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install Ollama, then download the default answer model:

```powershell
ollama pull qwen3.5:4b
```

If models should be stored on another drive, set `OLLAMA_MODELS` before
starting the Ollama server:

```powershell
$env:OLLAMA_MODELS = "D:\OllamaModels"
ollama serve
```

The embedding and reranker models are downloaded by
`sentence-transformers` on their first use and reused from the local cache on
subsequent runs. The application loads the tested BGE snapshot
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.

## Runtime reliability

Invalid or encrypted PDFs and unavailable local models produce an error
message instead of an unhandled traceback. Input failures return a nonzero
exit status. Per-question retrieval/generation errors return to the question
loop; EOF or keyboard interruption during a session exits cleanly.

For explicitly requested percentiles (such as p95 or p99), the supplied
passages must contain the corresponding percentile marker. Missing markers
produce the fixed insufficient-evidence response before a model call.
Equivalent percentile spellings and an explicit median for p50 are supported.
Clearly labelled parameters such as `parameter p2` bypass this percentile
rule, including when the paper writes the symbol as `p_2`. Bare symbols below
p50 need statistical wording, such as latency or percentile, to trigger the
rule. This narrow English heuristic does not derive statistics, verify table
row/value binding, or cover all phrasing. General table calculations can
still fail.

An experimental question-ranked supplement selector improved some evidence
coverage in a three-paper comparison but regressed on other method questions.
It has not replaced the application's existing evidence modes.

## Run the application

Start Ollama, activate the environment, and run:

```powershell
conda run --no-capture-output -n gap-ai python main.py --pdf "D:\Documents\paper.pdf"
```

The application builds the retrieval indexes once, then accepts questions
interactively. Press Enter on an empty question to quit. Local answer requests
use a 300-second network timeout; a timeout or interrupted connection reports
an error and returns to the question prompt. You can retry the question.
Questions longer than 200 words or 2,000 UTF-8 bytes are rejected before
retrieval. The complete prompt is also checked before generation: with the
default 4,096-token setting, rough limits are 1,792 words and 14,336 UTF-8
bytes, including instructions, the question and evidence. These limits use a
nominal response margin of 512 tokens; they do not count model tokens,
constrain answer length, or guarantee that input was not truncated. Inputs
are never shortened by these guards. Shorten the question, or use the
default Top 3 mode if expanded evidence exceeds the limit. The current
cross-document A/B runner applies the same input checks and records rejected
requests as errors rather than successful refusals.

The CLI and current evaluation tools share an exact `[Page N]` format check.
The CLI flags nonstandard formats, missing page references, or references
outside the supplied evidence. It also flags responses that append the
standard refusal after other text. Check the claims against the cited PDF
pages; syntax and page membership alone do not establish factual support.

The startup message displays `Evidence mode = Top 3 (default)`. To enable
bounded same-page expansion, start the application with the optional flag.

```powershell
conda run --no-capture-output -n gap-ai python main.py `
  --pdf "D:\Documents\paper.pdf" `
  --expand-evidence
```

The startup message then displays `Evidence mode = Top 3 + same-page expansion`.
This mode preserves the retrieved Top 3 and appends whole chunks from the
same physical pages, with limits of 600 extra words and 1,200 total evidence
words. Each question displays the added passages and the final passage count,
word count, and page list sent to the model. A word count is an approximate
context-size guard. The model's context limit is measured in tokens.

## Run evaluations

Compare TF-IDF, embedding, Hybrid RRF, and Hybrid + Reranker results:

```powershell
conda run -n gap-ai python compare_retrievers.py `
  --pdf "D:\Documents\paper.pdf" `
  --cases "private\evaluation_cases.json" `
  --json-output "private\retrieval_comparison.json"
```

Evaluate the default answer model and include the unanswerable control case:

```powershell
conda run -n gap-ai python compare_generators.py `
  --pdf "D:\Documents\paper.pdf" `
  --cases "private\evaluation_cases.json" `
  --include-refusal-case
```

Compare multiple Ollama models with identical retrieved evidence and save a
JSON report:

```powershell
conda run -n gap-ai python compare_generators.py `
  --pdf "D:\Documents\paper.pdf" `
  --cases "private\evaluation_cases.json" `
  --model "qwen3.5:4b" `
  --model "qwen3.5:9b" `
  --include-refusal-case `
  --json-output "private\model_comparison.json"
```

Existing JSON files are not overwritten unless `--overwrite` is supplied.
Copy `examples/evaluation_cases.example.json` to a private location and
replace its placeholder questions, reference answers, and physical PDF page
numbers with manually verified values for the document being evaluated. Split
multi-part answers into optional `evidence_groups` when claim coverage matters.
The `private/` directory is ignored by Git.

The public example uses Self-RAG v1. Paper-derived annotations retain the
source terms documented in [Third-party materials](THIRD_PARTY_NOTICES.md).
The three historical CRAG case files are retained locally and excluded from
the proposed public release pending reuse review. The earlier concise-prompt
runner remains available for case files you are permitted to prepare.

Validate a second public English paper with the current application rules.
The Self-RAG v1 case file contains six prose questions (27 annotated claims)
and two unanswerable controls. Place the pinned PDF named in the case file
under `private/`, then freeze its Top 3 without calling Ollama:

```powershell
conda run -n gap-ai python -B compare_cross_document_evidence.py `
  --pdf private/self_rag_2310.11511v1.pdf `
  --cases examples/self_rag_public_cases.json `
  --prepare-only `
  --json-output private/self_rag_current_top3.json
```

The preparation step uses cached retrieval models in offline mode; it never
downloads them. With Ollama already running and `qwen3.5:4b` installed locally:

```powershell
conda run -n gap-ai python -B compare_cross_document_evidence.py `
  --pdf private/self_rag_2310.11511v1.pdf `
  --cases examples/self_rag_public_cases.json `
  --evidence-report private/self_rag_current_top3.json `
  --json-output private/self_rag_current_same_page_ab.json
```

Both output paths must be new. Generation saves a matching `.jsonl`
journal as well as the JSON report. Add `--protocol path/to/protocol.md`
to both commands to verify a private preregistration manifest. The project's
local protocol is kept under `private/` and is not distributed with the
repository. Two repeats check stability; they do not double the number of
independent questions. Claim completeness and citation support require
semantic review of the saved evidence and answers. A word cap or reported
prompt token count alone does not prove the input was never truncated.

The baseline report is intentionally stored under `private/` because it
contains extracted passage text. Review content and claim-level citation
accuracy by hand; page-number and phrase checks cannot establish correctness.

The public case file records the source PDF URL, version, hash, physical page
convention, reference answers, and evidence signatures. The passage audit
requires signatures for every answerable evidence group; older unannotated
case files remain valid for page-only metrics.

To run a current-rules regression on the RAGBench table cases, save the pinned
[RAGBench v2 PDF](https://arxiv.org/pdf/2407.11005v2) as
`private/ragbench_2407.11005v2.pdf`, then run:

```powershell
conda run -n gap-ai python compare_table_holdout.py `
  --pdf private/ragbench_2407.11005v2.pdf `
  --cases examples/ragbench_table_holdout_cases.json `
  --regression `
  --json-output private/ragbench_table_regression.json
```

The case file contains the PDF SHA-256 and the rule hashes recorded before
question creation. The harness has changed since the original RAGBench run,
so the command uses `--regression`. The resulting report is labelled
`regression_not_new_holdout`. The runner checks the PDF hash in both modes.
A future original holdout requires a new case set created after freezing all
three components, with every recorded hash matching the files used to run it.

On legacy Windows consoles, unsupported characters in printed PDF previews are
replaced so `conda run` does not fail. UTF-8 JSON reports preserve the original
text.

## Run tests

The test suite does not contact Ollama or download transformer models. It uses
small fake models and clients to validate component behaviour offline.

```powershell
conda run -n gap-ai python -B -m unittest discover -s tests -v
```

The local test suite includes a CLI startup check from a copy containing only
the manifest files. The GitHub Actions workflow in
`.github/workflows/tests.yml` installs the pinned dependencies and runs these
unit tests on Python 3.11 for pushes and pull requests. Installing packages
requires network access, but test execution does not require Ollama, model
downloads, or any private PDF. The workflow has not been verified on GitHub
until the repository is published and a run completes; unit tests are not a
substitute for an end-to-end local-model evaluation.

## Publication, privacy and licensing

Original project contributions are available under the [MIT License](LICENSE).
Third-party dependencies, model weights and paper excerpts retain their own
terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The default BGE embedding
model is marked MIT by its publisher. The release contains source files and
annotations and excludes model weights and paper PDFs.

[release-files.txt](release-files.txt) lists the proposed public files. Run
python -B check_release.py --scope candidate to inspect those working files,
and --scope staged to check the actual Git index. These limited checks do
not change Git or guarantee absence of secrets. A staged check must pass
after a separately approved index update; adding ignore rules does not
remove previously tracked files. See the [release checklist](docs/RELEASE_CHECKLIST.md).

PDF passages appear in terminal output, and evaluation reports can contain
full document text and local runtime details. Keep raw outputs under private/.
A remote --host can transmit questions and passages to that server. See
[SECURITY.md](SECURITY.md) for the data flow and reporting guidance.

## Known limitations

- Evaluation includes a private thesis and several small public-paper case
  sets, but the tasks and protocols differ; they cannot support general
  model-quality or arbitrary-PDF table-understanding claims.
- The offline table pipeline handles only conservative layouts. RAGBench's
  grouped headers, mixed text/numeric columns, and multi-field row keys remain
  unsupported. Its 2/10 holdout score must not be described as a main-app
  result or as evidence of successful missing-field recognition.
- Older CRAG and Self-RAG holdout cases lack parser and harness pins and
  require `--regression`. Other historical cases also require this flag when
  any pinned component has changed.
- Physical PDF pages are used for citations. Printed page numbers inside the
  dissertation may differ.
- PDF extraction can introduce broken symbols, whitespace, or table ordering.
- Fixed-size chunks can separate a question from its strongest supporting
  passage, leaving a multi-part answer only partially supported by the final
  Top 3. Same-page expansion cannot recover evidence on another page.
- Development regressions on Self-RAG, CRAG and Adaptive-RAG found mixed
  results from adjacent-page ranking and continuation-first supplementation.
  These experimental selectors remain evaluation-only: they recovered some
  missing facts but also lost details or produced new interpretation errors.
  Neither selector is enabled by the application or `--expand-evidence`.
- Hit@1, Hit@3, and MRR@10 use any supporting page as a relevant result.
  Page-level claim coverage has the same limitation. The optional passage
  audit checks literal evidence signatures within actual retrieved chunks,
  but it can miss valid paraphrases and does not prove textual entailment.
- Citation format checks are deterministic, while factual support still
  requires human review.
- Latency depends on hardware, model cache state, and whether the first call
  includes model loading.
- Indexes are rebuilt each time the application starts; they are not yet
  persisted to disk.

## Sensible next improvements

1. Reconstruct complete passages across chunk/page boundaries and verify
   improvements without regressions on previously correct answers.
2. Check support for every requested part separately; more retrieved words
   and matching evidence signatures alone do not establish answer correctness.
3. Expand the evaluation set with more manually verified atomic claims and
   unanswerable questions.
4. Add claim-level citation entailment checks rather than relying only on page
   matching and human review.
5. Cache document chunks and embeddings for faster startup.
6. Add a small API or interface only after the retrieval and evaluation
   behaviour is stable.
