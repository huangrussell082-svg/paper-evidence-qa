# Self-RAG v1: current-prompt same-page expansion validation

Date: 2026-11-10. This is a small, project-authored second-paper validation.
Questions and reference facts were fixed before retrieval. Semantic scoring
below was performed by the coding assistant against the saved answers and
actual supplied chunks; it is not an independent human annotation study.

The objective is to test English research-paper reading with the current
application rules, after earlier CRAG experiments. Each run indexes one
paper. This does not establish multi-PDF retrieval or general table reasoning.

## Fixed source and execution

- Paper: [Self-RAG v1, arXiv 2310.11511v1](https://arxiv.org/abs/2310.11511v1),
  30 physical PDF pages, with the title page counted as Page 1.
- [Public cases](../../examples/self_rag_public_cases.json): six prose questions,
  27 atomic reference claims, and two unanswerable controls.
- Production files, the rendered prompt, PDF and cases passed their
  preregistration hashes. No production retrieval, expansion or prompt rule
  was changed during the experiment.
- Chunk size/overlap: 200/40 words. Hybrid RRF: k=1, depth=10.
  CrossEncoder candidate pool: 10; direct Reranker Top 3.
- Generation: qwen3.5:4b, Q4_K_M, num_ctx=4096, temperature=0,
  think=False, stream=False. Ollama 0.34.2; Python 3.11.16.
- The same ordered Top 3 was frozen once per question and reused for both
  modes and repeats. Expansion preserved it and appended whole chunks only
  from selected pages, up to 600 extra words and 1,200 total words.
- Two non-scored warm-ups and 32 serial scored requests, alternating mode
  order across cases and repeats. Hardware: NVIDIA RTX 5070 Ti, 16 GB VRAM.
- No downloads, installations, Git state changes or rule tuning were performed.
  Full raw prompts, chunks, answers and runtime metadata remain private;
  the public summary does not redistribute the PDF or machine-specific paths.

## Results

Counts for answer quality, evidence anchors and refusals below are identical
in both repeats. Repeats assess stability; they do not increase the independent
sample count beyond eight questions.

| Measure | Top 3 | Same-page expansion |
|---|---:|---:|
| Complete, correct and supported answerable questions | 1/6 | 3/6 |
| Correct and supported atomic reference claims, assistant review | 12/27 | 17/27 |
| Preregistered literal evidence anchors present | 14/27 | 17/27 |
| Exact required refusals, each repeat | 2/2 | 2/2 |
| Exact unexpected refusals on answerable questions | 0 | 0 |
| Request errors, both repeats | 0/16 | 0/16 |
| Citation-format compliant non-refusal answers, each repeat | 6/6 | 6/6 |
| Answers citing pages outside supplied evidence | 0 | 0 |
| Mean evidence words, all scored requests | 532.5 | 1,130.9 |
| Mean reported prompt tokens, all scored requests | 1,169.8 | 2,090.5 |
| Median request time, repeat 1 | 0.594 s | 0.843 s |
| Median request time, repeat 2 | 0.502 s | 0.680 s |
| Median request time, pooled scored requests | 0.534 s | 0.737 s |

“Complete” requires all of a question's frozen atomic requirements to be
correct and supported by actual submitted evidence. Citation formatting and
a page being present do not establish factual support. Partial answers are
retained and reviewed, including S2's embedded insufficiency statement.

The atomic score uses full credit per frozen claim. In S3, saying that
annotations are inserted offline without correctly naming the trained
critic does not fulfill the actor-specific offline-insertion claim. The
assistant's decisions and witness page/chunk IDs are recorded separately
from raw outputs for later human review.

Literal anchors use preregistered pages and phrases unchanged. Semantic
review can recognize a directly supporting alternative passage, such as
S1's relevance weakness on Page 9, without rewriting the original anchors.
Neither literal coverage nor this small assistant-scored set is a general
accuracy benchmark.

## Per-question findings and retained failures

| Case | Top 3 grounded claims | Expanded grounded claims | Finding |
|---|---:|---:|---|
| S1: two conventional-RAG weaknesses | 1/2 | 1/2 | Both miss the evidence-consistency weakness. Expansion spends its extra budget on Page 9, leaving the already-hit Page 1 unexpanded. The expanded second item is an ablation observation rather than the requested second motivation. |
| S2: retrieve/no-retrieve segment mechanism | 0/7 | 0/7 | Both contain a valid retrieval-trigger fact, but omit the required generation/critique workflow. The no-retrieval branch is asserted without direct supporting submitted text. Expansion fills Page 1 rather than adding Page 4's explicit branch. |
| S3: GPT-4, critic and generator training | 1/4 | 2/4 | Base confuses manual annotation with GPT-4 supervision. Expansion correctly names the offline critic and removes that misleading claim, but both omit GPT-4-to-critic distillation because Page 5 is absent from Top 3. |
| S4: targets and loss masking | 3/3 | 3/3 | Both complete and supported on Page 5. |
| S5: inference-time control | 1/4 | 4/4 | Added Page 6 chunks supply ISSUP weighting, rejection of unsupported continuations, and the no-additional-training statement. |
| S6: default settings and exceptions | 6/7 | 7/7 | Expansion includes the ALCE threshold exception. The exception was already in baseline Page 7 evidence; this is a generation omission corrected in this run, not newly retrieved evidence. |
| SR1: exact training kWh | exact refusal | exact refusal | No invented electricity total. |
| SR2: production p99 latency | exact refusal | exact refusal | No substitution of retrieval-frequency or hardware details for production latency. |

The same-page rule cannot add an entirely unselected support page, as S3
demonstrates. S1 and S2 expose a different issue: the relevant page is already
selected, but the extra-word budget is consumed by an earlier-ranked page.
S2 also omits parallel-processing and critique facts that were already
available, so expansion order is not its only failure.

Exact answers were unchanged across repeats for all eight baseline questions
and six of eight expanded questions. Expanded S2 changed its description of
the no-retrieval branch; expanded S4 changed wording and redundant citations.
The completeness counts above did not change. Temperature 0 did not produce
byte-identical answers in every repeated expanded request.

## Timing and context limits

Both non-scored warm-ups are retained: 3.710 s and 0.298 s.
All 32 scored requests, including outliers, remain in the table's timing
denominators. Expanded S1 took 4.520 s on repeat 1 and 0.371 s on repeat 2;
Ollama reported 4.196 s of prompt evaluation for the former. The cause of
that difference was not isolated. It must not be silently removed or
attributed specifically to loading, caching or compilation.

Reported input tokens ranged from 811 to 1,444 for Top 3 and 1,842 to 2,264
for expansion. Maximum reported input-plus-output was 2,330 tokens; all
requests ended with done_reason=stop and no reported window-pressure flag.
Full submitted prompts are saved, but these counts alone do not prove that
input was never truncated. No independent tokenizer audit was performed.
The 1,200-word cap remains an approximate guard.

These are serial local timings with cache and scheduling effects. Two
repeats and eight questions do not support production p99, statistical
significance, cross-hardware speed or general latency claims.

## Decision

Keep direct Reranker Top 3 as the default and same-page expansion optional.
This run supports a benefit for some method and multi-part questions, with
larger context and longer median generation time. It does not support
claiming that the current rule solves paper comprehension.

The next candidate experiment is a bounded allocation across already-hit
pages, while retaining the original Top 3 and the same word caps. It should
use a new experiment ID, preserve this run, and include failures from both
papers. Tuning on these questions makes a later rerun a regression check;
fresh questions are needed for a new generalization claim. Missing support
pages, such as S3's Page 5, also require separate retrieval-coverage analysis.

Historical CRAG C6 and Self-RAG table failures remain valid limitations.
The earlier CRAG same-page report used concise + diversity, while this run
uses current + reranker. Their totals must not be pooled. A matched CRAG
rerun is needed before reporting a common cross-paper aggregate.

## Reproducibility fingerprints

Raw-byte SHA-256 values are appended below. The local preregistration
contains additional production-file hashes. Windows CRLF/LF changes can
alter raw hashes; do not silently treat a modified file as the frozen one.

| Artifact | SHA-256 |
|---|---|
| PDF | d9eaa1398abac0df67a9d0933a5bf8b6d9d83d2e72da2a486073cd842dd52978 |
| Public case file | 46af0c618555f7ce63889848cd002a9b2524fddca0db14de55153d9d4823f43e |
| Evaluation entry point | 6b4658baf829417abb8786222a6d5bf48efe375331e4fda400270ed9bfe2f7dd |
| Offline tests | 52aa1533b3d25bd378e267ee5d2a8d1ad778a556d9fad95f4cd14b4165a1a5b9 |
| Private preregistration | 30213fe8962753b8a140324a0d4c49c689844406550419a43b2c63f3dce808a9 |
| Private fixed Top 3 | f3df11567e3bb3b63b5fdadf7bbf437cfa443e975628f21447108150bdb48a71 |
| Private raw A/B report | 1e2aafb363e5f5680c03816e8f4a19ecf79a5e1da25fd88b8608558ce2641c85 |
| Private response journal | ac6a0a54f938d12200348e6b66933ac63007b179c8c52ad985fc97ad4193f486 |
| Private semantic review | 5f7f8ff95a307df7945fa92adf1d9a00e50e5950553fb4f1c0c237fcf0f65f18 |

## Subsequent implementation note

A later release-preview smoke check exposed bibliography retrieval on a
broad method question. The working implementation now recognizes bibliography
headings before word chunking and resumes at recognized appendix headings.
The tables and fingerprints above remain the original pre-fix experiment.
They must not be described as performance measurements of the revised
retrieval version. Original private outputs and the first failed smoke log
are retained. A subsequent matched repeated-question regression is recorded below.

## Bibliography-v2 repeated-question regression

After the fix, the unchanged eight questions were run with a new frozen
protocol, a freshly saved Top 3 per question, two warm-ups and 32 formal
requests. All corresponding prompt hashes, context hashes and raw answers
matched the pre-fix run exactly. Ranking-score metadata changed with the
corpus, but the supplied evidence text for these eight questions did not.
The existing assistant semantic scores therefore transfer with an explicit
exact-match audit: complete answers remain 1/6 versus 3/6, literal anchors
14/27 versus 17/27, and exact refusals 2/2 in both repeats. This is a
regression on reused questions, not a new blind/generalization result.

Pooled request-time medians were 0.533 s for Top 3 and 0.712 s for expansion.
They remain small local measurements subject to caching and scheduling.
This fix did not resolve S1/S2 budget allocation or S3 missing-page failures.

Separately, a source-only release preview accepted Self-RAG and Adaptive-RAG
as external PDF inputs and produced cited responses to the same broad method
question. The original Self-RAG smoke refusal is retained. Adaptive-RAG still
produced an incorrect paraphrase, calling an automatically labeled classifier
unlabeled; it is retained as a failure. These smoke runs establish workflow
interoperability only, not that either complete answer is independently
verified correct or that any PDF/question is supported.

| New regression artifact | SHA-256 |
|---|---|
| Protocol | 91ea8b9e1b0318747a730861eb0e1bf6f7853796c716c651d68ec2dd84eb60ac |
| Frozen Top 3 | f5e550c2545af4ae2ee1195e1553c7dd68b429b62ad5837f435292ac6a27eb76 |
| Raw A/B report | 649abbd3ee6f25f992fe0d01e3433ff3f8ea502a828159699249c0e9f01593cc |
| Response journal | 13ab249c6cd99dfff454ea51abb328698adc1a703aea0734f00b37389ec4d123 |
| Exact-match semantic review | 33de51f28945584749acbba3ccabc4d5091b36e2c667392d22cd0078a63d30d3 |
| Revised chunker | d36f0a3d00877435db5787c77c68c05e43ef8628ba38ae770b7edbfb046c4c7f |
| Bibliography filter | 6cd1ef9dcc15a9a0bc98cf5af15dc916a1c3466816f26710f09d9848f658a9aa |
