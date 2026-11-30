# Use your own English research paper

The application accepts a PDF path at startup. A private thesis is not
required, bundled, downloaded, or used as a default document. Public example
annotations are optional tools for evaluating particular papers.

The supported starting point is a text-extractable English PDF within local
memory/model limits. Different column layouts, equations and tables can
extract differently. Running the pipeline on another paper does not guarantee
that all of its questions can be answered correctly.

## 1. Prepare the runtime

Follow the setup instructions in the main README to create the environment,
install the pinned packages, and prepare Ollama and the models. Those setup
steps can download third-party software and weights; their licenses remain
separate from this project's code license.

## 2. Choose any paper you are permitted to process

Set a path to your own PDF:

```powershell
$paperPath = "D:\Documents\chosen_paper.pdf"
conda run --no-capture-output -n gap-ai python -B main.py --pdf $paperPath
```

The program extracts and indexes that file, then asks for questions. It does
not require a particular filename, author, private corpus or pre-existing
answer set. Ask questions in English, for example:

- What problem does the paper address, and what method does it propose?
- How are the model's training targets constructed?
- What limitations do the authors report?

Inspect the answer and its cited physical PDF pages. The title page counts
as Page 1. Missing or irrelevant evidence can lead to incomplete answers or
refusal; neither a plausible answer nor a citation alone proves correctness.
The CLI warns about missing page references, nonstandard `[Page N]` syntax,
and pages outside the supplied evidence. A standard refusal needs no
citation. If a response includes other text and ends with the standard
refusal, the CLI flags that combination.

Keep each question within 200 words and 2,000 UTF-8 bytes. A separate rough
size check covers the whole prompt, including evidence. A rejection returns
to the question prompt; shorten the question or try the default Top 3 mode.
These guards do not count model tokens or prove that input was not truncated.

For selectable text, the CLI renders some displayed fractions as
(numerator)/(denominator) in the passages sent to the model. It uses a
visible fraction bar and matching text on both sides of it. Always verify
ambiguous, multi-line, or scanned equations against the cited page.

To try the optional current same-page expansion:

```powershell
conda run --no-capture-output -n gap-ai python -B main.py --pdf $paperPath --expand-evidence
```

It preserves Top 3 and adds bounded chunks from their pages. It cannot add an
entirely unselected support page. Its word cap is not a token-window guarantee.

## 3. Reproduce a public example

For an example with prewritten references, obtain the pinned Self-RAG v1 PDF
from the link in examples/self_rag_public_cases.json and save it locally as
private/self_rag_2310.11511v1.pdf. The PDF is not shipped. See
THIRD_PARTY_NOTICES.md for the authors, license and annotation changes.

Use the current-configuration preparation and A/B commands in the README.
They do not require the owner's private protocol; --protocol is optional.
Any newly generated outputs need new filenames. The published evaluation
summary is an observation on those questions, not a promised score for a new
paper or machine.

## 4. Evaluate a different paper

Copy examples/evaluation_cases.example.json to private/my_paper_cases.json.
Before running the model, replace every placeholder with your own questions,
manually verified reference facts and 1-based physical support pages. Keep
unanswerable controls explicit and use no private reference text in public
files. Optional evidence_groups split multi-part answers into scoring claims.

Compare retrieval and generation with the new PDF and case file:

```powershell
conda run -n gap-ai python -B compare_retrievers.py --pdf $paperPath --cases private/my_paper_cases.json

conda run -n gap-ai python -B compare_generators.py `
  --pdf $paperPath `
  --cases private/my_paper_cases.json `
  --model qwen3.5:4b `
  --include-refusal-case `
  --json-output private/my_paper_generation.json
```

Gold answers and support pages are for scoring only. Do not paste them into
the question or model evidence. For the stricter cross-document evidence
runner, also add source.pdf_sha256 to the case file using the hash of the
chosen PDF, then freeze Top 3 before A/B generation. An evidence signature
must be checked against actual extracted chunks, not guessed.

Report correctness, completeness, actual citation support, refusal, context
size, time and failures separately. Keep the paper version, model versions,
parameters and original outputs when comparing changes.
