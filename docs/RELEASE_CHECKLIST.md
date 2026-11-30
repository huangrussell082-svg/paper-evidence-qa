# Review a public release

This checklist describes the proposed release boundary. It does not authorize
Git changes or publication. The local project can contain useful private
files that are absent from the public release.

## Exact public files

release-files.txt is an explicit, case-sensitive list. Its entries include
the reusable application, evaluation tools, public non-CRAG cases, tests,
notices, documentation and the approved [MIT License](../LICENSE) for
original project contributions. The release scan checks that LICENSE is present.

The following remain local, unchanged:
private/, data/, AGENTS.md, environments, raw reports, model weights,
day/AWS exercises, src/pdf_extract.py, src/chunking.py and the three CRAG case
files listed in THIRD_PARTY_NOTICES.md. Their absence from the manifest does
not remove already staged versions.

## Before changing the index

1. Verify the approved MIT license and copyright line in LICENSE.
2. Review the upstream terms recorded in THIRD_PARTY_NOTICES.md and verify
   the release list excludes model weights.
3. Run the candidate check:
   python -B check_release.py --scope candidate
4. Run the tests from a copy containing only the release-list files.
   The unit suite includes a CLI startup regression that copies only the
   listed files.
5. Review the source, public examples, results summary, file list and scan
   findings. Full logs stay private. Pattern scans can miss secrets.

## Index update needs separate approval

After review, the concrete proposed Git action is to remove only the five
excluded file paths from the index while keeping their working copies, and
stage only the latest files named in release-files.txt. The five paths are:

- src/pdf_extract.py
- src/chunking.py
- examples/crag_public_cases.json
- examples/crag_table_cases.json
- examples/crag_table_holdout_cases.json

This operation is not performed by check_release.py. It must not delete local
files, add unrelated exercises, create a commit or set a remote. Use the
latest working versions of the reviewed files when preparing the index.

## After an authorized index update

Run python -B check_release.py --scope staged. Review the exact Git diff and
confirm that only listed files are staged. A candidate-only pass is not a pass
for the actual index.

Choose a public author name and the GitHub-provided noreply commit email
address before the first commit. Do not derive an address from a guessed
username or silently configure an identity.

Commit creation, remote configuration, pushing and repository visibility
need separate explicit approval. Once published, check a real GitHub Actions
run and available secret-scanning/push-protection features. Local unit tests
do not establish that those features have run.

## Release status limitations

The checker tests file boundaries, common secret patterns and staged content.
It neither proves legal ownership nor scans all vulnerabilities/transitive
dependencies. A private repository can limit audience while review continues,
but is not a substitute for removing credentials or respecting third-party
rights. Do not upload the entire development directory as a ZIP.

## Earlier local validation on 2026-11-10

The updated working tree and a source-only preview each passed 161 offline
unit tests. The preview omitted private/data folders, the private thesis,
raw reports, excluded CRAG cases and early PyMuPDF scripts. Two externally
supplied public PDFs ran through the interactive application. A failed broad
Self-RAG question exposed bibliography retrieval and led to a pre-chunking
section filter; both its failed log and later cited response are retained.
The Adaptive-RAG response contains a retained classifier-labeling paraphrase
error, so the smoke checks are not an answer-accuracy pass.

A subsequent 32-request Self-RAG regression retained the earlier scores with
exact matching prompts, contexts and answers. All original reports remain
private and unchanged. See the evaluation summary for the separate baseline
and regression fingerprints.

Review the source and examples alongside the candidate scan results. The
actual index still contains five excluded paths and older file versions and
requires a separate review before publication.
