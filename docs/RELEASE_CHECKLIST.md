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

Stage only the reviewed files listed in `release-files.txt`. If an excluded
path is already staged, obtain approval to remove it from the index and keep
its working copy. The first release review removed these five paths from the
index:

- src/pdf_extract.py
- src/chunking.py
- examples/crag_public_cases.json
- examples/crag_table_cases.json
- examples/crag_table_holdout_cases.json

`check_release.py` reports findings and leaves the index untouched.

## After an authorized index update

Run python -B check_release.py --scope staged. Review the exact Git diff and
confirm that only listed files are staged. A candidate-only pass is not a pass
for the actual index.

Choose a public author name and the GitHub-provided noreply commit email
address before the first commit. Do not derive an address from a guessed
username or silently configure an identity.

Commit creation, remote configuration, pushing and repository visibility
need separate explicit approval. After pushing, verify the GitHub Actions run
for the pushed commit. Review the repository's available secret-scanning and
push-protection features.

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

## First GitHub upload on 2026-12-02

The first commit (`e0ad3c1`) contained all 84 paths in `release-files.txt`.
It was pushed to `main` in the private `paper-evidence-qa` repository.
GitHub Actions passed all 232 unit tests on Ubuntu with Python 3.11.
