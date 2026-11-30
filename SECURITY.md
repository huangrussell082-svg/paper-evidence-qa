# Security and privacy

This is a local research-paper question-answering prototype. It has not
undergone penetration testing, an exhaustive dependency-vulnerability audit,
or an independent privacy/security assessment.

## Document flow

The application accepts a PDF supplied by the person running it. Its default
generation endpoint is the local Ollama service at 127.0.0.1. Embeddings and
reranking are computed locally. Initial package/model setup can use the
network. Evaluation tools that accept --host can send questions and evidence
to another server; use only an endpoint you control and are permitted to send
the document to.

Retrieved PDF text is displayed in the terminal. Evaluation reports can
contain complete evidence, answers, prompts, local paths, software versions
and hardware details. Save those files under private/ and inspect anything
you plan to share. A custom output path elsewhere is not automatically
sanitized.

## Publication boundary

release-files.txt names the proposed public files explicitly. The release
checker reads files and Git state without changing them:

    python -B check_release.py --scope candidate
    python -B check_release.py --scope staged

Candidate checks inspect working files on the list. Staged checks inspect
actual Git index blobs, reject additional/missing files, and detect stale
staged content. Passing either check is limited evidence, not a guarantee
that no sensitive data exists.

Private documents, raw reports, model weights, local instructions, environment
files and unrelated exercises are excluded. Ignore rules do not remove
already tracked files. Uploading a whole local folder or an unrestricted ZIP
through a website can bypass Git's ignore rules entirely.

## Safe use

- Use PDFs you are authorized to process; image-only papers need OCR outside
  the current application.
- Treat PDFs and extracted text as untrusted input. Prompt instructions help
  but do not guarantee resistance to malicious document text.
- The application does not provide a hosted service, authentication or tenant
  isolation. Keep the Ollama endpoint local for this workflow.
- Citation syntax is not proof of correctness. Verify important answers
  against the cited physical pages and actual passages.
- Install dependencies and models from their official sources and review
  advisories before sharing a hosted or packaged application.

## Reporting problems

Do not post private PDFs, credentials, raw logs or personal information in a
public issue. If a credential is exposed, revoke/rotate it first. Use a
private reporting channel offered by the repository owner or GitHub private
vulnerability reporting if the feature is enabled. No reporting email address
or enabled GitHub feature is assumed here.
