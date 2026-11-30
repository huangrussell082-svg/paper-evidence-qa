"""Read-only checks of an explicit public release list or the actual Git index.

Findings print categories and locations, never matched credential values.
This is a limited pattern/boundary check, not a security or legal assurance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parent
DENIED_FILES = {
    "AGENTS.md", "src/pdf_extract.py", "src/chunking.py",
    "examples/crag_public_cases.json", "examples/crag_table_cases.json",
    "examples/crag_table_holdout_cases.json",
    "day2_metadata.py", "day2_read_metadata.py", "day5_test.txt",
    "lambda_event_lab.py", "s3_event.json",
}
DENIED_DIRS = {
    ".git", ".aws", ".venv", "venv", ".vscode", ".idea", ".cache",
    "__pycache__", "private", "data", "reports", "tmp", "day6-data-quality",
}
DENIED_SUFFIXES = {
    ".pdf", ".gguf", ".safetensors", ".pt", ".pth", ".onnx",
    ".pkl", ".pickle", ".pem", ".key", ".p12", ".pfx", ".jsonl",
}
PATTERNS = {
    "aws-access-key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "github-token": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})",
    "openai-style-key": r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}",
    "huggingface-token": r"\bhf_[A-Za-z0-9]{25,}",
    "google-api-key": r"\bAIza[0-9A-Za-z_-]{30,}",
    "slack-token": r"\bxox[baprs]-[A-Za-z0-9-]{15,}",
    "private-key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    "credential-assignment": r"""(?i)(?:api[_-]?key|access[_-]?key|secret[_-]?(?:key|token)|password|authorization)\s*[=:]\s*["'][^"'\s]{12,}["']""",
    "personal-home-path": r"""(?i)(?:[A-Z]:[\\/]+Users[\\/]+[^\\/\s"<>]+|/h[o]me/[^/\s"<>]+)""",
    "url-embedded-password": r"(?i)https?://[^\s/:@]+:[^\s/@]+@",
    "url-credential-parameter": r"(?i)[?&](?:api_key|access_token|auth_token|password|secret)=[^\s&]+",
    "phone-or-id-like-number": r"(?<![0-9A-Za-z])(?:1[3-9]\d{9}|04\d{8}|\+614\d{8}|[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[0-9Xx])(?![0-9A-Za-z])",
}
EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@([A-Z0-9.-]+\.[A-Z]{2,})\b")


def finding(category: str, path: str, line: int | None = None) -> dict:
    return {"category": category, "path": path, **({"line": line} if line else {})}


def path_allowed(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        name not in ("", ".") and bool(re.fullmatch(r"[A-Za-z0-9_./-]+", name))
        and not path.is_absolute() and "\\" not in name
        and not any(part in ("..", ".") for part in path.parts)
        and name == path.as_posix()
        and name not in DENIED_FILES and not any(part in DENIED_DIRS for part in path.parts)
        and path.suffix.lower() not in DENIED_SUFFIXES
        and not path.name.startswith(".env")
    )


def read_manifest(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(names) != len(set(name.casefold() for name in names)):
        raise ValueError("Duplicate or case-colliding paths in release manifest.")
    if any(not path_allowed(name) for name in names):
        raise ValueError("Release manifest contains a forbidden or unsafe path.")
    return names


def scan_blob(name: str, data: bytes) -> list[dict]:
    if len(data) > 2_000_000 or b"\x00" in data:
        return [finding("binary-or-oversized-file", name)]
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [finding("non-utf8-file", name)]
    issues = []
    for number, line in enumerate(text.splitlines(), 1):
        for category, pattern in PATTERNS.items():
            if re.search(pattern, line):
                issues.append(finding(category, name, number))
        if any(match.group(1).lower() not in {"example.com", "example.org", "example.net"}
               for match in EMAIL.finditer(line)):
            issues.append(finding("email-needs-owner-review", name, number))
    return issues


def candidate_files(root: Path, names: list[str]) -> tuple[dict[str, bytes], list[dict]]:
    files, issues = {}, []
    resolved_root = root.resolve()
    for name in names:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(resolved_root):
            issues.append(finding("symlink-or-outside-project", name))
        elif not path.is_file():
            issues.append(finding("missing-candidate-file", name))
        else:
            files[name] = path.read_bytes()
    return files, issues


def git_read(root: Path, args: list[str]) -> bytes:
    return subprocess.run(
        ["git", "--no-optional-locks", *args], cwd=root, check=True, capture_output=True,
    ).stdout


def staged_files(root: Path) -> tuple[dict[str, bytes], list[dict]]:
    files, issues = {}, []
    for entry in git_read(root, ["ls-files", "--stage", "-z"]).split(b"\x00"):
        if not entry:
            continue
        meta, raw_name = entry.split(b"\t", 1)
        mode, object_id, stage = meta.decode("ascii").split()
        name = raw_name.decode("utf-8")
        if mode != "100644" or stage != "0":
            issues.append(finding("non-regular-or-unmerged-index-entry", name))
            continue
        files[name] = git_read(root, ["cat-file", "blob", object_id])
    return files, issues


def audit(root: Path, names: list[str], files: dict[str, bytes], initial=(), *, staged=False) -> dict:
    issues = list(initial)
    expected, actual = set(names), set(files)
    for name in sorted(expected - actual):
        if not any(item["path"] == name for item in issues):
            issues.append(finding("missing-from-selected-snapshot", name))
    for name in sorted(actual - expected):
        issues.append(finding("not-in-release-manifest", name))
    for name, data in sorted(files.items()):
        if not path_allowed(name):
            issues.append(finding("forbidden-release-path", name))
        issues.extend(scan_blob(name, data))
        if staged and name in expected and (root / name).is_file():
            # Git can normalize CRLF; require content equality after LF normalization.
            if data.replace(b"\r\n", b"\n") != (root / name).read_bytes().replace(b"\r\n", b"\n"):
                issues.append(finding("staged-content-differs-from-reviewed-working-file", name))
    if "LICENSE" not in files or not files["LICENSE"].strip():
        issues.append(finding("license-decision-or-file-pending", "LICENSE"))
    return {
        "status": "blocked" if issues else "passed-limited-checks",
        "scope": "staged" if staged else "candidate",
        "manifest_files": len(names), "scanned_files": len(files),
        "findings": issues,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
        "limits": [
            "Pattern matching can miss secrets and personal information.",
            "No installed-package vulnerability scan or transitive-license audit is performed.",
            "License-file presence does not establish rights or compliance.",
            "Candidate mode does not change or approve the Git index.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("candidate", "staged"), default="staged")
    parser.add_argument("--manifest", type=Path, default=ROOT / "release-files.txt")
    args = parser.parse_args(argv)
    names = read_manifest(args.manifest)
    files, issues = (candidate_files(ROOT, names) if args.scope == "candidate" else staged_files(ROOT))
    report = audit(ROOT, names, files, issues, staged=args.scope == "staged")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
