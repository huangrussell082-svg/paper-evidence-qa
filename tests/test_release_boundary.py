import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_release import audit, candidate_files, path_allowed, read_manifest, scan_blob, staged_files


class ReleaseBoundaryTests(unittest.TestCase):
    def test_manifest_rejects_traversal_case_collisions_and_excluded_material(self):
        for value in ["../secret.txt", "/absolute.txt", "./main.py", "src//reader.py",
                      "private/results.json", "data/paper.pdf", ".env", ".git/config",
                      "src/pdf_extract.py", "examples/crag_public_cases.json", "."]:
            with self.subTest(value=value):
                self.assertFalse(path_allowed(value))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.txt"
            path.write_text("main.py\nMAIN.py\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_manifest(path)

    def test_explicit_manifest_accepts_only_named_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.txt"
            path.write_text("# exact paths\nmain.py\nsrc/pdf_reader.py\n", encoding="utf-8")
            self.assertEqual(read_manifest(path), ["main.py", "src/pdf_reader.py"])

    def test_cli_can_start_from_only_the_manifest_files(self):
        root = Path(__file__).resolve().parents[1]
        names = read_manifest(root / "release-files.txt")
        files, issues = candidate_files(root, names)
        pending_license = {"category": "missing-candidate-file", "path": "LICENSE"}
        self.assertEqual([issue for issue in issues if issue != pending_license], [])

        with TemporaryDirectory(prefix="gap candidate ") as directory:
            preview = Path(directory)
            for name, content in files.items():
                target = preview / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            result = subprocess.run(
                [sys.executable, "-E", "-B", "main.py", "--help"],
                cwd=preview, capture_output=True, text=True, timeout=30,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--pdf", result.stdout)

    def test_scanner_reports_locations_without_secret_values(self):
        token = "AK" + "IA" + "A" * 16
        issues = scan_blob("sample.py", ("a=1\nvalue=" + token).encode())
        self.assertEqual(issues, [{"category": "aws-access-key", "path": "sample.py", "line": 2}])
        self.assertNotIn(token, json.dumps(issues))

    def test_scanner_catches_other_token_types_and_private_paths(self):
        samples = [
            "gh" + "p_" + "a" * 30,
            "hf" + "_" + "a" * 30,
            "sk" + "-proj-" + "a" * 30,
            "-----BEGIN " + "PRIVATE KEY-----",
            "C:" + "/Users/" + "student/project/file.txt",
            "/ho" + "me/student/file.txt",
            "person" + "@" + "private.invalid",
            "https://" + "person:password" + "@server.invalid",
            "https://server.invalid/?" + "access_token=" + "a" * 24,
        ]
        for text in samples:
            with self.subTest(text_type=text[:2]):
                self.assertTrue(scan_blob("file.txt", text.encode("utf-8")))

    def test_generic_assignment_and_phone_values_are_not_echoed(self):
        samples = [
            "api" + "_key = " + repr("a" * 24),
            "04" + "12345678",
            "138" + "12345678",
        ]
        for text in samples:
            with self.subTest(kind=text[:2]):
                issues = scan_blob("example.txt", text.encode("utf-8"))
                self.assertTrue(issues)
                self.assertNotIn(text, json.dumps(issues))

    def test_hashes_example_addresses_and_generic_paths_are_not_private_data(self):
        text = ("a" * 20 + "138" + "12345678" + "b" * 20
                + "\nhttps://example.com/help\nsample@example.org\n"
                + "D:" + "/Documents/paper.pdf")
        self.assertEqual(scan_blob("README.md", text.encode("utf-8")), [])

    def test_binary_and_non_utf8_files_are_blocked(self):
        for data in [b"binary\x00data", b"\xff\xfe"]:
            with self.subTest(data_type=len(data)):
                self.assertTrue(scan_blob("blob", data))

    def test_missing_files_and_symlinks_outside_project_are_blocked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files, issues = candidate_files(root, ["missing.txt"])
            self.assertEqual(files, {})
            self.assertEqual(issues[0]["category"], "missing-candidate-file")
            target = root / "pointer.txt"
            target.write_text("test", encoding="utf-8")
            with patch.object(Path, "is_symlink", return_value=True):
                files, issues = candidate_files(root, ["pointer.txt"])
            self.assertEqual(files, {})
            self.assertEqual(issues[0]["category"], "symlink-or-outside-project")

    def test_candidate_and_actual_index_are_separate_and_old_content_is_blocked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_bytes(b"new\n")
            names = ["main.py", "LICENSE"]
            files = {"main.py": b"old\n", "LICENSE": b"license"}
            candidate = audit(root, names, files)
            staged = audit(root, names, files, staged=True)
        self.assertEqual(candidate["status"], "passed-limited-checks")
        self.assertIn("staged-content-differs-from-reviewed-working-file",
                      [issue["category"] for issue in staged["findings"]])

    def test_unlisted_missing_and_unapproved_license_block_publication(self):
        with TemporaryDirectory() as directory:
            report = audit(Path(directory), ["main.py", "LICENSE"],
                           {"unexpected.txt": b"unexpected"})
        categories = {issue["category"] for issue in report["findings"]}
        self.assertTrue({"not-in-release-manifest", "missing-from-selected-snapshot",
                         "license-decision-or-file-pending"} <= categories)
        self.assertEqual(report["status"], "blocked")

    def test_crlf_normalization_preserves_real_changes_detection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_bytes(b"same\r\n")
            (root / "LICENSE").write_bytes(b"license\n")
            report = audit(root, ["main.py", "LICENSE"],
                           {"main.py": b"same\n", "LICENSE": b"license\n"}, staged=True)
        self.assertEqual(report["findings"], [])

    def test_index_reader_rejects_symlinks_and_uses_only_read_commands(self):
        response = b"120000 abc 0\tpointer\x00" + b"100644 def 0\tmain.py\x00"
        with TemporaryDirectory() as directory, patch("check_release.git_read",
                side_effect=[response, b"print('test')"]) as read:
            files, issues = staged_files(Path(directory))
        self.assertEqual(files, {"main.py": b"print('test')"})
        self.assertEqual(issues[0]["category"], "non-regular-or-unmerged-index-entry")
        self.assertEqual(read.call_args_list[0].args[1], ["ls-files", "--stage", "-z"])
        self.assertEqual(read.call_args_list[1].args[1], ["cat-file", "blob", "def"])


if __name__ == "__main__":
    unittest.main()
