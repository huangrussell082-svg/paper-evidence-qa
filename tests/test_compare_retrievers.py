import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare_retrievers


class CompareRetrieversTests(unittest.TestCase):
    def test_console_safe_text_replaces_unsupported_windows_characters(self):
        with patch.object(compare_retrievers.sys, "platform", "win32"):
            safe_text = compare_retrievers.console_safe_text("3×10⁻⁵")

        self.assertNotIn("⁻", safe_text)
        self.assertNotIn("⁵", safe_text)

    def test_save_json_preserves_unicode_and_refuses_overwrite(self):
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "nested" / "report.json"
            payload = {"preview": "3×10⁻⁵"}

            compare_retrievers.save_json(output_path, payload, overwrite=False)

            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8")),
                payload,
            )
            with self.assertRaises(FileExistsError):
                compare_retrievers.save_json(
                    output_path,
                    payload,
                    overwrite=False,
                )


if __name__ == "__main__":
    unittest.main()
