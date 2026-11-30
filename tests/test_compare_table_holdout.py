import unittest

from compare_table_holdout import validate_protocol_hash, validate_protocol_hashes


CURRENT = {"validator": "v1", "parser": "p1", "harness": "h1"}
PINNED = {
    "validator_sha256_before_case_creation": "v1",
    "parser_sha256_before_case_creation": "p1",
    "harness_sha256_before_case_creation": "h1",
}


class HoldoutProtocolTests(unittest.TestCase):
    def test_original_holdout_requires_frozen_validator(self):
        validate_protocol_hash("old", "old", False)
        with self.assertRaisesRegex(ValueError, "Validator changed"):
            validate_protocol_hash("old", "new", False)

    def test_explicit_regression_accepts_changed_validator(self):
        validate_protocol_hash("old", "new", True)

    def test_original_holdout_requires_all_three_matching_hashes(self):
        self.assertEqual(validate_protocol_hashes(PINNED, CURRENT, False), CURRENT)
        for component in CURRENT:
            with self.subTest(component=component):
                changed = {**CURRENT, component: "changed"}
                with self.assertRaisesRegex(ValueError, f"{component.capitalize()} changed"):
                    validate_protocol_hashes(PINNED, changed, False)

    def test_unpinned_legacy_cases_are_not_original_holdouts(self):
        for component, field in (
            ("validator", "validator_sha256_before_case_creation"),
            ("parser", "parser_sha256_before_case_creation"),
            ("harness", "harness_sha256_before_case_creation"),
        ):
            with self.subTest(component=component):
                unpinned = {key: value for key, value in PINNED.items() if key != field}
                with self.assertRaisesRegex(ValueError, f"{component.capitalize()} hash is not pinned"):
                    validate_protocol_hashes(unpinned, CURRENT, False)

    def test_regression_allows_changed_or_missing_hashes(self):
        legacy = {"validator_sha256_before_case_creation": "old"}
        self.assertEqual(
            validate_protocol_hashes(legacy, CURRENT, True),
            {"validator": "old", "parser": None, "harness": None},
        )


if __name__ == "__main__":
    unittest.main()
