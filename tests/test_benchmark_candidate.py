import copy
import json
import unittest
from pathlib import Path

from scripts.prepare_benchmark_review import validate_candidate


class BenchmarkCandidateTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.payload = json.loads((root / "configs/fresh_benchmark_candidate.json").read_text(encoding="utf-8"))
        existing = json.loads((root / "configs/eval_cases.json").read_text(encoding="utf-8"))
        self.existing = [row["question"] for row in existing]

    def test_categories_and_new_questions_are_present(self):
        counts = validate_candidate(self.payload, self.existing)
        self.assertEqual(sum(counts.values()), len(self.payload["cases"]))
        self.assertTrue(all(value > 0 for value in counts.values()))

    def test_rejects_existing_question_and_unapproved_status(self):
        payload = copy.deepcopy(self.payload)
        payload["cases"][0]["question"] = self.existing[0]
        with self.assertRaisesRegex(ValueError, "Duplicate question"):
            validate_candidate(payload, self.existing)
        payload = copy.deepcopy(self.payload)
        payload["cases"][0]["review_status"] = "reviewed"
        with self.assertRaisesRegex(ValueError, "review"):
            validate_candidate(payload, self.existing)

    def test_rejects_nonofficial_reference(self):
        payload = copy.deepcopy(self.payload)
        payload["cases"][0]["references"][0]["source_url"] = "https://example.org/not-official"
        with self.assertRaisesRegex(ValueError, "official"):
            validate_candidate(payload, self.existing)


if __name__ == "__main__":
    unittest.main()
