import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_legal_review import create_packet
from scripts.validate_legal_review import validate_review


class ReviewValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "cases.json"
        self.path.write_text(json.dumps([{"case_id": "x", "question": "Question?", "metadata": {
            "split": "dev", "answerability": "answerable", "expected_answer": "Draft", "references": []}}]), encoding="utf-8")
        self.packet = create_packet(self.path)

    def _completed(self):
        packet = copy.deepcopy(self.packet)
        packet["reviewer"] = {"name": "Example", "qualifications": "Example", "independence_statement": "Example", "review_date": "2026-11-23"}
        packet["cases"][0]["review"]["verdict"] = "approve"
        return packet

    def test_pending_review_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Reviewer"):
            validate_review(self.path, self.packet)

    def test_completed_structure_is_counted_without_asserting_independence(self):
        self.assertEqual(validate_review(self.path, self._completed()), {"approve": 1, "revise": 0, "uncertain": 0})

    def test_changed_dataset_or_original_case_is_rejected(self):
        packet = self._completed()
        packet["cases"][0]["draft_answer"] = "Altered"
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_review(self.path, packet)
        self.path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_review(self.path, self._completed())

    def test_uncertain_verdict_requires_reason(self):
        packet = self._completed()
        packet["cases"][0]["review"]["verdict"] = "uncertain"
        with self.assertRaisesRegex(ValueError, "comments"):
            validate_review(self.path, packet)


if __name__ == "__main__":
    unittest.main()
