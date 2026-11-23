import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.validate_candidate_review import validate


class CandidateReviewValidationTests(unittest.TestCase):
    def test_binding_completeness_and_mutation_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"draft.json"
            dataset = {"cases": [{"case_id": "a", "question": "Q?", "review_status": "provisional"}]}
            path.write_text(json.dumps(dataset), encoding="utf-8")
            packet = {"schema_version": 1, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "reviewer": {"name": "Example", "qualifications": "Example", "independence_statement": "Example", "review_date": "2026-11-23"},
                      "cases": [{**dataset["cases"][0], "review": {"verdict": "approve", "comments": ""}}]}
            self.assertEqual(validate(path, packet)["approve"], 1)
            changed = copy.deepcopy(packet)
            changed["cases"][0]["question"] = "Altered"
            with self.assertRaisesRegex(ValueError, "changed"):
                validate(path, changed)
            changed = copy.deepcopy(packet)
            changed["cases"][0]["review"]["verdict"] = "pending"
            with self.assertRaisesRegex(ValueError, "verdict"):
                validate(path, changed)


if __name__ == "__main__":
    unittest.main()
