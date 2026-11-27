import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.evaluate_claim_screening import approved_packet_hash, evaluate


class FakeVerifier:
    def verify(self, claim, passage):
        return SimpleNamespace(status=claim, entailment_score=0.5)


def case(case_id, label, status):
    return {"case_id": case_id, "claim": status, "source_passage": "Source passage", "provisional_label": label, "review_status": "provisional"}


class ClaimScreeningEvaluationTests(unittest.TestCase):
    def test_review_packet_rejects_unresolved_or_conflicting_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset = Path(temp) / "dataset.json"
            packet_path = Path(temp) / "review.json"
            row = case("a", "supported", "model_supported")
            dataset.write_text(json.dumps({"cases": [row]}), encoding="utf-8")
            packet = {"schema_version": 1, "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "reviewer": {"name": "Reviewer", "qualifications": "Example", "independence_statement": "Example", "review_date": "2026-11-28"},
                "cases": [{**row, "review": {"verdict": "approve"}}]}
            packet_path.write_text(json.dumps(packet), encoding="utf-8")
            self.assertEqual(len(approved_packet_hash(dataset, packet_path)), 64)
            packet["cases"][0]["review"] = {"verdict": "uncertain", "comments": "Needs checking"}
            packet_path.write_text(json.dumps(packet), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "All cases"):
                approved_packet_hash(dataset, packet_path)
            packet["cases"][0]["review"] = {"verdict": "approve", "corrected_label": "unsupported"}
            packet_path.write_text(json.dumps(packet), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrections"):
                approved_packet_hash(dataset, packet_path)

    def test_false_acceptance_and_unavailable_denominators(self):
        cases = [case("a", "unsupported", "model_supported"), case("b", "unsupported", "contradicted"),
                 case("c", "unsupported", "unavailable"), case("d", "supported", "insufficient")]
        result = evaluate({"schema_version": 1, "status": "provisional_not_independently_reviewed", "cases": cases}, FakeVerifier())
        self.assertEqual(result["summary"]["provisional_false_acceptance_rate"], 0.5)
        self.assertEqual(result["summary"]["unavailable"], 1)
        self.assertEqual(result["summary"]["supported_rejected"], 1)
        self.assertEqual(result["summary"]["unavailable_rate"], 0.25)
        interval = result["summary"]["provisional_false_acceptance_wilson_95"]
        self.assertLess(interval[0], 0.5)
        self.assertGreater(interval[1], 0.5)
        self.assertEqual(result["categories"]["unspecified"]["unsupported_accepted"], 1)

    def test_duplicate_cases_and_misrepresented_review_status_rejected(self):
        row = case("a", "supported", "model_supported")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate({"schema_version": 1, "status": "provisional_not_independently_reviewed", "cases": [row, row]}, FakeVerifier())
        with self.assertRaisesRegex(ValueError, "provisional"):
            evaluate({"schema_version": 1, "status": "reviewed", "cases": [row]}, FakeVerifier())


if __name__ == "__main__":
    unittest.main()
