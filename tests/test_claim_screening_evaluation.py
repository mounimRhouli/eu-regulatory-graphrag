import unittest
from types import SimpleNamespace

from scripts.evaluate_claim_screening import evaluate


class FakeVerifier:
    def verify(self, claim, passage):
        return SimpleNamespace(status=claim, entailment_score=0.5)


def case(case_id, label, status):
    return {"case_id": case_id, "claim": status, "source_passage": "Source passage", "provisional_label": label, "review_status": "provisional"}


class ClaimScreeningEvaluationTests(unittest.TestCase):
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
