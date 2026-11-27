import copy
import hashlib
import json
import unittest

from scripts.answer_review import prepare, score


def fixture():
    dataset = [{"case_id": "a", "question": "Question?", "metadata": {"answerability": "answerable", "review_status": "provisional"}},
               {"case_id": "b", "question": "Other?", "metadata": {"answerability": "abstain_or_clarify", "review_status": "provisional"}}]
    raw = json.dumps(dataset).encode()
    response = {"answer": "Example", "claims": [{"text": "claim", "citation_ids": ["c"]}], "citations": [{"chunk_id": "c"}]}
    report = {"metadata": {"dataset_sha256": hashlib.sha256(raw).hexdigest()}, "cases": [
        {"case_id": "a", "approach": "hybrid", "response": response},
        {"case_id": "b", "approach": "hybrid", "response": {"answer": "Cannot answer", "claims": [], "citations": []}}]}
    return json.dumps(report).encode(), raw


class AnswerReviewTests(unittest.TestCase):
    def test_review_binding_and_counts(self):
        report, dataset = fixture()
        packet = prepare(report, dataset)
        packet["reviewer"] = {"name": "Example", "qualifications": "Example", "independence_statement": "Example", "review_date": "2026-11-28"}
        first, second = [case["review"] for case in packet["cases"]]
        first.update(completeness="incomplete", refusal="not_applicable")
        first["claims"][0]["verdict"] = "unsupported"
        first["citations"][0]["verdict"] = "incorrect"
        second.update(completeness="not_applicable", refusal="appropriate")
        result = score(report, dataset, packet)
        counts = result["counts_by_approach"]["hybrid"]
        self.assertEqual(result["rates_by_approach"]["hybrid"]["unsupported_claim_rate"], 1.0)
        self.assertEqual(counts["claims_unsupported"], 1)
        self.assertEqual(counts["citations_incorrect"], 1)
        self.assertEqual(counts["answerable_incomplete"], 1)
        self.assertEqual(counts["refusal_appropriate"], 1)
        changed = copy.deepcopy(packet)
        changed["cases"][0]["response"]["answer"] = "tampered"
        with self.assertRaisesRegex(ValueError, "changed"):
            score(report, dataset, changed)
        changed = copy.deepcopy(packet)
        changed["cases"][0]["review"]["claims"][0]["verdict"] = "pending"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            score(report, dataset, changed)

    def test_dataset_binding_rejected(self):
        report, dataset = fixture()
        with self.assertRaisesRegex(ValueError, "bound"):
            prepare(report, dataset + b" ")


if __name__ == "__main__": unittest.main()
