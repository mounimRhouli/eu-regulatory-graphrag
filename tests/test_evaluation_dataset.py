from __future__ import annotations
import copy
import json
import unittest
from pathlib import Path
from graphrag_engine.common.models import Citation, EvaluationCase, QueryResponse
from graphrag_engine.evaluation.dataset import load_cases, validate_cases
from graphrag_engine.evaluation.metrics import article_recall_at_5


class EvaluationDatasetTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / "configs" / "eval_cases.json"
        self.rows = json.loads(self.path.read_text(encoding="utf-8"))

    def test_dataset_and_split_disjoint(self):
        validate_cases(self.rows)
        dev = load_cases(self.path)
        test = load_cases(self.path, split="test")
        self.assertTrue(dev and test)
        self.assertFalse({c.question for c in dev} & {c.question for c in test})
        self.assertTrue(all(c.metadata["split"] == "dev" for c in dev))

    def test_duplicate_question_and_missing_reference_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]["question"] = rows[0]["question"].upper()
        with self.assertRaisesRegex(ValueError, "duplicate question"):
            validate_cases(rows)
        rows = copy.deepcopy(self.rows)
        rows[0]["metadata"]["references"] = []
        with self.assertRaisesRegex(ValueError, "require references"):
            validate_cases(rows)

    def test_recall_matches_both_document_and_article_in_top_five(self):
        case = EvaluationCase.model_validate(self.rows[0])
        response = QueryResponse(answer="irrelevant", citations=[
            Citation(chunk_id="1", document_name="AI Act", article_ref="Article 15"),
            Citation(chunk_id="2", document_name="GDPR", article_ref="Article 15")])
        self.assertEqual(article_recall_at_5(case, response), 1.0)
        response.citations = [response.citations[0]] * 5 + [response.citations[1]]
        self.assertEqual(article_recall_at_5(case, response), 0.0)
        case = EvaluationCase.model_validate(next(r for r in self.rows if r["metadata"]["answerability"] != "answerable"))
        self.assertIsNone(article_recall_at_5(case, response))


if __name__ == "__main__":
    unittest.main()
