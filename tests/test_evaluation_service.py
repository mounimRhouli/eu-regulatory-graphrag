from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from graphrag_engine.common.models import Citation, QueryResponse
from graphrag_engine.common.settings import Settings
from graphrag_engine.evaluation.service import EvaluationService


class FakeAgent:
    provider = SimpleNamespace(provider_name="test-generation")
    retriever = SimpleNamespace(provider=SimpleNamespace(provider_name="test-retrieval"), chunk_by_id={"one": object()})

    def run(self, request):
        return QueryResponse(answer="test", citations=[Citation(chunk_id="x", document_name="GDPR", article_ref="Article 15")])


class EvaluationServiceTests(unittest.TestCase):
    def test_runs_only_requested_split_and_persists_unique_reports(self):
        fixture = Path(__file__).resolve().parents[1] / "configs" / "eval_cases.json"
        with tempfile.TemporaryDirectory() as temp:
            settings = Settings(data_dir=temp, eval_cases_path=str(fixture))
            catalog = settings.processed_data_path / "graph" / "graph_catalog.json"
            catalog.parent.mkdir(parents=True)
            catalog.write_text("{}", encoding="utf-8")
            service = EvaluationService(settings, FakeAgent())
            first = service.run()
            second = service.run(split="test")
            self.assertEqual(first.total_cases, 10)
            self.assertEqual(second.total_cases, 5)
            self.assertNotEqual(first.run_id, second.run_id)
            self.assertEqual(first.metadata["split"], "dev")
            self.assertEqual(first.metadata["catalog_sha256"], hashlib.sha256(catalog.read_bytes()).hexdigest())
            self.assertEqual(first.metadata["retrieval_top_k"], 5)
            self.assertEqual(second.metadata["split"], "test")
            self.assertTrue((Path(temp)/"processed"/"evaluation"/f"{first.run_id}.json").exists())
            self.assertIn("article_recall_at_5", first.aggregate_scores["baseline"])
            self.assertNotIn("faithfulness", first.aggregate_scores["baseline"])
            stored = json.loads((Path(temp)/"processed"/"evaluation"/f"{first.run_id}.json").read_text())
            self.assertEqual(len(stored["cases"]), 30)
            self.assertIn("hybrid_no_graph", first.aggregate_scores)
            self.assertGreaterEqual(stored["cases"][0]["elapsed_seconds"], 0)
            self.assertTrue(any(case["article_recall_at_5"] is None for case in stored["cases"]))

    def test_empty_corpus_is_rejected(self):
        fixture = Path(__file__).resolve().parents[1] / "configs" / "eval_cases.json"
        agent = FakeAgent()
        agent.retriever = SimpleNamespace(provider=SimpleNamespace(provider_name="test"), chunk_by_id={})
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "empty corpus"):
                EvaluationService(Settings(data_dir=temp, eval_cases_path=str(fixture)), agent).run()


if __name__ == "__main__":
    unittest.main()
