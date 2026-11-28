import unittest

from graphrag_engine.agent.decomposition import split_question
from graphrag_engine.agent.workflow import GraphRAGAgent
from graphrag_engine.common.models import ChunkRecord, QueryRequest, RetrievalHit
from graphrag_engine.common.providers import HeuristicLLMProvider
from graphrag_engine.common.settings import Settings


def make_hit(cid, article, text):
    return RetrievalHit(chunk=ChunkRecord(chunk_id=cid, document_id="gdpr", section_id=cid,
                                         article_ref=article, text=text), document_name="GDPR")


class Retriever:
    def __init__(self, missing_second=False):
        self.missing_second = missing_second
        self.questions = []

    def retrieve(self, question, **kwargs):
        self.questions.append(question)
        if "correction" in question.lower():
            return [] if self.missing_second else [make_hit("rectify", "Article 16", "Article 16: The data subject may request rectification of inaccurate personal data.")]
        return [make_hit("access", "Article 15", "Article 15: The data subject has a right of access to personal data.")]


class MultipartTests(unittest.TestCase):
    question = "Under GDPR, how can a person access their personal data and request correction of inaccurate data?"

    def test_split_keeps_named_regulation_and_does_not_split_all_conjunctions(self):
        parts = split_question(self.question)
        self.assertEqual(len(parts), 2)
        self.assertTrue(all("GDPR" in part for part in parts))
        self.assertEqual(len(split_question("What are the rights and obligations under GDPR?")), 1)

    def test_distinct_interrogative_clauses_are_separate(self):
        parts = split_question("Under GDPR, what data can I access and how can I request correction?")
        self.assertEqual(len(parts), 2)
        self.assertTrue(all("GDPR" in part for part in parts))
        self.assertIn("how can I request correction", parts[1])
        self.assertEqual(len(split_question("What are the rights and obligations under GDPR?")), 1)

    def test_separate_retrieval_and_citations_for_each_part(self):
        retriever = Retriever()
        settings = Settings(agent_max_rewrites=0)
        result = GraphRAGAgent(settings, HeuristicLLMProvider(settings), retriever).run(QueryRequest(question=self.question))
        self.assertEqual(len(retriever.questions), 2)
        self.assertEqual([c.status for c in result.coverage], ["source_excerpt", "source_excerpt"])
        self.assertEqual([c.citation_ids for c in result.coverage], [["access"], ["rectify"]])
        self.assertTrue({"access", "rectify"}.issubset({c.chunk_id for c in result.citations}))

    def test_single_question_has_coverage_and_citation(self):
        settings = Settings(agent_max_rewrites=0)
        agent = GraphRAGAgent(settings, HeuristicLLMProvider(settings), Retriever())
        request = QueryRequest(question="What is the right of access under GDPR?")
        result = agent.run(request)
        self.assertEqual(result.coverage[0].status, "source_excerpt")
        self.assertEqual(result.coverage[0].citation_ids, ["access"])
        try:
            graph = agent.build_langgraph()
        except RuntimeError as exc:
            if "not installed" in str(exc):
                return
            raise
        result = graph.invoke({"request": request})["response"]
        self.assertEqual(result.coverage[0].citation_ids, ["access"])

    def test_missing_part_is_explicitly_reported(self):
        settings = Settings(agent_max_rewrites=0)
        result = GraphRAGAgent(settings, HeuristicLLMProvider(settings), Retriever(True)).run(QueryRequest(question=self.question))
        self.assertEqual(result.coverage[1].status, "insufficient_evidence")
        self.assertIn("could not find enough", result.answer)

    def test_ambiguous_cross_regulation_question_requires_clarification(self):
        settings = Settings()
        result = GraphRAGAgent(settings, HeuristicLLMProvider(settings), Retriever()).run(QueryRequest(question="Compare GDPR and the AI Act"))
        self.assertTrue(result.fallback_used)
        self.assertIn("separate questions", result.answer)

    def test_excess_parts_request_clarification_without_silent_loss(self):
        settings = Settings()
        retriever = Retriever()
        result = GraphRAGAgent(settings, HeuristicLLMProvider(settings), retriever).run(
            QueryRequest(question="How can I access data and request correction and obtain copies and report a breach?"))
        self.assertIn("at most three", result.answer)
        self.assertEqual(retriever.questions, [])

    def test_explicit_as_of_date_abstains_before_retrieval(self):
        settings = Settings(agent_max_rewrites=0)
        retriever = Retriever()
        agent = GraphRAGAgent(settings, HeuristicLLMProvider(settings), retriever)
        request = QueryRequest(question="What are the GDPR rules?", as_of_date="2025-01-01")
        result = agent.run(request)
        self.assertTrue(result.fallback_used)
        self.assertIn("2025-01-01", result.answer)
        self.assertEqual(result.trace[0]["status"], "applicability_unverified")
        self.assertEqual(retriever.questions, [])
        try:
            graph = agent.build_langgraph()
        except RuntimeError as exc:
            if "not installed" in str(exc):
                return
            raise
        result = graph.invoke({"request": request})["response"]
        self.assertEqual(result.trace[0]["status"], "applicability_unverified")
        self.assertEqual(retriever.questions, [])

    def test_natural_language_temporal_request_abstains_before_retrieval(self):
        settings = Settings(agent_max_rewrites=0)
        retriever = Retriever()
        agent = GraphRAGAgent(settings, HeuristicLLMProvider(settings), retriever)
        for question in ("What is the law as of 2025?", "What are the current GDPR requirements?", "What GDPR rules applied in 2025?", "What applied before 2024?"):
            result = agent.run(QueryRequest(question=question))
            self.assertTrue(result.fallback_used)
            self.assertEqual(result.trace[0]["status"], "applicability_unverified")
        self.assertEqual(retriever.questions, [])

    def test_langgraph_dispatches_the_same_multi_part_path(self):
        settings = Settings(agent_max_rewrites=0)
        agent = GraphRAGAgent(settings, HeuristicLLMProvider(settings), Retriever())
        try:
            graph = agent.build_langgraph()
        except RuntimeError as exc:
            if "not installed" in str(exc):
                self.skipTest(str(exc))
            raise
        result = graph.invoke({"request": QueryRequest(question=self.question)})["response"]
        self.assertEqual([c.status for c in result.coverage], ["source_excerpt", "source_excerpt"])


if __name__ == "__main__":
    unittest.main()
