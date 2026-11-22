import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from graphrag_engine.common.artifacts import fingerprint_json
from graphrag_engine.common.settings import Settings
from graphrag_engine.retrieval.service import HybridRetriever


class Neo4jRetrievalTests(unittest.TestCase):
    def test_fetches_bounded_edges_and_ignores_unknown_database_relations(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = Settings(agent_max_graph_hops=2)
        retriever.catalog = {"version": 1}
        retriever.relations = [
            {"relation_id": "r1", "subject_entity_id": "a", "object_entity_id": "b"},
            {"relation_id": "r2", "subject_entity_id": "b", "object_entity_id": "c"},
        ]
        driver = MagicMock()
        session = driver.__enter__.return_value.session.return_value.__enter__.return_value
        marker = MagicMock()
        marker.single.return_value = {"digest": fingerprint_json(retriever.catalog)}
        session.run.side_effect = [marker,
            [{"relation_id": "r1", "source_id": "a", "target_id": "b"}, {"relation_id": "stale", "source_id": "a", "target_id": "z"}],
            [{"relation_id": "r2", "source_id": "b", "target_id": "c"}],
        ]
        with patch("graphrag_engine.retrieval.service.GraphDatabase") as database:
            database.driver.return_value = driver
            relations = retriever._neo4j_reachable_relations(SimpleNamespace(matched_entity_scores={"a": 1.0}))
        self.assertEqual([row["relation_id"] for row in relations], ["r1", "r2"])
        self.assertEqual(session.run.call_count, 3)
        self.assertEqual(session.run.call_args_list[2].kwargs["entity_ids"], ["b"])

    def test_database_failure_does_not_silently_fall_back(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = Settings(agent_max_graph_hops=1)
        retriever.catalog = {}
        retriever.relations = []
        with patch("graphrag_engine.retrieval.service.GraphDatabase") as database:
            database.driver.side_effect = OSError("offline")
            with self.assertRaisesRegex(RuntimeError, "Neo4j graph retrieval failed"):
                retriever._neo4j_reachable_relations(SimpleNamespace(matched_entity_scores={"a": 1.0}))

    def test_mismatched_graph_is_rejected(self):
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = Settings(agent_max_graph_hops=1)
        retriever.catalog = {"version": 2}
        retriever.relations = []
        driver = MagicMock()
        session = driver.__enter__.return_value.session.return_value.__enter__.return_value
        session.run.return_value.single.return_value = {"digest": "wrong"}
        with patch("graphrag_engine.retrieval.service.GraphDatabase") as database:
            database.driver.return_value = driver
            with self.assertRaisesRegex(RuntimeError, "Neo4j graph retrieval failed"):
                retriever._neo4j_reachable_relations(SimpleNamespace(matched_entity_scores={"a": 1.0}))


if __name__ == "__main__":
    unittest.main()
