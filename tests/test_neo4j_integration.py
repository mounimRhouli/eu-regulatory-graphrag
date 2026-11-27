"""Integration check: run only against an explicitly disposable Neo4j database."""
import os
import tempfile
import unittest
from types import SimpleNamespace

from graphrag_engine.common.artifacts import write_jsonl
from graphrag_engine.common.models import ChunkRecord, DocumentRecord, EntityRecord, RelationRecord
from graphrag_engine.common.providers import HeuristicLLMProvider
from graphrag_engine.common.settings import Settings
from graphrag_engine.graph.loader import GraphLoader
from graphrag_engine.retrieval.service import HybridRetriever


@unittest.skipUnless(os.environ.get("GRAPH_RAG_DISPOSABLE_NEO4J_TEST") == "1", "requires disposable Neo4j database")
class Neo4jIntegrationTests(unittest.TestCase):
    def test_load_and_retrieve_graph_edge(self):
        # GraphLoader writes the shared active index marker; use a dedicated test DB only.
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(data_dir=tmp, model_backend="heuristic",
                neo4j_uri=os.environ.get("GRAPH_RAG_NEO4J_URI", "bolt://localhost:7687"),
                neo4j_user=os.environ.get("GRAPH_RAG_NEO4J_USER", "neo4j"),
                neo4j_password=os.environ["GRAPH_RAG_NEO4J_PASSWORD"],
                graph_retrieval_backend="neo4j", agent_max_graph_hops=1)
            ingestion = settings.processed_data_path / "ingestion"
            extraction = settings.processed_data_path / "extraction"
            document = DocumentRecord(document_id="integration-doc", name="GDPR", source_path="fixture", checksum="fixture")
            chunk = ChunkRecord(chunk_id="integration-chunk", document_id=document.document_id,
                section_id="integration-section", article_ref="Article 15", text="The data subject has a right of access.")
            entities = [EntityRecord(entity_id="integration-a", canonical_name="data subject", raw_name="data subject",
                        entity_type="actor", source_chunk_id=chunk.chunk_id),
                        EntityRecord(entity_id="integration-b", canonical_name="right of access", raw_name="right of access",
                        entity_type="right", source_chunk_id=chunk.chunk_id)]
            relation = RelationRecord(relation_id="integration-relation", subject_entity_id="integration-a",
                object_entity_id="integration-b", relation_type="has_right", source_chunk_id=chunk.chunk_id)
            write_jsonl(ingestion / "documents.jsonl", [document.model_dump()])
            write_jsonl(ingestion / "chunks.jsonl", [chunk.model_dump()])
            write_jsonl(extraction / "entities.jsonl", [entity.model_dump() for entity in entities])
            write_jsonl(extraction / "relations.jsonl", [relation.model_dump()])
            result = GraphLoader(settings).build_graph()
            self.assertTrue(result.used_neo4j, result.notes)
            retriever = HybridRetriever(settings, HeuristicLLMProvider(settings))
            found = retriever._neo4j_reachable_relations(SimpleNamespace(matched_entity_scores={"integration-a": 1.0}))
            self.assertEqual([edge["relation_id"] for edge in found], ["integration-relation"])
            retriever.catalog["invalidates_marker"] = True
            with self.assertRaisesRegex(RuntimeError, "Neo4j graph retrieval failed"):
                retriever._neo4j_reachable_relations(SimpleNamespace(matched_entity_scores={"integration-a": 1.0}))


if __name__ == "__main__":
    unittest.main()
