from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from graphrag_engine.common.artifacts import write_json
from graphrag_engine.common.models import ChunkRecord, DocumentRecord
from graphrag_engine.common.providers import HeuristicLLMProvider
from graphrag_engine.common.settings import Settings
from graphrag_engine.retrieval.service import HybridRetriever, cosine_similarity


class RetrievalRankingTests(unittest.TestCase):
    def test_mismatched_embeddings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Embedding dimensions differ"):
            cosine_similarity([1.0, 0.0], [1.0])

    def test_distinct_sections_and_synonyms_preserve_multiple_relevant_articles(self):
        with TemporaryDirectory() as temp:
            settings = Settings(data_dir=temp)
            doc = DocumentRecord(document_id="gdpr", name="GDPR", source_path="x", checksum="x")
            def chunk(cid, section, article, text):
                return ChunkRecord(chunk_id=cid, document_id="gdpr", section_id=section,
                                   article_ref=article, text=text)
            chunks = [
                chunk("access-1", "s1", "Article 15", "The right of access allows a data subject to obtain personal information."),
                chunk("access-2", "s1", "Article 15", "The data subject has a right of access to personal information."),
                chunk("rectify", "s2", "Article 16", "The right to rectification allows inaccurate personal information to be corrected."),
                chunk("noise", "s3", "Article 30", "The controller records processing operations for personal information."),
            ]
            write_json(settings.processed_data_path / "graph" / "graph_catalog.json", {
                "documents": [doc.model_dump()], "chunks": [c.model_dump() for c in chunks],
                "entities": [], "relations": [], "mentions": [],
            })
            retriever = HybridRetriever(settings, HeuristicLLMProvider(settings))
            hits = retriever.retrieve("GDPR rights of access and correction of inaccurate personal information", top_k=3)
            self.assertEqual(len({h.chunk.section_id for h in hits}), 3)
            self.assertTrue({"Article 15", "Article 16"}.issubset({h.chunk.article_ref for h in hits}))
            self.assertEqual([h.chunk.chunk_id for h in hits],
                             [h.chunk.chunk_id for h in retriever.retrieve("GDPR rights of access and correction of inaccurate personal information", top_k=3)])


if __name__ == "__main__":
    unittest.main()
