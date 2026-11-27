import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graphrag_engine.common.models import ChunkRecord, RetrievalHit
from graphrag_engine.common.providers import HeuristicLLMProvider
from graphrag_engine.common.settings import Settings
from graphrag_engine.generation.service import AnswerGenerator
from graphrag_engine.ingestion.parser import parse_document


class ProvenanceTests(unittest.TestCase):
    def test_metadata_is_assigned_only_for_exact_source_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.txt"
            path.write_text("sample source", encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict("graphrag_engine.ingestion.parser.KNOWN_SOURCES", {digest: ("https://eur-lex.europa.eu/eli/test", "test edition")}):
                doc, _ = parse_document(path)
                self.assertEqual(doc.metadata["source_sha256"], digest)
                self.assertEqual(doc.metadata["edition"], "test edition")
                path.write_text("changed source", encoding="utf-8")
                changed, _ = parse_document(path)
                self.assertNotIn("source_url", changed.metadata)

    def test_citation_includes_document_provenance(self):
        chunk = ChunkRecord(chunk_id="c", document_id="d", section_id="s", text="The controller confirms personal data access.")
        hit = RetrievalHit(chunk=chunk, document_name="GDPR", document_metadata={
            "source_url": "https://eur-lex.europa.eu/eli/test", "edition": "original", "source_sha256": "abcd"})
        response = AnswerGenerator(HeuristicLLMProvider(Settings())).generate("What access does the controller confirm?", [hit], [], sufficient=True)
        self.assertEqual(response.citations[0].source_sha256, "abcd")
        self.assertEqual(response.citations[0].source_edition, "original")
        self.assertEqual(response.citations[0].source_url, "https://eur-lex.europa.eu/eli/test")
        self.assertEqual(response.citations[0].page_span_scope, "section")


if __name__ == "__main__":
    unittest.main()
