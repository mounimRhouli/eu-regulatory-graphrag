from __future__ import annotations

import unittest

from graphrag_engine.common.models import DocumentRecord
from graphrag_engine.ingestion.parser import split_into_sections


class ParserTests(unittest.TestCase):
    def test_reference_ending_semicolon_is_not_heading_and_pages_stop_at_last_content(self):
        document = DocumentRecord(document_id="d", name="x", source_path="x", checksum="x", page_count=2)
        sections = split_into_sections(document, [
            "Article 10\nRules\nA reference to\nArticle 13;\n(e) further text.",
            "Article 11\nNext rule\nMore text.",
        ])
        self.assertEqual([s.article_ref for s in sections], ["Article 10", "Article 11"])
        self.assertIn("Article 13;", sections[0].text)
        self.assertEqual(sections[0].page_end, 1)
        self.assertEqual(sections[1].page_start, 2)

    def test_split_into_sections_normalizes_ocr_style_headings(self) -> None:
        document = DocumentRecord(
            document_id="doc-1",
            name="sample",
            source_path="sample.pdf",
            checksum="sha-1",
            page_count=2,
        )
        pages = [
            "\n".join(
                [
                    "Preamble line",
                    "Ar ticle 13",
                    "Information to be provided",
                    "The controller shall provide information.",
                ]
            ),
            "\n".join(
                [
                    "Section 2",
                    "Rectification and erasure",
                    "Ar ticle 16",
                    "Right to rectification",
                ]
            ),
        ]

        sections = split_into_sections(document, pages)

        self.assertGreaterEqual(len(sections), 3)
        self.assertEqual(sections[1].title, "Article 13")
        self.assertEqual(sections[1].article_ref, "Article 13")
        self.assertEqual(sections[-1].title, "Article 16")

    def test_body_references_do_not_become_fake_headings(self) -> None:
        document = DocumentRecord(
            document_id="doc-2",
            name="sample-2",
            source_path="sample-2.pdf",
            checksum="sha-2",
            page_count=1,
        )
        pages = [
            "\n".join(
                [
                    "Preamble text",
                    "Article 8(1) of the Charter of Fundamental Rights provides for protection.",
                    "Article 16(1) TFEU also mentions personal data protection.",
                    "Chapter I",
                    "General provisions",
                ]
            )
        ]

        sections = split_into_sections(document, pages)

        self.assertEqual(sections[0].title, "Preamble")
        self.assertEqual(sections[1].title, "Chapter I")


if __name__ == "__main__":
    unittest.main()
