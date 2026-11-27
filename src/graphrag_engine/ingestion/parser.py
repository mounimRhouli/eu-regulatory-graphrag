from __future__ import annotations

import hashlib
import re
from pathlib import Path

from graphrag_engine.common.hashing import stable_hash
from graphrag_engine.common.models import DocumentRecord, SectionRecord

try:
    from pypdf import PdfReader  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    PdfReader = None


ARTICLE_HEADING_RE = re.compile(r"^Article\s+\d+[A-Za-z-]*[.:]?$", re.IGNORECASE)
SECTION_HEADING_RE = re.compile(r"^(Chapter|Section|Title|Annex)\s+[A-Za-z0-9IVXLC-]+[.;:]?$", re.IGNORECASE)
HEADING_NORMALIZERS: tuple[tuple[str, str], ...] = (
    (r"\bA\s*r\s*t\s*i\s*c\s*l\s*e\b", "Article"),
    (r"\bAr\s*ticle\b", "Article"),
    (r"\bC\s*h\s*a\s*p\s*t\s*e\s*r\b", "Chapter"),
    (r"\bChapt\s*er\b", "Chapter"),
    (r"\bChap\s*ter\b", "Chapter"),
    (r"\bS\s*e\s*c\s*t\s*i\s*o\s*n\b", "Section"),
    (r"\bSec\s*tion\b", "Section"),
    (r"\bT\s*i\s*t\s*l\s*e\b", "Title"),
    (r"\bAnn\s*ex\b", "Annex"),
)

# Only identify an edition when the full source file matches the recorded bytes.
KNOWN_SOURCES = {
    "bd84e63f5b622b739a83389afc3b30d240f792bb88d8eb03a816c9a82b0c2499":
        ("https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng", "2016/679, original Official Journal text"),
    "04b688f2ea13fc0f0e0f615b6835608405ee848b17892d26a1b69dcf1bae71a0":
        ("https://eur-lex.europa.eu/eli/reg/2022/2065/oj/eng", "2022/2065, original Official Journal text"),
    "bba630444b3278e881066774002a1d7824308934f49ccfa203e65be43692f55e":
        ("https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng", "2024/1689, original Official Journal text"),
}


def _normalize_heading_line(line: str) -> str:
    normalized = re.sub(r"\s+", " ", line).strip()
    for pattern, replacement in HEADING_NORMALIZERS:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    return normalized


def _extract_heading(line: str) -> str | None:
    if ARTICLE_HEADING_RE.fullmatch(line):
        return re.sub(r"[.;:]+$", "", line).strip()
    if SECTION_HEADING_RE.fullmatch(line):
        return re.sub(r"[.;:]+$", "", line).strip()
    return None


def parse_document(path: Path) -> tuple[DocumentRecord, list[str]]:
    with path.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if path.suffix.lower() == ".pdf" and PdfReader is not None:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rough_pages = [page.strip() for page in text.split("\f")]
        if len(rough_pages) == 1:
            rough_pages = [text[index : index + 3000] for index in range(0, len(text), 3000)]
        pages = [page for page in rough_pages if page]

    joined = "\n".join(pages)
    metadata = {"suffix": path.suffix.lower(), "source_sha256": source_sha256}
    if source_sha256 in KNOWN_SOURCES:
        metadata["source_url"], metadata["edition"] = KNOWN_SOURCES[source_sha256]
    document = DocumentRecord(
        document_id=stable_hash(str(path.resolve()), prefix="doc"),
        name=path.stem,
        source_path=str(path.resolve()),
        checksum=stable_hash(joined, prefix="sha"),
        page_count=max(len(pages), 1),
        metadata=metadata,
    )
    return document, pages


def split_into_sections(document: DocumentRecord, pages: list[str]) -> list[SectionRecord]:
    sections: list[SectionRecord] = []
    current_title = "Preamble"
    current_lines: list[str] = []
    current_line_pages: list[int] = []
    current_article: str | None = None
    current_page = 1
    start_page = 1
    last_content_page = 1

    def flush() -> None:
        nonlocal current_lines, current_line_pages, current_title, current_article, start_page, last_content_page
        text = "\n".join(line for line in current_lines if line.strip()).strip()
        if not text:
            current_lines = []
            current_line_pages = []
            return
        # Ranges refer to whitespace-normalized section text, not raw PDF byte offsets.
        page_ranges = []
        offset = 0
        for line, page in zip(current_lines, current_line_pages):
            if offset:
                offset += 1
            end = offset + len(line)
            if page_ranges and page_ranges[-1]["page"] == page:
                page_ranges[-1]["end"] = end
            else:
                page_ranges.append({"page": page, "start": offset, "end": end})
            offset = end
        section_id = stable_hash(f"{document.document_id}:{current_title}:{start_page}", prefix="sec")
        sections.append(
            SectionRecord(
                section_id=section_id,
                document_id=document.document_id,
                title=current_title,
                article_ref=current_article,
                page_start=start_page,
                page_end=last_content_page,
                text=text,
                metadata={"normalized_page_ranges": page_ranges},
            )
        )
        current_lines = []
        current_line_pages = []

    for page_number, page_text in enumerate(pages, start=1):
        current_page = page_number
        for line in page_text.splitlines():
            line = _normalize_heading_line(line)
            if not line:
                continue
            heading = _extract_heading(line)
            if heading:
                flush()
                current_title = heading
                current_article = current_title if current_title.lower().startswith("article") else None
                start_page = page_number
            current_lines.append(line)
            current_line_pages.append(page_number)
            last_content_page = page_number

    flush()
    if not sections:
        sections.append(
            SectionRecord(
                section_id=stable_hash(document.document_id, prefix="sec"),
                document_id=document.document_id,
                title="Document",
                article_ref=None,
                page_start=1,
                page_end=document.page_count,
                text="\n".join(pages),
            )
        )
    return sections
