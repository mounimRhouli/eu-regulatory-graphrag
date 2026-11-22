from __future__ import annotations

import json
import re
from pathlib import Path
from graphrag_engine.common.models import EvaluationCase


def load_cases(path: Path, *, split: str = "dev") -> list[EvaluationCase]:
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    validate_cases(rows)
    return [EvaluationCase.model_validate(row) for row in rows if row["metadata"]["split"] == split]


def validate_cases(rows: object) -> None:
    if not isinstance(rows, list) or not rows:
        raise ValueError("dataset must be a non-empty list")
    ids, questions, splits = set(), set(), set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("metadata"), dict):
            raise ValueError("each case requires metadata")
        case_id, question, meta = row.get("case_id"), row.get("question"), row["metadata"]
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError(f"missing or duplicate case ID: {case_id}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{case_id}: question required")
        normalized = re.sub(r"\s+", " ", question.strip()).casefold()
        if normalized in questions:
            raise ValueError(f"{case_id}: duplicate question")
        ids.add(case_id); questions.add(normalized)
        if meta.get("split") not in {"dev", "test"}:
            raise ValueError(f"{case_id}: invalid split")
        splits.add(meta["split"])
        if meta.get("category") not in {"direct", "cross_reference", "multi_hop", "ambiguous", "unanswerable"}:
            raise ValueError(f"{case_id}: invalid category")
        if meta.get("answerability") not in {"answerable", "abstain_or_clarify"}:
            raise ValueError(f"{case_id}: invalid answerability")
        if not isinstance(meta.get("expected_answer"), str) or not meta["expected_answer"].strip():
            raise ValueError(f"{case_id}: expected answer required")
        if meta.get("review_status") not in {"provisional", "reviewed"}:
            raise ValueError(f"{case_id}: review status required")
        refs = meta.get("references")
        if not isinstance(refs, list) or (meta["answerability"] == "answerable" and not refs):
            raise ValueError(f"{case_id}: answerable cases require references")
        for ref in refs:
            if not isinstance(ref, dict) or any(not isinstance(ref.get(key), str) or not ref[key].strip() for key in
                    ("document", "celex", "article", "paragraph", "source_url", "supporting_passage_summary")):
                raise ValueError(f"{case_id}: incomplete reference")
            if not ref["source_url"].startswith("https://eur-lex.europa.eu/"):
                raise ValueError(f"{case_id}: expected EUR-Lex source")
    if splits != {"dev", "test"}:
        raise ValueError("both dev and test splits are required")
