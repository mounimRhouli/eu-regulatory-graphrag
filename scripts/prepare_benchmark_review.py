"""Validate and prepare a fresh benchmark candidate for independent review.

This does not run the candidate against the system or approve the annotations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse


CATEGORIES = {"no_article", "exception", "cross_regulation", "cross_reference", "unanswerable", "ambiguous"}


def validate_candidate(payload: dict, existing_questions: list[str]) -> dict[str, int]:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1 or payload.get("status") != "draft_not_independently_reviewed" or payload.get("split") != "heldout_candidate":
        raise ValueError("Expected a provisional held-out candidate")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Candidate cases are required")
    known_questions = {re.sub(r"\s+", " ", q.strip()).casefold() for q in existing_questions}
    ids, categories = set(), set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Case must be an object")
        case_id, question = case.get("case_id"), case.get("question")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError("Duplicate or missing case ID")
        ids.add(case_id)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing question: {case_id}")
        normalized = re.sub(r"\s+", " ", question.strip()).casefold()
        if normalized in known_questions:
            raise ValueError(f"Duplicate question: {case_id}")
        known_questions.add(normalized)
        if re.search(r"\barticle\s+\d", question, re.IGNORECASE):
            raise ValueError(f"Candidate question gives an article number: {case_id}")
        category = case.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"Invalid category: {case_id}")
        categories.add(category)
        if case.get("review_status") != "provisional" or case.get("answerability") not in {"answerable", "abstain_or_clarify"}:
            raise ValueError(f"Invalid review or answerability status: {case_id}")
        if not isinstance(case.get("expected_answer"), str) or not case["expected_answer"].strip():
            raise ValueError(f"Missing draft answer: {case_id}")
        refs = case.get("references")
        if not isinstance(refs, list) or (case["answerability"] == "answerable" and not refs):
            raise ValueError(f"Missing references: {case_id}")
        for ref in refs:
            if not isinstance(ref, dict) or any(not isinstance(ref.get(key), str) or not ref[key].strip() for key in ("document", "celex", "article", "paragraph", "source_url")):
                raise ValueError(f"Incomplete reference: {case_id}")
            url = urlparse(ref["source_url"])
            if url.scheme != "https" or url.netloc != "eur-lex.europa.eu":
                raise ValueError(f"Reference must be an official EUR-Lex URL: {case_id}")
    if categories != CATEGORIES:
        raise ValueError("Candidate must cover all required question categories")
    return {category: sum(case["category"] == category for case in cases) for category in sorted(categories)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("configs/fresh_benchmark_candidate.json"))
    parser.add_argument("--existing", type=Path, default=Path("configs/eval_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("data/cache/fresh-benchmark-review-packet.json"))
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    payload = json.loads(raw)
    existing = json.loads(args.existing.read_text(encoding="utf-8"))
    counts = validate_candidate(payload, [row["question"] for row in existing])
    packet = {"schema_version": 1, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
              "independent_review_status": "not_started", "scope": payload["scope"],
              "reviewer": {"name": "", "qualifications": "", "independence_statement": "", "review_date": ""},
              "cases": [{**case, "review": {"verdict": "pending", "comments": "", "proposed_answer": "", "proposed_references": []}}
                        for case in payload["cases"]]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(packet, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "case_count": len(packet["cases"]), "categories": counts,
                      "review_status": "not_started"}, indent=2))


if __name__ == "__main__":
    main()
