"""Validate completeness and dataset binding of a returned review packet.

This checks structure only; it cannot establish reviewer identity or independence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path


def validate_review(dataset: Path, packet: dict) -> dict[str, int]:
    raw = dataset.read_bytes()
    cases = json.loads(raw)
    if not isinstance(packet, dict) or packet.get("schema_version") != 1:
        raise ValueError("Unsupported or missing packet schema")
    if packet.get("dataset_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Packet does not match the current dataset")
    reviewer = packet.get("reviewer")
    if not isinstance(reviewer, dict) or any(not isinstance(reviewer.get(key), str) or not reviewer[key].strip()
            for key in ("name", "qualifications", "independence_statement", "review_date")):
        raise ValueError("Reviewer name, qualifications, independence statement and review date are required")
    try:
        date.fromisoformat(reviewer["review_date"])
    except ValueError as exc:
        raise ValueError("Review date must use YYYY-MM-DD") from exc
    entries = packet.get("cases")
    if not isinstance(entries, list):
        raise ValueError("Packet cases must be a list")
    originals = {case["case_id"]: case for case in cases}
    if len(originals) != len(cases):
        raise ValueError("Dataset has duplicate case IDs")
    seen: set[str] = set()
    counts = {"approve": 0, "revise": 0, "uncertain": 0}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each case must be an object")
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or case_id not in originals or case_id in seen:
            raise ValueError("Unknown or duplicate case ID")
        seen.add(case_id)
        original = originals[case_id]
        meta = original["metadata"]
        if (entry.get("question") != original["question"] or entry.get("draft_answer") != meta["expected_answer"]
                or entry.get("split") != meta["split"] or entry.get("answerability") != meta["answerability"]):
            raise ValueError(f"Original case content was changed: {case_id}")
        refs = entry.get("references")
        expected_refs = meta.get("references", [])
        if not isinstance(refs, list) or len(refs) != len(expected_refs):
            raise ValueError(f"Original references were changed: {case_id}")
        for actual, expected in zip(refs, expected_refs):
            if not isinstance(actual, dict) or any(actual.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Original references were changed: {case_id}")
        review = entry.get("review")
        if not isinstance(review, dict) or review.get("verdict") not in counts:
            raise ValueError(f"Case requires approve, revise or uncertain verdict: {case_id}")
        verdict = review["verdict"]
        if verdict != "approve" and (not isinstance(review.get("comments"), str) or not review["comments"].strip()):
            raise ValueError(f"Revised or uncertain cases require comments: {case_id}")
        counts[verdict] += 1
    if seen != set(originals):
        raise ValueError("Packet does not contain all dataset cases")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("configs/eval_cases.json"))
    args = parser.parse_args()
    try:
        counts = validate_review(args.dataset, json.loads(args.packet.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Review packet incomplete or invalid: {exc}") from exc
    print(json.dumps({"structure": "complete", "verdict_counts": counts,
                      "notice": "Identity, independence and legal correctness are not verified by this tool."}, indent=2))


if __name__ == "__main__":
    main()
