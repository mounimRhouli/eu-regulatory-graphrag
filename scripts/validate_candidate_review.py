"""Check a returned candidate review for completeness; does not establish independence."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path


def validate(dataset: Path, packet: dict) -> dict[str, int]:
    raw = dataset.read_bytes()
    original = json.loads(raw)
    if not isinstance(packet, dict) or packet.get("schema_version") != 1 or packet.get("dataset_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Packet schema or dataset hash does not match")
    reviewer = packet.get("reviewer")
    required = ("name", "qualifications", "independence_statement", "review_date")
    if not isinstance(reviewer, dict) or any(not isinstance(reviewer.get(k), str) or not reviewer[k].strip() for k in required):
        raise ValueError("Reviewer identity, qualifications, independence statement and date are required")
    try:
        date.fromisoformat(reviewer["review_date"])
    except ValueError as exc:
        raise ValueError("Review date must use YYYY-MM-DD") from exc
    originals = original.get("cases", [])
    if not isinstance(originals, list) or not originals:
        raise ValueError("Dataset cases missing")
    expected = {case["case_id"]: case for case in originals}
    if len(expected) != len(originals):
        raise ValueError("Duplicate dataset IDs")
    entries = packet.get("cases")
    if not isinstance(entries, list):
        raise ValueError("Packet cases missing")
    seen, counts = set(), {"approve": 0, "revise": 0, "uncertain": 0}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Case must be an object")
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or case_id not in expected or case_id in seen:
            raise ValueError("Unknown or duplicate case ID")
        seen.add(case_id)
        if any(entry.get(key) != value for key, value in expected[case_id].items()):
            raise ValueError(f"Original case content changed: {case_id}")
        review = entry.get("review")
        if not isinstance(review, dict) or review.get("verdict") not in counts:
            raise ValueError(f"Completed verdict required: {case_id}")
        verdict = review["verdict"]
        if verdict != "approve" and (not isinstance(review.get("comments"), str) or not review["comments"].strip()):
            raise ValueError(f"Comments required for {case_id}")
        counts[verdict] += 1
    if seen != set(expected):
        raise ValueError("Some cases are missing")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    try:
        counts = validate(args.dataset, json.loads(args.packet.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Review packet incomplete or invalid: {exc}") from exc
    print(json.dumps({"structure": "complete", "verdict_counts": counts,
                      "notice": "Identity, independence and legal correctness are not verified by this tool."}, indent=2))


if __name__ == "__main__":
    main()
