"""Create a source-linked packet for an independent legal reviewer; does not submit it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


KNOWN_ISSUES = {
    "t01": "The answer mentions exceptions, but the current reference lists only Article 17(1); review Article 17(3).",
    "t03": "The answer mentions conditions, but the current reference lists only Article 17(1); review Article 17(2).",
    "d10": "Assess whether both expected articles are necessary and whether this is genuinely multi-hop.",
}
SOURCE_HASHES = {
    "32016R0679": "bd84e63f5b622b739a83389afc3b30d240f792bb88d8eb03a816c9a82b0c2499",
    "32022R2065": "04b688f2ea13fc0f0e0f615b6835608405ee848b17892d26a1b69dcf1bae71a0",
    "32024R1689": "bba630444b3278e881066774002a1d7824308934f49ccfa203e65be43692f55e",
}
PAGE_HINTS = {"d01": "43", "d02": "43", "d03": "45", "d04": "56", "d05": "60",
              "d06": "50", "d07": "51", "d08": "56–57", "d10": "43", "t01": "43–44",
              "t02": "59–60", "t03": "51–52", "t04": "53–54"}


def create_packet(dataset: Path) -> dict:
    raw = dataset.read_bytes()
    cases = json.loads(raw)
    entries = []
    for case in cases:
        meta = case["metadata"]
        entries.append({
            "case_id": case["case_id"], "split": meta["split"], "question": case["question"],
            "answerability": meta["answerability"], "draft_answer": meta["expected_answer"],
            "references": [{**ref, "reference_pdf_sha256": SOURCE_HASHES.get(ref.get("celex")),
                            "pdf_page_hint": PAGE_HINTS.get(case["case_id"])}
                           for ref in meta.get("references", [])],
            "known_issue": KNOWN_ISSUES.get(case["case_id"], ""),
            "review": {"verdict": "pending", "comments": "", "proposed_answer": "", "proposed_references": []},
        })
    return {
        "schema_version": 1,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "Original English Official Journal editions linked in each case, not current consolidated law.",
        "independent_review_status": "not_started",
        "reviewer": {"name": "", "qualifications": "", "independence_statement": "", "review_date": ""},
        "cases": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("configs/eval_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("data/cache/legal-review-packet.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing review packet: {args.output}")
    packet = create_packet(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Prepared {len(packet['cases'])} pending cases: {args.output}")
    print(f"Dataset SHA-256: {packet['dataset_sha256']}")


if __name__ == "__main__":
    main()
