"""Create a pending independent-review packet for claim-screening draft examples."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("configs/claim_screening_draft.json"))
    parser.add_argument("--output", type=Path, default=Path("data/cache/claim-screening-review-packet.json"))
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    dataset = json.loads(raw)
    if dataset.get("status") != "provisional_not_independently_reviewed":
        raise ValueError("Expected the provisional claim dataset")
    packet = {"schema_version": 1, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
              "independent_review_status": "not_started", "scope": dataset.get("scope"),
              "reviewer": {"name": "", "qualifications": "", "independence_statement": "", "review_date": ""},
              "cases": [{**case, "review": {"verdict": "pending", "comments": "", "corrected_label": "",
                                                 "corrected_passage": "", "additional_references": []}}
                        for case in dataset["cases"]]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(packet, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Prepared {len(packet['cases'])} pending claim cases: {args.output}")


if __name__ == "__main__":
    main()
