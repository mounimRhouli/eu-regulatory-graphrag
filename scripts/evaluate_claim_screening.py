"""Measure claim-screening behavior against explicitly provisional draft labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from pathlib import Path

from graphrag_engine.generation.verification import LocalNliVerifier, MODEL_ID, MODEL_REVISION


def evaluate(payload: dict, verifier) -> dict:
    if payload.get("schema_version") != 1 or payload.get("status") != "provisional_not_independently_reviewed":
        raise ValueError("Expected an explicitly provisional claim-screening dataset")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("At least one draft case is required")
    results, seen = [], set()
    summary = {"supported_screened": 0, "supported_rejected": 0, "unsupported_screened": 0,
               "unsupported_accepted": 0, "unavailable": 0}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Case must be an object")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("Missing or duplicate case ID")
        seen.add(case_id)
        label = case.get("provisional_label")
        if label not in {"supported", "unsupported"} or case.get("review_status") != "provisional":
            raise ValueError(f"Invalid provisional label or review status: {case_id}")
        if not all(isinstance(case.get(key), str) and case[key].strip() for key in ("claim", "source_passage")):
            raise ValueError(f"Claim and source passage required: {case_id}")
        decision = verifier.verify(case["claim"], case["source_passage"])
        if decision.status not in {"model_supported", "contradicted", "insufficient", "unavailable"}:
            raise ValueError(f"Unexpected verifier status: {decision.status}")
        if decision.status == "unavailable":
            summary["unavailable"] += 1
        elif label == "supported":
            summary["supported_screened"] += 1
            summary["supported_rejected"] += int(decision.status != "model_supported")
        else:
            summary["unsupported_screened"] += 1
            summary["unsupported_accepted"] += int(decision.status == "model_supported")
        results.append({"case_id": case_id, "provisional_label": label, "decision": decision.status,
                        "entailment_score": decision.entailment_score})
    denominator = summary["unsupported_screened"]
    summary["provisional_false_acceptance_rate"] = summary["unsupported_accepted"] / denominator if denominator else None
    return {"review_status": "provisional_not_independently_reviewed", "summary": summary, "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("configs/claim_screening_draft.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/cache/claim-verifier/nli-deberta-v3-small"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    result = evaluate(json.loads(raw), LocalNliVerifier(args.model_dir))
    result["metadata"] = {"dataset_sha256": hashlib.sha256(raw).hexdigest(), "model": MODEL_ID,
                          "model_revision": MODEL_REVISION, "threshold": 0.9,
                          "notice": "Exploratory only; labels have not been independently reviewed or calibrated."}
    output = args.output or Path("data/cache") / f"claim-screening-{uuid.uuid4().hex}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"output": str(output), **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
