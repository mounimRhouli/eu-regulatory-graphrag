"""Measure claim-screening behavior against explicitly provisional draft labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
from pathlib import Path

from graphrag_engine.generation.verification import LocalNliVerifier, MODEL_ID, MODEL_REVISION

try:
    from .validate_candidate_review import validate as validate_review_packet
except ImportError:  # Direct invocation as a script.
    from validate_candidate_review import validate as validate_review_packet


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """Two-sided 95% Wilson interval for a binomial proportion."""
    if not total:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def evaluate(payload: dict, verifier) -> dict:
    if payload.get("schema_version") != 1 or payload.get("status") != "provisional_not_independently_reviewed":
        raise ValueError("Expected an explicitly provisional claim-screening dataset")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("At least one draft case is required")
    results, seen, categories = [], set(), {}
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
        category = case.get("category", "unspecified")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Invalid category: {case_id}")
        group = categories.setdefault(category, {"total": 0, "unavailable": 0, "unsupported_screened": 0, "unsupported_accepted": 0})
        group["total"] += 1
        group["unavailable"] += int(decision.status == "unavailable")
        if label == "unsupported" and decision.status != "unavailable":
            group["unsupported_screened"] += 1
            group["unsupported_accepted"] += int(decision.status == "model_supported")
        results.append({"case_id": case_id, "provisional_label": label, "decision": decision.status,
                        "entailment_score": decision.entailment_score})
    denominator = summary["unsupported_screened"]
    summary["provisional_false_acceptance_rate"] = summary["unsupported_accepted"] / denominator if denominator else None
    summary["provisional_false_acceptance_wilson_95"] = wilson_interval(summary["unsupported_accepted"], denominator)
    supported = summary["supported_screened"]
    summary["provisional_supported_rejection_rate"] = summary["supported_rejected"] / supported if supported else None
    summary["unavailable_rate"] = summary["unavailable"] / len(cases)
    return {"review_status": "provisional_not_independently_reviewed", "summary": summary, "categories": categories, "cases": results}


def approved_packet_hash(dataset: Path, path: Path) -> str:
    packet_raw = path.read_bytes()
    packet = json.loads(packet_raw)
    counts = validate_review_packet(dataset, packet)
    if counts["revise"] or counts["uncertain"]:
        raise ValueError("All cases must be approved; revise the dataset and obtain a new review before evaluation")
    for entry in packet["cases"]:
        review = entry["review"]
        if any(review.get(key) for key in ("corrected_label", "corrected_passage", "additional_references")):
            raise ValueError("Approved case contains proposed corrections; reconcile and review it again")
    return hashlib.sha256(packet_raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("configs/claim_screening_draft.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/cache/claim-verifier/nli-deberta-v3-small"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--review-packet", type=Path, help="Completed packet; every case must be approved")
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    packet_hash = None
    if args.review_packet:
        packet_hash = approved_packet_hash(args.dataset, args.review_packet)
    result = evaluate(json.loads(raw), LocalNliVerifier(args.model_dir, threshold=args.threshold))
    result["metadata"] = {"dataset_sha256": hashlib.sha256(raw).hexdigest(), "model": MODEL_ID,
                          "model_revision": MODEL_REVISION, "threshold": args.threshold, "review_packet_sha256": packet_hash,
                          "notice": "Review identity, independence and legal correctness cannot be verified by this tool; threshold is not automatically calibrated."}
    output = args.output or Path("data/cache") / f"claim-screening-{uuid.uuid4().hex}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"output": str(output), **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
