"""Prepare and score human reviews of an existing evaluation report.

Packet validation checks binding and completeness, not reviewer identity or legal correctness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def prepare(report_raw: bytes, dataset_raw: bytes) -> dict:
    report, dataset = json.loads(report_raw), json.loads(dataset_raw)
    if report.get("metadata", {}).get("dataset_sha256") != _sha(dataset_raw):
        raise ValueError("Evaluation report is not bound to this exact dataset")
    if not isinstance(dataset, list) or not isinstance(report.get("cases"), list):
        raise ValueError("Expected evaluation cases and dataset")
    dataset_by_id = {row["case_id"]: row for row in dataset}
    if len(dataset_by_id) != len(dataset):
        raise ValueError("Duplicate dataset case IDs")
    cases, seen = [], set()
    for result in report["cases"]:
        key = (result["case_id"], result["approach"])
        if key in seen or key[0] not in dataset_by_id:
            raise ValueError("Duplicate or unknown evaluation case")
        seen.add(key)
        source_case = dataset_by_id[key[0]]
        response = result["response"]
        claims = response.get("claims", [])
        citation_pairs = [(i, cid) for i, claim in enumerate(claims) for cid in dict.fromkeys(claim.get("citation_ids", []))]
        cases.append({"case_id": key[0], "approach": key[1], "question": source_case["question"],
                      "expected": source_case["metadata"], "response": response,
                      "review": {"completeness": "pending", "refusal": "pending",
                                 "claims": [{"index": i, "verdict": "pending"} for i in range(len(claims))],
                                 "citations": [{"claim_index": i, "chunk_id": cid, "verdict": "pending"} for i, cid in citation_pairs],
                                 "comments": ""}})
    if not cases:
        raise ValueError("No evaluation cases")
    return {"schema_version": 1, "report_sha256": _sha(report_raw), "dataset_sha256": _sha(dataset_raw),
            "reviewer": {"name": "", "qualifications": "", "independence_statement": "", "review_date": ""},
            "cases": cases}


def score(report_raw: bytes, dataset_raw: bytes, packet: dict) -> dict:
    original = prepare(report_raw, dataset_raw)
    if packet.get("schema_version") != 1 or packet.get("report_sha256") != original["report_sha256"] or packet.get("dataset_sha256") != original["dataset_sha256"]:
        raise ValueError("Review packet does not match report and dataset")
    reviewer = packet.get("reviewer", {})
    if any(not isinstance(reviewer.get(k), str) or not reviewer[k].strip() for k in ("name", "qualifications", "independence_statement", "review_date")):
        raise ValueError("Reviewer details required")
    try:
        date.fromisoformat(reviewer["review_date"])
    except ValueError as exc:
        raise ValueError("Review date must use YYYY-MM-DD") from exc
    entries = packet.get("cases")
    if not isinstance(entries, list) or len(entries) != len(original["cases"]):
        raise ValueError("Review case count mismatch")
    totals = {}
    for expected, actual in zip(original["cases"], entries):
        if not isinstance(actual, dict) or {k: v for k, v in actual.items() if k != "review"} != {k: v for k, v in expected.items() if k != "review"}:
            raise ValueError("Case content or order changed")
        review = actual.get("review", {})
        approach = expected["approach"]
        counts = totals.setdefault(approach, {"answerable_complete": 0, "answerable_incomplete": 0, "answerable_uncertain": 0,
            "refusal_appropriate": 0, "refusal_inappropriate": 0, "refusal_uncertain": 0,
            "claims_supported": 0, "claims_unsupported": 0, "claims_uncertain": 0,
            "citations_correct": 0, "citations_incorrect": 0, "citations_uncertain": 0})
        answerability = expected["expected"].get("answerability")
        completeness, refusal = review.get("completeness"), review.get("refusal")
        if answerability == "answerable":
            if completeness not in {"complete", "incomplete", "uncertain"} or refusal != "not_applicable":
                raise ValueError("Answerable case needs completeness and not_applicable refusal")
            counts["answerable_" + completeness] += 1
        elif answerability == "abstain_or_clarify":
            if refusal not in {"appropriate", "inappropriate", "uncertain"} or completeness != "not_applicable":
                raise ValueError("Abstention case needs refusal and not_applicable completeness")
            counts["refusal_" + refusal] += 1
        else:
            raise ValueError("Invalid answerability")
        for name, valid, prefix, id_keys in (("claims", {"supported", "unsupported", "uncertain"}, "claims_", ("index",)),
                                              ("citations", {"correct", "incorrect", "uncertain"}, "citations_", ("claim_index", "chunk_id"))):
            reviewed = review.get(name)
            expected_ids = [tuple(item[key] for key in id_keys) for item in expected["review"][name]]
            if not isinstance(reviewed, list) or [tuple(item.get(key) for key in id_keys) for item in reviewed if isinstance(item, dict)] != expected_ids or len(reviewed) != len(expected_ids):
                raise ValueError(f"Review {name} IDs do not match")
            for item in reviewed:
                verdict = item.get("verdict")
                if verdict not in valid:
                    raise ValueError(f"Incomplete {name} verdict")
                counts[prefix + verdict] += 1
    rates = {}
    for approach, counts in totals.items():
        def ratio(numerator: str, denominator: tuple[str, str]) -> float | None:
            total = sum(counts[name] for name in denominator)
            return counts[numerator] / total if total else None
        rates[approach] = {
            "unsupported_claim_rate": ratio("claims_unsupported", ("claims_supported", "claims_unsupported")),
            "citation_correctness_rate": ratio("citations_correct", ("citations_correct", "citations_incorrect")),
            "answer_complete_rate": ratio("answerable_complete", ("answerable_complete", "answerable_incomplete")),
            "appropriate_refusal_rate": ratio("refusal_appropriate", ("refusal_appropriate", "refusal_inappropriate")),
        }
    return {"report_sha256": original["report_sha256"], "dataset_sha256": original["dataset_sha256"],
            "review_packet_sha256": _sha(json.dumps(packet, sort_keys=True, ensure_ascii=False).encode()),
            "counts_by_approach": totals, "rates_by_approach": rates,
            "notice": "Human annotations supplied; reviewer identity, independence, legal correctness and dataset quality are not verified."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report_raw, dataset_raw = args.report.read_bytes(), args.dataset.read_bytes()
    if args.action == "prepare":
        result, target = prepare(report_raw, dataset_raw), args.packet
    else:
        if args.output is None:
            parser.error("--output is required when scoring")
        result, target = score(report_raw, dataset_raw, json.loads(args.packet.read_text(encoding="utf-8"))), args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Wrote {args.action} output to {target}")


if __name__ == "__main__":
    main()
