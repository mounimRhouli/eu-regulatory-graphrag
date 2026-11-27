# Fresh benchmark candidate — review required

`configs/fresh_benchmark_candidate.json` is a **draft**, not a reviewed final benchmark. It contains 17 new questions without explicit article numbers: six direct provision questions, four exception/condition questions, two cross-regulation comparisons, two cross-reference questions, two out-of-corpus questions and one ambiguous question. Several concern provisions also present in the development set, so they are not independent by source or topic. The questions and draft labels are visible in this public repository, so they are not a blinded or secret holdout.

The candidate was not run against the system during this change. References point to original English Official Journal editions, not necessarily current law. The tool verifies structural properties and exact duplicate questions, not semantic duplication, paragraph accuracy, legal applicability, completeness, or reviewer qualifications.

Create a reviewer packet from the repository root:

```powershell
python scripts/prepare_benchmark_review.py
```

The packet is created locally under `data/cache/fresh-benchmark-review-packet.json` and is not sent or committed automatically. It includes draft answers and references and has no reviewer recorded. Ask an independent qualified reviewer to check each question, draft answer, expected provisions and exceptions, and classify cases as approve, revise or uncertain. Do not use these questions for model selection or retrieval tuning. After review, check a returned packet with:

```powershell
python scripts/validate_candidate_review.py path/to/completed-packet.json --dataset configs/fresh_benchmark_candidate.json
```

This checks dataset binding and form completeness, not the reviewer's identity, independence or legal correctness. Do not automatically mark the original candidate reviewed or apply proposed edits. Keep reviewer identities private unless they consent to publication. After review and correction, commission a separate independently authored, privately held final set and record exact source versions and a frozen code/configuration before final evaluation. The existing evaluator intentionally does not accept this candidate as its default dataset.

For the separate source-linked claim-screening draft, create a packet with `python scripts/prepare_claim_review.py`. Check a returned claim review with `python scripts/validate_candidate_review.py path/to/completed-claim-review.json --dataset configs/claim_screening_draft.json`. Its initial evaluation is exploratory and does not calibrate the model threshold.

## Protecting a future private holdout

`data/private/` is ignored by Git for locally held private benchmark material and reviewer information. Ignoring a path is not encryption or an access control: restrict filesystem and backup access, and check `git status` and `git check-ignore` before sharing. Do not put private cases or reviewer identities into logs, reports intended for publication, issues, or commits. Keep a frozen copy of the system and configuration before independent evaluation. The current public candidate and existing test split are not a private holdout.
