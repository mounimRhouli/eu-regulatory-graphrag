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

## Human review of evaluation responses

After an evaluation run, use `python scripts/answer_review.py prepare --report path/to/report.json --dataset path/to/dataset.json --packet data/private/answer-review.json` to prepare a local packet. A reviewer checks the entire response and evidence, assigns supported/unsupported/uncertain to each claim, correct/incorrect/uncertain to each claim-citation pair, completeness for answerable cases, and refusal appropriateness for abstention cases. Use `not_applicable` for the other case-level field. The report includes source excerpts and potentially sensitive details; keep the packet private.

Then run `python scripts/answer_review.py score --report path/to/report.json --dataset path/to/dataset.json --packet data/private/answer-review.json --output data/private/answer-scores.json`. The tool binds the packet to exact report and dataset bytes and checks completeness; it cannot verify reviewer identity, independence, or correctness. It reports counts and rates by approach. Uncertain judgments are counted separately and excluded from rate denominators; zero denominators give null. Results are only as trustworthy as the reviewed labels and benchmark design. Claim-citation correctness is assessed per claim and cited chunk, not for every retrieved candidate. Article recall remains in the original evaluation report.
