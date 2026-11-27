# Claim screening: initial technical check

On 23 November 2026, the pinned `cross-encoder/nli-deberta-v3-small` quantized ONNX model was run locally on eight **synthetic**, short English premise–claim pairs. Two supported paraphrases received `model_supported`; six changes involving negation, a changed deadline, an unsupported unconditional right, and an invented obligation did not. This is a smoke check, not an independent evaluation, legal review, statistical accuracy estimate, or threshold calibration.

An end-to-end synthetic check supplied the same valid quotation for two opposite claims. The supported paraphrase was returned as `model_supported`; the contradictory claim was withheld and the response fell back to a source excerpt. Missing assets, invalid quotations and contexts over the 512-token limit fail closed in tests. The verifier checks the full supplied chunk, but important legal qualifications can be outside that chunk.

The model, fixed 0.90 threshold and label mappings are described in [grounded answers](grounded_answers.md). The original model card reports training on general SNLI and MultiNLI, not validation against this project's EU legal corpus. A qualified independent reviewer must annotate a broader set of true, false, unsupported, compound and exception-sensitive claims, with full source context. Measure false acceptances as well as rejections before relying on the classifier. No held-out project test questions were used in these checks.

## Provisional source-linked draft

`configs/claim_screening_draft.json` contains twelve draft claim–passage pairs derived from the original GDPR, AI Act, and DSA editions. Each includes a source locator, a provisional supported/unsupported label, and an issue category. The excerpts are partial and all labels require independent review; this is not a validated legal test set. Generate a reviewer packet with `python scripts/prepare_claim_review.py` (it is written locally and not sent). Run `python scripts/evaluate_claim_screening.py` to record a uniquely named local report with supported rejections, unsupported acceptances, unavailable cases, model revision, threshold, and dataset hash. Unavailable cases are excluded from the screened-case denominators.

The initial local run on 23 November 2026 screened four provisionally supported and eight provisionally unsupported examples: zero supported examples were rejected, zero unsupported examples were accepted, and none were unavailable. This is a tiny hand-written draft with unreviewed labels; 0/8 is not evidence of a reliable false-acceptance rate. The 0.90 threshold was not recalibrated. The original QA held-out split was not run.

## Interpreting the report

The evaluator reports unsupported-claim false acceptance among available cases, a two-sided 95% Wilson interval, supported-claim rejection, unavailable-case rate, and counts by issue category. The interval only describes sampling uncertainty under binomial assumptions: it does not correct provisional labels, selection bias, dependence between similar examples, or lack of legal review. With small datasets the interval will be wide. Unavailable cases are reported separately and must not be treated as either correct or incorrect decisions.

A reviewer should assess each claim using the complete provision, relevant cross-references, and the version and date in scope, not just the excerpt. The existing dataset is public, provisional, and unsuitable for final threshold selection. Commission separate independently reviewed development and private final sets; freeze the model and threshold before opening the final set. Record the number of cases per category and keep reviewer identity and private cases out of the repository unless explicitly authorized.

## Testing a reviewer-approved development set

After receiving a completed packet, run `python scripts/evaluate_claim_screening.py --dataset path/to/development.json --review-packet path/to/review.json --threshold 0.90`. The command checks the packet is bound to that exact dataset and all cases have approve verdicts. It records the packet hash, never the reviewer's identity, and refuses cases marked revise or uncertain. Update cases and obtain a fresh review before evaluating them. The tool cannot verify reviewer identity, independence, qualifications or the legal correctness of the review. The dataset and report retain provisional labels; an attached packet does not turn the data into independently verified ground truth.

Thresholds may be explored on the reviewed development set, recording false-acceptance, supported-rejection and unavailable counts with uncertainty. Freeze the chosen threshold before running a separately authored and independently reviewed private test set. Threshold selection and independence are procedural controls, not enforced by the evaluator, and the current twelve public cases are inadequate for calibration.
