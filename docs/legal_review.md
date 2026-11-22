# Independent legal review packet

No independent legal review has been completed. A source check performed during project development is documented in [the baseline](baselines/2026-11-22-dev.md); it is not legal sign-off. Do not change case `review_status` based on automated checks or this packet.

Create a packet from the repository root:

```powershell
python scripts/prepare_legal_review.py
```

The resulting `data/cache/legal-review-packet.json` contains the dataset SHA-256, questions, draft answers, cited official sources, known issues, and empty fields for a reviewer. The script refuses to overwrite an existing packet. The cache directory is ignored by Git. The packet is not sent anywhere automatically. To prepare another copy, use `--output` with a new filename.

Provide it to a qualified reviewer who was not responsible for drafting or tuning the benchmark. Ask them to identify their qualifications, state their independence and review date, and for every case record **approve**, **revise**, or **uncertain**, comments, corrected expected answers and exact source provisions. These fields record the reviewer's attestation; the software cannot verify their identity or qualifications. Retain the completed packet and reviewed dataset version securely. Do not include private reviewer information in a public repository without their consent.

The review scope is the *original English Official Journal editions* identified in the references and the baseline's source hashes. They are not necessarily current consolidated law. For use as current legal information, commission a separate review against the applicable consolidated text, amendments, dates, and jurisdiction. In particular, review the missing references to GDPR Article 17(3) in `t01` and DSA Article 17(2) in `t03`; review whether `d10` truly requires both articles and warrants a multi-hop label. `d09` is an out-of-corpus question and `t05` is ambiguous, so neither has a supporting legal passage.

Keep test cases out of engineering tuning. This packet contains both development and held-out cases because the reviewer must assess all annotations; share the test portion only with the independent reviewer and avoid running the test questions during development. The test split is already visible in the repository and is not a secret independent benchmark. After review, make corrections in a new version, record reviewer approval and source edition separately, then consider a fresh independent test set.

## Check a returned packet

Run `python scripts/validate_legal_review.py path/to/completed-packet.json` against the exact dataset used to prepare it. The tool checks the dataset hash, original case and reference content, reviewer-supplied fields, and that every case has an approve, revise, or uncertain decision. Non-approval decisions need comments. It does not modify the dataset, verify the reviewer’s identity or independence, or decide legal correctness. A structurally complete packet with revisions or uncertainty is not an approved benchmark. Review changes separately before applying them.
