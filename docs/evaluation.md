# Provisional evaluation dataset

`configs/eval_cases.json` contains distinct, manually drafted cases against the original adopted English texts linked in each reference. These are not independently reviewed legal annotations and are not a production benchmark. Every case is marked `provisional`; a qualified reviewer must verify each question, answer, paragraph, and applicability before results are used as evidence of legal accuracy. The passage summaries are paraphrases, not source quotations. Later amendments and applicability dates are outside this initial dataset.

The development split is the default. Reserve the test split for final comparisons after retrieval and prompts are fixed; it is committed and visible, so it is not a secret or independent external test set. Its separation is by question, not by legal source or article. Add new independently authored questions and expert review before drawing strong conclusions. The initial set includes direct, cross-reference, multi-hop, ambiguous and out-of-corpus questions, all provisional.

## Run

Install the project (`python -m pip install -e ".[dev]"`), put the corresponding original official texts in `data/raw`, then run `graphrag-engine ingest`, `graphrag-engine extract` and `graphrag-engine build-graph`. Run `graphrag-engine run-eval` for development or `graphrag-engine run-eval --split test` for held-out questions. Verify the corpus edition and document labels match the dataset before running. An empty corpus fails instead of reporting an artificial score.

The automatic metric is **article recall at 5**: the fraction of expected document-and-article pairs present in the first five returned citations, averaged over answerable cases. It does not check that a cited passage actually supports the answer, nor does it measure answer faithfulness, legal correctness, multi-hop reasoning, or abstention. Ambiguous and unanswerable cases have no automatic score; inspect the stored responses manually. The runtime may use a different provider for generation and retrieval; both are recorded. Results include a unique ID, split, timestamp, dataset SHA-256, canonical in-memory graph catalog SHA-256, recognized source-file hashes and editions, and retrieval settings. Record the code revision and exact model revisions separately.

Review procedure: independently compare each case against the linked official text, check the requested provision and paragraph, record reviewer identity/date and edition, and correct cases before setting `review_status` to `reviewed`. Do not infer that an automated score validates the answers. The legacy README benchmark describes a historical, different method and must not be compared to this metric.

See [the independent review packet instructions](legal_review.md). No independent review has yet been completed; model-based claim screening does not change that status.

For recognized multi-part questions, candidate citations are deduplicated and interleaved by per-part retrieval rank before the first-five metric is applied. This is a pooled ranking across separate searches and is not directly comparable to a single-query top-five result; evaluate per-part evidence and completeness separately. Coverage entries reflect the presence of excerpts or model-screened claims, not legal correctness.
