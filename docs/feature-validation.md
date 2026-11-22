# Grounded answer feature: development validation

The baseline before these changes is recorded in [the development baseline](baselines/2026-11-22-dev.md). Following the parser rebuild and evidence/citation changes, development run `eval_77320c07f8f04f428468bd12fee9dc8e` used the same original PDF corpus and heuristic provider. The held-out test split was not run.

Article recall at five candidate citations was 0.2222 for the heuristic vector baseline and 0.8889 for hybrid. The earlier values were 0.1111 and 0.8889, respectively. These are small development measurements, not proof of answer quality or an isolated graph effect; retrieval and answer filtering are different stages. For the unanswerable development revenue question, the heuristic system returned an insufficient-evidence response with no claims. The two-article GDPR development question also abstained, because the required evidence did not reach the top five. This is preferable to inventing support, but remains a retrieval failure.

In the rebuilt AI Act catalog, the false Article 13 section on PDF pages 69–70 no longer appears; the actual Article 13 section remains on pages 59–60. The parser is still heuristic and other heading errors may remain. Manual spot checks of the DSA notice questions showed claim excerpts from DSA Article 16 rather than the similarly numbered AI Act article.

The test suite passed 29 tests. Live external model backends and Neo4j were not exercised. A quote match does not verify a claim's entailment or legal accuracy; see [grounded answers](grounded_answers.md). An independent legal review and broader evaluation remain necessary.
