# Retrieval and source provenance

The default `GRAPH_RAG_GRAPH_RETRIEVAL_BACKEND=local` ranks local catalog chunks using lexical, vector, metadata and graph signals. The lexical signal weights rarer words more heavily and normalizes a small number of synonyms; results are diversified by section. The explicit `baseline` mode remains vector-only. These are heuristics, not evidence that a retrieved passage supports an answer.

For optional database-backed graph expansion, start Neo4j, build the graph, and set:

```powershell
$env:GRAPH_RAG_MODEL_BACKEND = 'heuristic'
$env:GRAPH_RAG_GRAPH_RETRIEVAL_BACKEND = 'neo4j'
python -m graphrag_engine.cli.main build-graph
python -m graphrag_engine.cli.main query "What does GDPR Article 15 say about access?"
```

This mode retrieves outgoing `RELATES` edges from Neo4j in bounded hops (zero to three; at most 20,000 edges per hop) and scores only relationships also present with matching endpoints in the local catalog. Entity matching, direct mention evidence, vector search, lexical ranking, and final scoring still use the local catalog; this is not Neo4j vector search. A marker records the catalog fingerprint at the last completed load. Retrieval rejects a missing or mismatched marker and database errors, rather than silently switching to local graph traversal. The marker does not detect later manual changes to the database. Rebuild after changing the corpus. The loader uses merges and does not delete stale database nodes or edges; they are filtered against the local catalog for this retrieval mode.

Citations include a source SHA-256 when the corpus has been rebuilt with this version. An official URL and edition are attached only to files whose complete bytes match one of the three recognized original-edition hashes. Unknown files are not assigned an edition. Original Official Journal editions may not reflect current consolidated law. After re-ingestion, unambiguous exact chunk matches can have narrower page spans; ambiguous matches retain section-level spans. Text files may use synthetic page numbers.

The runtime reuses a retriever while its graph catalog file size and modification timestamp are unchanged; this avoids re-embedding all chunks on each query in one process. It reloads on catalog changes. An optional persistent cache is described below. Embedding provider errors now fail rather than silently changing to different embeddings. If local optional dependencies are entirely absent, the existing local mode still uses heuristic embeddings and the readiness endpoint reports this; use the explicit `heuristic` backend for reproducible lightweight runs. Remote model code is disabled by default.

On 22 November 2026, after ranking changes and a graph rebuild, the small provisional development set produced article recall at five of 1.0 for hybrid in both local and Neo4j modes, versus 0.2222 for the heuristic vector baseline. The Neo4j run ID is `eval_5d0de4fa576344e2a2af052900627cd5`; it used the heuristic provider and the original PDFs recorded in [the baseline](baselines/2026-11-22-dev.md). These nine answerable cases were used during tuning, most explicitly name the article, and the held-out set was not run. Article recall does not measure answer correctness or show that graph traversal caused an improvement. The two-article case found both articles but returned only one extractive claim; it is not a complete answer.

## Graph ablation on development cases

Run `python -m graphrag_engine.cli.main run-eval --split dev` with an explicitly configured provider and backend. The report compares `baseline` (vector only), `hybrid_no_graph` (vector, lexical and metadata signals, with graph expansion disabled), and `hybrid` (the same hybrid signals plus graph traversal). Reports include end-to-end elapsed time, including generation; modes run in a fixed order, so caching and ordering affect timing. They are not controlled latency or cost measurements.

On 27 November 2026 a local heuristic-provider run (`eval_4baa12d08e4c4ef3b62eb799db2173b8`) returned article recall at five of 0.2222 for baseline and 1.0 for both hybrid variants on nine answerable cases. The tenth development case was excluded from recall because it is unanswerable. This tuned, provisional dataset does not demonstrate a graph benefit, validate legal answers, or estimate generalization. The independent private final benchmark remains to be commissioned and reviewed.

## Optional persistent embedding cache

Set `GRAPH_RAG_EMBEDDING_CACHE_REVISION` to an immutable model revision or deployment fingerprint to enable caching corpus embeddings under `data/cache/embeddings/`. The cache key combines this revision, hashed provider description and configuration, and the source text hash; changed text, provider configuration or revision produces new entries. Query embeddings are not cached. Invalid cache files are recomputed.

The operator must change the revision whenever model weights, preprocessing, a remote deployment, or embedding behavior changes; provider model names alone can be mutable. The project cannot independently verify that a remote model is immutable. Cached vectors can reveal information about source documents and are not authenticated or encrypted: restrict access and remove the cache when no longer needed. Cache files are ignored by Git.

## Rebuilt local corpus and integration check

On 28 November 2026 the three original PDFs were re-ingested and the local catalog rebuilt with the page-range metadata (3 documents, 1,075 chunks). Existing generated artifacts were backed up locally before rebuilding. A GDPR Article 16 query returned an Article 16 candidate with chunk-level page span 43?43. The Neo4j integration test also passed against a separate disposable `neo4j:5.25-community` container. The rebuilt catalog was not loaded into the project's Neo4j database; rebuild the database before choosing its graph backend.

A new heuristic-provider development run (`eval_dc566b677ee2475e92d1be79a1876ce9`) yielded article recall at five of 0.2222 for vector-only, and 1.0 for each hybrid variant, on the same nine answerable tuned cases. These figures are provisional and do not establish graph benefit or legal accuracy. The test split was not run.
