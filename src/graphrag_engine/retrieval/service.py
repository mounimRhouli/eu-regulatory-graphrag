from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from graphrag_engine.common.artifacts import fingerprint_json, read_json
from graphrag_engine.common.models import ChunkRecord, GraphPath, RetrievalHit
from graphrag_engine.common.providers import LLMProvider, tokenize
from graphrag_engine.common.settings import Settings

from .fusion import reciprocal_rank_fusion

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover
    GraphDatabase = None

DOCUMENT_NAME_MAP = {
    "celex 32016r0679 en txt": "GDPR",
    "celex 32022r2065 en txt": "Digital Services Act",
    "oj l 202401689 en txt": "AI Act",
}
ARTICLE_REF_RE = re.compile(r"\bArticle\s+\d+[A-Za-z-]*\b", flags=re.IGNORECASE)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "under",
    "what",
    "which",
    "can",
    "person",
    "their",
    "request",
    "gdpr",
    "dsa",
}

# Small, transparent terminology normalization; not a substitute for semantic search.
TERM_NORMALIZATION = {"correction": "rectification", "correct": "rectification", "corrected": "rectification"}
DOCUMENT_HINT_RULES: dict[str, tuple[tuple[str, float], ...]] = {
    "AI Act": (
        ("ai act", 1.0),
        ("high-risk ai", 0.95),
        ("high-risk systems", 0.9),
        ("ai systems", 0.7),
        ("provider", 0.55),
        ("deployer", 0.55),
        ("conformity assessment", 0.85),
        ("ce marking", 0.8),
        ("general-purpose ai", 0.8),
        ("gpaI", 0.8),
    ),
    "GDPR": (
        ("gdpr", 1.0),
        ("personal data", 0.9),
        ("data subject", 0.85),
        ("controller", 0.7),
        ("processor", 0.7),
        ("consent", 0.65),
        ("lawfulness of processing", 0.8),
    ),
    "Digital Services Act": (
        ("digital services act", 1.0),
        ("dsa", 1.0),
        ("online platform", 0.9),
        ("hosting service", 0.8),
        ("intermediary service", 0.8),
        ("search engine", 0.75),
        ("illegal content", 0.8),
    ),
}


@dataclass(slots=True)
class QuerySignals:
    normalized_question: str
    question_tokens: set[str]
    content_tokens: set[str]
    article_refs: set[str]
    document_hints: dict[str, float]
    matched_entity_scores: dict[str, float]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) != len(right):
        raise ValueError("Embedding dimensions differ; check the configured embedding provider and rebuild the index.")
    return sum(a * b for a, b in zip(left, right)) / (
        math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right)) or 1.0
    )


class HybridRetriever:
    def __init__(self, settings: Settings, provider: LLMProvider) -> None:
        self.settings = settings
        self.provider = provider
        self.graph_backend = settings.graph_retrieval_backend.lower().strip()
        if self.graph_backend not in {"local", "neo4j"}:
            raise ValueError("GRAPH_RAG_GRAPH_RETRIEVAL_BACKEND must be local or neo4j")
        self.catalog = self._load_catalog()
        self.chunk_by_id = {
            chunk["chunk_id"]: ChunkRecord.model_validate(chunk)
            for chunk in self.catalog.get("chunks", [])
        }
        self.document_name_by_id = {doc["document_id"]: doc["name"] for doc in self.catalog.get("documents", [])}
        self.document_metadata_by_id = {doc["document_id"]: doc.get("metadata", {}) for doc in self.catalog.get("documents", [])}
        self.document_label_by_id = {
            document_id: self._canonical_document_name(name)
            for document_id, name in self.document_name_by_id.items()
        }
        self.entities = self.catalog.get("entities", [])
        self.relations = self.catalog.get("relations", [])
        self.entity_by_id = {entity["entity_id"]: entity for entity in self.entities}
        self.chunk_ids_by_entity_id = self._build_chunk_mentions()
        self.chunk_search_text = {
            chunk_id: self._chunk_search_text(chunk)
            for chunk_id, chunk in self.chunk_by_id.items()
        }
        self.chunk_tokens = {
            chunk_id: self._content_tokens(self.chunk_search_text[chunk_id])
            for chunk_id in self.chunk_by_id
        }
        frequencies = Counter(token for tokens in self.chunk_tokens.values() for token in tokens)
        self.token_idf = {token: math.log((len(self.chunk_tokens) + 1) / (count + 1)) + 1.0
                          for token, count in frequencies.items()}
        self.embeddings = {
            chunk_id: provider.embed_text(chunk.text)
            for chunk_id, chunk in self.chunk_by_id.items()
        }

    def retrieve(self, question: str, *, top_k: int | None = None, mode: str = "hybrid") -> list[RetrievalHit]:
        if mode not in {"baseline", "hybrid", "hybrid_no_graph"}:
            raise ValueError("Unknown retrieval mode")
        top_k = top_k or self.settings.default_retrieval_k
        signals = self._analyze_question(question)
        query_embedding = self.provider.embed_text(question)
        vector_scores = {
            chunk_id: cosine_similarity(query_embedding, embedding)
            for chunk_id, embedding in self.embeddings.items()
        }
        lexical_scores = self._lexical_scores(question, signals)
        metadata_scores = self._metadata_scores(signals)
        graph_scores, graph_paths = self._graph_scores(signals) if mode == "hybrid" else ({}, {})

        vector_rank = [chunk_id for chunk_id, _ in sorted(vector_scores.items(), key=lambda item: item[1], reverse=True)]
        lexical_rank = [chunk_id for chunk_id, _ in sorted(lexical_scores.items(), key=lambda item: item[1], reverse=True)]
        metadata_rank = [
            chunk_id for chunk_id, _ in sorted(metadata_scores.items(), key=lambda item: item[1], reverse=True)
        ]
        graph_rank = [chunk_id for chunk_id, _ in sorted(graph_scores.items(), key=lambda item: item[1], reverse=True)]

        if mode == "baseline":
            fused = {
                chunk_id: score for chunk_id, score in sorted(vector_scores.items(), key=lambda item: item[1], reverse=True)
            }
        else:
            fused = reciprocal_rank_fusion([metadata_rank, lexical_rank, vector_rank, graph_rank])
            for chunk_id in self.chunk_by_id:
                fused[chunk_id] = (
                    fused.get(chunk_id, 0.0)
                    + metadata_scores.get(chunk_id, 0.0) * 1.75
                    + lexical_scores.get(chunk_id, 0.0) * 1.2
                    + min(graph_scores.get(chunk_id, 0.0), 1.0) * 0.15
                )

        hits: list[RetrievalHit] = []
        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        if mode != "baseline":
            # Avoid letting near-duplicate chunks from one section crowd out other provisions.
            first, later, seen = [], [], set()
            for item in ranked:
                chunk = self.chunk_by_id[item[0]]
                key = (chunk.document_id, chunk.section_id)
                (later if key in seen else first).append(item)
                seen.add(key)
            ranked = first + later
        for chunk_id, score in ranked[:top_k]:
            chunk = self.chunk_by_id[chunk_id]
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    document_name=self.document_label_by_id.get(
                        chunk.document_id,
                        self.document_name_by_id.get(chunk.document_id, chunk.document_id),
                    ),
                    document_metadata=self.document_metadata_by_id.get(chunk.document_id, {}),
                    text_score=lexical_scores.get(chunk_id, 0.0),
                    vector_score=vector_scores.get(chunk_id, 0.0),
                    graph_score=graph_scores.get(chunk_id, 0.0),
                    metadata_score=metadata_scores.get(chunk_id, 0.0),
                    fused_score=score,
                    graph_paths=graph_paths.get(chunk_id, []),
                )
            )
        return hits

    def _load_catalog(self) -> dict:
        path = self.settings.processed_data_path / "graph" / "graph_catalog.json"
        if not path.exists():
            return {
                "documents": [],
                "chunks": [],
                "entities": [],
                "relations": [],
                "communities": {},
                "mentions": [],
            }
        return read_json(path)

    def _build_chunk_mentions(self) -> dict[str, set[str]]:
        chunk_ids_by_entity_id: dict[str, set[str]] = defaultdict(set)
        for mention in self.catalog.get("mentions", []):
            entity_id = mention.get("entity_id")
            chunk_id = mention.get("chunk_id")
            if entity_id and chunk_id and chunk_id in self.chunk_by_id:
                chunk_ids_by_entity_id[entity_id].add(chunk_id)
        for entity in self.entities:
            entity_id = entity.get("entity_id")
            chunk_id = entity.get("source_chunk_id")
            if entity_id and chunk_id and chunk_id in self.chunk_by_id:
                chunk_ids_by_entity_id[entity_id].add(chunk_id)
        return chunk_ids_by_entity_id

    def _lexical_scores(self, question: str, signals: QuerySignals) -> dict[str, float]:
        question_tokens = signals.content_tokens or signals.question_tokens
        scores: dict[str, float] = {}
        for chunk_id, chunk in self.chunk_by_id.items():
            chunk_tokens = self.chunk_tokens[chunk_id]
            overlap = question_tokens & chunk_tokens
            default_idf = math.log(len(self.chunk_tokens) + 1) + 1.0
            total = sum(self.token_idf.get(token, default_idf) for token in sorted(question_tokens))
            score = sum(self.token_idf.get(token, default_idf) for token in sorted(overlap)) / (total or 1.0)
            if chunk.article_ref and self._normalize_article_ref(chunk.article_ref) in signals.article_refs:
                score += 0.35
            scores[chunk_id] = score
        return scores

    def _metadata_scores(self, signals: QuerySignals) -> dict[str, float]:
        scores: dict[str, float] = {}
        has_article_hint = bool(signals.article_refs)
        has_document_hint = bool(signals.document_hints)
        for chunk_id, chunk in self.chunk_by_id.items():
            score = 0.0
            normalized_article_ref = self._normalize_article_ref(chunk.article_ref)
            if normalized_article_ref and normalized_article_ref in signals.article_refs:
                score += 1.7
            elif has_article_hint and chunk.article_ref:
                score -= 0.55

            document_name = self.document_label_by_id.get(chunk.document_id, "")
            document_hint = signals.document_hints.get(document_name, 0.0)
            if document_hint:
                score += 1.45 * document_hint
            elif has_document_hint:
                score -= 0.25

            section_title = str(chunk.metadata.get("section_title", ""))
            section_tokens = self._content_tokens(section_title)
            if section_tokens:
                score += 0.45 * (len(section_tokens & signals.content_tokens) / max(len(section_tokens), 1))

            # Prefer an article whose own heading matches the subject over a passing mention.
            # Only the first chunk of an article contains its heading in this format.
            units = chunk.text.split("\n\n", 2)
            if len(units) > 1 and re.fullmatch(ARTICLE_REF_RE, units[0].strip()):
                heading = re.split(r"\b\d+\.", units[1], maxsplit=1)[0]
                heading_tokens = self._content_tokens(" ".join(heading.split()[:8]))
                meaningful = signals.content_tokens - {"personal", "data", "information", "controller"}
                if meaningful:
                    score += 0.65 * len(heading_tokens & meaningful) / len(meaningful)

            if "high-risk" in signals.normalized_question and "high risk" in self._normalize_text(self.chunk_search_text[chunk_id]):
                score += 0.3
            scores[chunk_id] = score
        return scores

    def _graph_scores(self, signals: QuerySignals) -> tuple[dict[str, float], dict[str, list[GraphPath]]]:
        score_by_chunk: dict[str, float] = defaultdict(float)
        paths: dict[str, list[GraphPath]] = defaultdict(list)
        relations_by_subject: dict[str, list[dict]] = defaultdict(list)
        relations = self._neo4j_reachable_relations(signals) if self.graph_backend == "neo4j" else self.relations
        for relation in relations:
            relations_by_subject[relation["subject_entity_id"]].append(relation)

        for entity_id, match_score in signals.matched_entity_scores.items():
            entity = self.entity_by_id.get(entity_id)
            if not entity:
                continue

            mention_score = 0.35 + match_score * 0.55
            for chunk_id in sorted(self.chunk_ids_by_entity_id.get(entity_id, {entity.get("source_chunk_id", "")})):
                if chunk_id not in self.chunk_by_id:
                    continue
                adjusted_score = mention_score * self._document_alignment(chunk_id, signals)
                score_by_chunk[chunk_id] += adjusted_score
                paths[chunk_id].append(
                    GraphPath(
                        seed_entity=entity["canonical_name"],
                        traversed_entities=[entity["canonical_name"]],
                        relation_chain=["mentions"],
                        score=adjusted_score,
                    )
                )

            frontier: list[tuple[str, list[str], list[str], int, float]] = [
                (entity_id, [entity["canonical_name"]], [], 0, match_score)
            ]
            visited: set[tuple[str, int]] = {(entity_id, 0)}
            while frontier:
                current_id, traversed_entities, relation_chain, depth, carry_score = frontier.pop(0)
                if depth >= self.settings.agent_max_graph_hops:
                    continue
                for relation in relations_by_subject.get(current_id, []):
                    target = self.entity_by_id.get(relation["object_entity_id"])
                    source_chunk_id = relation.get("source_chunk_id")
                    if not target or source_chunk_id not in self.chunk_by_id:
                        continue
                    target_name = str(target.get("canonical_name", ""))
                    target_match = self._entity_overlap_score(target, signals)
                    hop_score = (
                        float(relation.get("confidence", 0.4)) * max(carry_score, 0.3)
                        + target_match * 0.35
                    ) / (depth + 1)
                    hop_score *= self._document_alignment(source_chunk_id, signals)
                    score_by_chunk[source_chunk_id] += hop_score
                    paths[source_chunk_id].append(
                        GraphPath(
                            seed_entity=entity["canonical_name"],
                            traversed_entities=traversed_entities + [target_name],
                            relation_chain=relation_chain + [relation["relation_type"]],
                            score=hop_score,
                        )
                    )
                    state = (relation["object_entity_id"], depth + 1)
                    if state not in visited:
                        visited.add(state)
                        frontier.append(
                            (
                                relation["object_entity_id"],
                                traversed_entities + [target_name],
                                relation_chain + [relation["relation_type"]],
                                depth + 1,
                                max(target_match, carry_score * 0.85),
                            )
                        )
        return dict(score_by_chunk), dict(paths)

    def _neo4j_reachable_relations(self, signals: QuerySignals) -> list[dict]:
        """Fetch bounded outgoing graph edges from Neo4j; score them using local catalog provenance."""
        if GraphDatabase is None:
            raise RuntimeError("Neo4j graph retrieval requires the neo4j driver")
        hops = self.settings.agent_max_graph_hops
        if not 0 <= hops <= 3:
            raise ValueError("Neo4j graph retrieval supports zero to three hops")
        frontier = sorted(signals.matched_entity_scores)
        known = {relation["relation_id"]: relation for relation in self.relations}
        found: dict[str, dict] = {}
        visited = set(frontier)
        query = """
            UNWIND $entity_ids AS entity_id
            MATCH (source:Entity {entity_id: entity_id})-[rel:RELATES]->(target:Entity)
            RETURN DISTINCT rel.relation_id AS relation_id, source.entity_id AS source_id, target.entity_id AS target_id
            ORDER BY relation_id LIMIT 20001
        """
        try:
            with GraphDatabase.driver(self.settings.neo4j_uri,
                                      auth=(self.settings.neo4j_user, self.settings.neo4j_password)) as driver:
                with driver.session() as session:
                    marker = session.run("MATCH (m:GraphRAGIndex {id: 'active'}) RETURN m.catalog_sha256 AS digest").single()
                    if marker is None or marker["digest"] != fingerprint_json(self.catalog):
                        raise RuntimeError("Neo4j graph does not match the local catalog; rebuild the graph")
                    if not frontier or not hops:
                        return []
                    for _ in range(hops):
                        records = list(session.run(query, entity_ids=frontier))
                        if len(records) > 20000:
                            raise RuntimeError("Neo4j traversal exceeded the 20000-edge per-hop limit")
                        next_frontier = set()
                        for row in records:
                            relation = known.get(row["relation_id"])
                            target = row["target_id"]
                            if relation is not None and target == relation["object_entity_id"] and row["source_id"] == relation["subject_entity_id"]:
                                found[row["relation_id"]] = relation
                                if target not in visited:
                                    next_frontier.add(target)
                        if not next_frontier:
                            break
                        visited.update(next_frontier)
                        frontier = sorted(next_frontier)
        except Exception as exc:
            raise RuntimeError("Neo4j graph retrieval failed; check the database and graph load") from exc
        return [found[key] for key in sorted(found)]

    def _analyze_question(self, question: str) -> QuerySignals:
        normalized_question = self._normalize_text(question)
        question_tokens = set(tokenize(question))
        content_tokens = self._content_tokens(question)
        if "person" in question_tokens and {"personal", "data"}.issubset(question_tokens):
            content_tokens.add("subject")
        article_refs = {
            self._normalize_article_ref(match.group(0))
            for match in ARTICLE_REF_RE.finditer(question)
            if self._normalize_article_ref(match.group(0))
        }
        document_hints = self._infer_document_hints(normalized_question)
        matched_entity_scores = self._match_entities(normalized_question, content_tokens, article_refs, document_hints)
        return QuerySignals(
            normalized_question=normalized_question,
            question_tokens=question_tokens,
            content_tokens=content_tokens,
            article_refs=article_refs,
            document_hints=document_hints,
            matched_entity_scores=matched_entity_scores,
        )

    def _match_entities(
        self,
        normalized_question: str,
        content_tokens: set[str],
        article_refs: set[str],
        document_hints: dict[str, float],
    ) -> dict[str, float]:
        matched: dict[str, float] = {}
        for entity in self.entities:
            score = self._entity_match_score(entity, normalized_question, content_tokens, article_refs, document_hints)
            if score >= 0.75:
                matched[entity["entity_id"]] = score
        return matched

    def _entity_match_score(
        self,
        entity: dict,
        normalized_question: str,
        content_tokens: set[str],
        article_refs: set[str],
        document_hints: dict[str, float],
    ) -> float:
        best_score = 0.0
        canonical_name = str(entity.get("canonical_name", ""))
        entity_type = str(entity.get("entity_type", ""))
        if entity_type == "article":
            normalized_article_ref = self._normalize_article_ref(canonical_name)
            if normalized_article_ref and normalized_article_ref in article_refs:
                best_score = max(best_score, 1.8)
        if entity_type == "regulation":
            best_score = max(best_score, document_hints.get(canonical_name, 0.0) * 1.3)

        candidate_names = [canonical_name, *entity.get("aliases", [])]
        for candidate in candidate_names:
            normalized_candidate = self._normalize_text(str(candidate))
            if not normalized_candidate:
                continue
            if normalized_candidate in normalized_question:
                token_count = len(normalized_candidate.split())
                best_score = max(best_score, 0.7 + min(token_count, 4) * 0.15)
            candidate_tokens = self._content_tokens(str(candidate))
            if not candidate_tokens:
                continue
            overlap = len(candidate_tokens & content_tokens)
            if overlap:
                best_score = max(best_score, 0.45 + 0.45 * (overlap / len(candidate_tokens)))
        return best_score

    def _entity_overlap_score(self, entity: dict, signals: QuerySignals) -> float:
        return self._entity_match_score(
            entity,
            signals.normalized_question,
            signals.content_tokens,
            signals.article_refs,
            signals.document_hints,
        )

    def _infer_document_hints(self, normalized_question: str) -> dict[str, float]:
        hints: dict[str, float] = {}
        for document_name, rules in DOCUMENT_HINT_RULES.items():
            score = 0.0
            for phrase, weight in rules:
                normalized_phrase = self._normalize_text(phrase)
                if normalized_phrase and normalized_phrase in normalized_question:
                    score += weight
            if score > 0:
                hints[document_name] = min(score, 1.5)
        return hints

    def _document_alignment(self, chunk_id: str, signals: QuerySignals) -> float:
        if not signals.document_hints:
            return 1.0
        chunk = self.chunk_by_id[chunk_id]
        document_name = self.document_label_by_id.get(chunk.document_id, "")
        if document_name in signals.document_hints:
            return 1.2 + signals.document_hints[document_name] * 0.1
        return 0.7

    def _chunk_search_text(self, chunk: ChunkRecord) -> str:
        section_title = str(chunk.metadata.get("section_title", ""))
        document_name = self.document_label_by_id.get(chunk.document_id, "")
        return " ".join(
            part
            for part in (
                document_name,
                chunk.article_ref or "",
                section_title,
                chunk.text,
            )
            if part
        )

    @staticmethod
    def _normalize_text(text: str | None) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()

    @classmethod
    def _normalize_article_ref(cls, value: str | None) -> str:
        if not value:
            return ""
        match = ARTICLE_REF_RE.search(value)
        if not match:
            return ""
        article = re.sub(r"\s+", " ", match.group(0)).strip()
        return article.title()

    @classmethod
    def _canonical_document_name(cls, value: str) -> str:
        normalized = cls._normalize_text(value)
        return DOCUMENT_NAME_MAP.get(normalized, value.replace("_", " ").strip())

    @classmethod
    def _content_tokens(cls, text: str) -> set[str]:
        return {
            TERM_NORMALIZATION.get(token, token)
            for token in tokenize(text)
            if token not in STOPWORDS and (token.isdigit() or len(token) > 2)
        }
