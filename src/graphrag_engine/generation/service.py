from __future__ import annotations

import json
import re

from graphrag_engine.common.models import AnswerClaim, Citation, QueryResponse, RetrievalHit
from graphrag_engine.common.providers import LLMProvider, tokenize


def _eligible_for_question(question: str, hit: RetrievalHit) -> bool:
    # Restrict evidence when the user explicitly names acts or article numbers.
    named = set()
    if re.search(r"\b(?:gdpr|general data protection regulation)\b", question, re.I):
        named.add("gdpr")
    if re.search(r"\b(?:dsa|digital services act)\b", question, re.I):
        named.add("digital services act")
    if re.search(r"\b(?:ai act|artificial intelligence act)\b", question, re.I):
        named.add("ai act")
    if named and hit.document_name.lower() not in named:
        return False
    articles = {m.lower() for m in re.findall(r"\barticle\s+(\d+[a-z-]*)", question, re.I)}
    if articles:
        found = re.search(r"\barticle\s+(\d+[a-z-]*)", hit.chunk.article_ref or "", re.I)
        if not found or found.group(1).lower() not in articles:
            return False
    return True


def _extract_relevant_quote(question: str, text: str) -> str:
    normalized = " ".join(text.split())
    terms = set(tokenize(question)) - {"what", "which", "does", "article", "under", "the", "and", "for", "act", "dsa", "gdpr"}
    # Windows preserve an exact contiguous source substring after whitespace normalization.
    windows = [normalized[i:i + 260] for i in range(0, len(normalized), 130)]
    return max(windows, key=lambda window: len(terms & set(tokenize(window))), default="").strip()


class AnswerGenerator:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def generate(self, question: str, hits: list[RetrievalHit], trace: list[dict], *, sufficient: bool) -> QueryResponse:
        citations = [
            Citation(
                chunk_id=hit.chunk.chunk_id,
                document_name=hit.document_name,
                article_ref=hit.chunk.article_ref,
                snippet=hit.chunk.text[:280],
                page_start=hit.chunk.page_start,
                page_end=hit.chunk.page_end,
                source_url=hit.document_metadata.get("source_url"),
                source_edition=hit.document_metadata.get("edition"),
                source_sha256=hit.document_metadata.get("source_sha256"),
                score_breakdown={
                    "text": round(hit.text_score, 4),
                    "vector": round(hit.vector_score, 4),
                    "graph": round(hit.graph_score, 4),
                    "metadata": round(hit.metadata_score, 4),
                    "fused": round(hit.fused_score, 4),
                },
            )
            for hit in hits[:5]
        ]
        eligible = [hit for hit in hits[:5] if _eligible_for_question(question, hit)
                    and self.provider.judge_evidence(question, [hit.chunk.text])]
        claims: list[AnswerClaim] = []
        fallback = False
        answer = "I could not find enough relevant evidence in the indexed corpus to answer this question."
        if sufficient and eligible:
            # A claim must name an actual retrieved chunk and an exact quote from it.
            # Quote presence does not prove that the claim is entailed by the quote.
            if self.provider.provider_name != "heuristic":
                sources = {hit.chunk.chunk_id: hit.chunk.text for hit in eligible}
                prompt = (
                    f"{question}\n\nReturn only JSON: {{\"claims\":[{{\"text\":\"claim\","
                    "\"citation_id\":\"chunk ID\",\"quote\":\"exact supporting quote\"}]}}. "
                    "Use the supplied chunk IDs; omit claims without an exact supporting quote. "
                    "An exact quote alone does not establish legal correctness.\n" +
                    "\n".join(f"[{key}] {value}" for key, value in sources.items())
                )
                payload = self.provider.generate_grounded_answer(prompt, list(sources.values()))
                try:
                    data = json.loads(payload.get("answer", ""))
                    for item in data.get("claims", []):
                        if not isinstance(item, dict):
                            continue
                        cid, quote, text = item.get("citation_id"), item.get("quote"), item.get("text")
                        if not all(isinstance(x, str) and x.strip() for x in (cid, quote, text)) or cid not in sources:
                            continue
                        normalized_quote = " ".join(quote.split())
                        if len(normalized_quote) < 12 or normalized_quote not in " ".join(sources[cid].split()):
                            continue
                        claims.append(AnswerClaim(text=text.strip(), citation_ids=[cid], supporting_quote=normalized_quote))
                except (ValueError, AttributeError, TypeError):
                    pass
            if not claims:
                # Extractive fallback cannot invent a claim; the quote remains subject to context review.
                fallback = True
                for hit in eligible[:3]:
                    quote = _extract_relevant_quote(question, hit.chunk.text)
                    if quote:
                        claims.append(AnswerClaim(text=quote, citation_ids=[hit.chunk.chunk_id],
                            supporting_quote=quote, support_status="extractive_quote"))
            if claims:
                answer = ("Relevant source excerpts; these may not answer every part of the question. Review their full context:\n" if fallback else
                          "Claims with source quotes (support has not been independently verified):\n")
                answer += "\n".join(f"- {claim.text} [{', '.join(claim.citation_ids)}]" for claim in claims)
            else:
                fallback = True
        else:
            fallback = True
        trace.append({"step": "generate", "evidence_sufficient": bool(sufficient and eligible),
                      "claim_count": len(claims), "support_validation": "quote presence only; entailment not checked"})
        return QueryResponse(
            answer=answer,
            citations=citations,
            claims=claims,
            graph_paths=[path for hit in hits[:5] for path in hit.graph_paths],
            retrieved_chunks=[hit.chunk for hit in hits],
            retrieval_scores={
                "max_fused": round(max((hit.fused_score for hit in hits), default=0.0), 4),
                "avg_fused": round(sum(hit.fused_score for hit in hits) / max(len(hits), 1), 4),
            },
            confidence=0.0,
            fallback_used=fallback,
            trace=trace,
        )
