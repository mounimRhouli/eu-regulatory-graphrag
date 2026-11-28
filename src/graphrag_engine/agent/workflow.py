from __future__ import annotations

import re
from typing import Any, TypedDict

from graphrag_engine.agent.decomposition import split_question
from graphrag_engine.common.models import QuestionCoverage, QueryRequest, QueryResponse
from graphrag_engine.common.providers import LLMProvider
from graphrag_engine.common.settings import Settings
from graphrag_engine.generation.service import AnswerGenerator
from graphrag_engine.retrieval.service import HybridRetriever

try:
    from langgraph.graph import END, StateGraph  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    END = None
    StateGraph = None


_TEMPORAL_CUE = re.compile(r"\b(?:as\s+of|as\s+at|currently|today|current\s+(?:(?:gdpr|dsa|ai\s+act)\s+)?(?:law|legislation|rules|requirements)|in\s+force)\b", re.IGNORECASE)


_DATED_CUE = re.compile(r"\b(?:in|during|before|after|since|by|from|on)\s+(?:the\s+year\s+)?(?:19|20)\d{2}\b", re.IGNORECASE)


def _requests_temporal_applicability(request: QueryRequest) -> bool:
    legal_context = re.search(r"\b(?:gdpr|dsa|ai\s+act|law|legal|regulation|legislation|rules?|appli(?:es|ed|cable))\b", request.question, re.IGNORECASE)
    return request.as_of_date is not None or bool(_TEMPORAL_CUE.search(request.question) or (_DATED_CUE.search(request.question) and legal_context))


def _single_coverage(response: QueryResponse, question: str) -> QueryResponse:
    """Describe evidence returned, without asserting legal completeness."""
    citation_ids = list(dict.fromkeys(cid for claim in response.claims for cid in claim.citation_ids))
    status = ("model_screened_claim" if any(c.support_status == "model_supported" for c in response.claims)
              else "source_excerpt" if response.claims else "insufficient_evidence")
    response.coverage = [QuestionCoverage(part_id="part-1", question=question, status=status, citation_ids=citation_ids)]
    return response


class AgentState(TypedDict, total=False):
    request: QueryRequest
    question: str
    attempt: int
    trace: list[dict[str, Any]]
    hits: list[Any]
    sufficient: bool
    response: QueryResponse


class GraphRAGAgent:
    def __init__(self, settings: Settings, provider: LLMProvider, retriever: HybridRetriever, verifier=None) -> None:
        self.settings = settings
        self.provider = provider
        self.retriever = retriever
        self.generator = AnswerGenerator(provider, verifier=verifier)

    def run(self, request: QueryRequest) -> QueryResponse:
        if _requests_temporal_applicability(request):
            date_text = f" on {request.as_of_date}" if request.as_of_date is not None else " for the requested date"
            return QueryResponse(
                answer=f"The indexed source editions have not been verified for applicability{date_text}. "
                       "I cannot determine the applicable law from this corpus.",
                fallback_used=True,
                trace=[{"step": "temporal_scope", "status": "applicability_unverified",
                        "as_of_date": str(request.as_of_date) if request.as_of_date is not None else None}],
            )
        try:
            parts = split_question(request.question)
        except ValueError as exc:
            return QueryResponse(answer=str(exc), fallback_used=True,
                                 trace=[{"step": "question_decomposition", "status": "clarification_required"}])
        if len(parts) == 1:
            return _single_coverage(self._run_single(request), request.question)

        responses = [self._run_single(request.model_copy(update={"question": part}), max_fallback_excerpts=1) for part in parts]
        coverage, claims, traces, paths, chunks, chunk_ids = [], [], [], [], [], set()
        citations_by_id, ranked_candidates = {}, []
        answers = ["Evidence is assessed separately for each recognized question part; excerpts are not legal conclusions."]
        for index, (part, response) in enumerate(zip(parts, responses), start=1):
            part_id = f"part-{index}"
            claim_ids = list(dict.fromkeys(cid for claim in response.claims for cid in claim.citation_ids))
            status = ("model_screened_claim" if any(c.support_status == "model_supported" for c in response.claims)
                      else "source_excerpt" if response.claims else "insufficient_evidence")
            coverage.append(QuestionCoverage(part_id=part_id, question=part, status=status, citation_ids=claim_ids))
            answers.append(f"\n{index}. {part}\n{response.answer}")
            claims.extend(response.claims)
            paths.extend(response.graph_paths)
            traces.extend({**event, "part_id": part_id} for event in response.trace)
            for citation in response.citations:
                if citation.chunk_id not in citations_by_id:
                    citations_by_id[citation.chunk_id] = citation
            ranked_candidates.append([citation.chunk_id for citation in response.citations])
            for chunk in response.retrieved_chunks:
                if chunk.chunk_id not in chunk_ids:
                    chunks.append(chunk)
                    chunk_ids.add(chunk.chunk_id)
        # Interleave retrieval rankings rather than letting generation reorder evaluation evidence.
        ordered_ids = []
        for rank in range(max((len(items) for items in ranked_candidates), default=0)):
            for items in ranked_candidates:
                if rank < len(items) and items[rank] not in ordered_ids:
                    ordered_ids.append(items[rank])
        return QueryResponse(answer="\n".join(answers), coverage=coverage, claims=claims,
            citations=[citations_by_id[cid] for cid in ordered_ids if cid in citations_by_id],
            graph_paths=paths, retrieved_chunks=chunks,
            retrieval_scores={"max_fused": max((r.retrieval_scores.get("max_fused", 0.0) for r in responses), default=0.0)},
            fallback_used=any(r.fallback_used for r in responses),
            trace=[{"step": "question_decomposition", "parts": len(parts), "method": "explicit_action_clauses"}, *traces])

    def _run_single(self, request: QueryRequest, *, max_fallback_excerpts: int = 3) -> QueryResponse:
        trace: list[dict] = []
        question = request.question.strip()
        rewritten_question = question
        hits = []
        sufficient = False

        for rewrite_index in range(self.settings.agent_max_rewrites + 1):
            hits = self.retriever.retrieve(
                rewritten_question,
                top_k=request.top_k,
                mode=request.retrieval_mode,
            )
            evidence = [hit.chunk.text for hit in hits]
            sufficient = self.provider.judge_evidence(question, evidence)
            trace.append(
                {
                    "step": "retrieve",
                    "attempt": rewrite_index,
                    "question": rewritten_question,
                    "hit_count": len(hits),
                    "graph_backend": getattr(self.retriever, "graph_backend", "unknown"),
                    "top_chunk_ids": [hit.chunk.chunk_id for hit in hits[:3]],
                    "sufficient": sufficient,
                }
            )
            if sufficient or rewrite_index >= self.settings.agent_max_rewrites:
                break
            rewritten_question = self.provider.rewrite_query(question, evidence[:3])
            trace.append(
                {
                    "step": "rewrite_query",
                    "attempt": rewrite_index,
                    "rewritten_question": rewritten_question,
                }
            )

        response = self.generator.generate(question, hits, trace, sufficient=sufficient,
                                           max_fallback_excerpts=max_fallback_excerpts)
        if not response.citations:
            response.fallback_used = True
        return response

    def build_langgraph(self):  # pragma: no cover - optional dependency
        if StateGraph is None or END is None:
            raise RuntimeError("langgraph is not installed")

        workflow = StateGraph(AgentState)

        def retrieve(state: AgentState) -> AgentState:
            request: QueryRequest = state["request"]
            hits = self.retriever.retrieve(
                state.get("question", request.question),
                top_k=request.top_k,
                mode=request.retrieval_mode,
            )
            trace = state.setdefault("trace", [])
            evidence = [hit.chunk.text for hit in hits]
            sufficient = self.provider.judge_evidence(request.question, evidence)
            trace.append(
                {
                    "step": "retrieve",
                    "attempt": state.get("attempt", 0),
                    "question": state.get("question", request.question),
                    "hit_count": len(hits),
                    "graph_backend": getattr(self.retriever, "graph_backend", "unknown"),
                    "sufficient": sufficient,
                }
            )
            state["hits"] = hits
            state["sufficient"] = sufficient
            return state

        def rewrite(state: AgentState) -> AgentState:
            hits = state.get("hits", [])
            evidence = [hit.chunk.text for hit in hits]
            state["attempt"] = state.get("attempt", 0) + 1
            state["question"] = self.provider.rewrite_query(state["request"].question, evidence[:3])
            state.setdefault("trace", []).append(
                {
                    "step": "rewrite_query",
                    "attempt": state["attempt"],
                    "rewritten_question": state["question"],
                }
            )
            return state

        def generate(state: AgentState) -> AgentState:
            state["response"] = _single_coverage(self.generator.generate(
                state["request"].question,
                state.get("hits", []),
                state.get("trace", []),
                sufficient=bool(state.get("sufficient", False)),
            ), state["request"].question)
            return state

        workflow.add_node("retrieve", retrieve)
        workflow.add_node("rewrite", rewrite)
        workflow.add_node("generate", generate)
        def dispatch(state: AgentState) -> str:
            if _requests_temporal_applicability(state["request"]):
                return "multipart"
            try:
                return "multipart" if len(split_question(state["request"].question)) > 1 else "retrieve"
            except ValueError:
                return "multipart"

        def multipart(state: AgentState) -> AgentState:
            state["response"] = self.run(state["request"])
            return state

        workflow.add_node("multipart", multipart)
        workflow.set_conditional_entry_point(dispatch, {"multipart": "multipart", "retrieve": "retrieve"})
        workflow.add_edge("multipart", END)
        workflow.add_conditional_edges(
            "retrieve",
            lambda state: "generate"
            if state.get("sufficient") or state.get("attempt", 0) >= self.settings.agent_max_rewrites
            else "rewrite",
        )
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("generate", END)
        return workflow.compile()
