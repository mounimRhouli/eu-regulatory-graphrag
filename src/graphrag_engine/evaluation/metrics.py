from __future__ import annotations

import re
from graphrag_engine.common.models import EvaluationCase, QueryResponse


def _normal(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def article_recall_at_5(case: EvaluationCase, response: QueryResponse) -> float | None:
    """Fraction of expected (document, article) pairs in the first five citations.

    This measures article-level retrieval only; it does not establish passage relevance,
    answer correctness, entailment, or legal accuracy.
    """
    refs = case.metadata.get("references", [])
    if case.metadata.get("answerability") != "answerable" or not refs:
        return None
    expected = {(_normal(ref["document"]), _normal(ref["article"])) for ref in refs}
    found = {(_normal(c.document_name), _normal(c.article_ref or "")) for c in response.citations[:5]}
    return len(expected & found) / len(expected)
