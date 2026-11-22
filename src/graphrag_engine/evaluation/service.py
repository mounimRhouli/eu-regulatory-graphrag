from __future__ import annotations

import hashlib
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from graphrag_engine.agent.workflow import GraphRAGAgent
from graphrag_engine.common.artifacts import write_json
from graphrag_engine.common.models import EvaluationResult, EvaluationSummary, QueryRequest
from graphrag_engine.common.settings import Settings
from .dataset import load_cases
from .metrics import article_recall_at_5


class EvaluationService:
    def __init__(self, settings: Settings, agent: GraphRAGAgent) -> None:
        self.settings, self.agent = settings, agent

    def run(self, *, split: str = "dev") -> EvaluationSummary:
        path = (Path.cwd() / self.settings.eval_cases_path).resolve()
        cases = load_cases(path, split=split)
        if not self.agent.retriever.chunk_by_id:
            raise ValueError("Cannot evaluate an empty corpus: ingest, extract and build the graph first.")
        run_id = "eval_" + uuid.uuid4().hex
        results = []
        for case in cases:
            for mode, label in (("baseline", "baseline"), ("hybrid", "hybrid")):
                response = self.agent.run(QueryRequest(question=case.question, retrieval_mode=mode, top_k=5))
                recall = article_recall_at_5(case, response)
                results.append(EvaluationResult(case_id=case.case_id, approach=label,
                    article_recall_at_5=recall, response=response,
                    notes=[f"difficulty={case.difficulty}", "answer and abstention require human review"]))
        aggregates = {}
        for label in ("baseline", "hybrid"):
            scores = [r.article_recall_at_5 for r in results if r.approach == label and r.article_recall_at_5 is not None]
            aggregates[label] = {"article_recall_at_5": round(statistics.fmean(scores), 4)} if scores else {}
        summary = EvaluationSummary(run_id=run_id, total_cases=len(cases), aggregate_scores=aggregates,
            cases=results, regressions=[], metadata={"split": split, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "review_status": "provisional",
                "evaluation_provider": self.agent.provider.provider_name,
                "retrieval_provider": self.agent.retriever.provider.provider_name,
                "limitations": "Article-level recall only; answer correctness and abstention require human review."})
        write_json(self.settings.processed_data_path / "evaluation" / f"{run_id}.json", summary.model_dump())
        return summary
