from __future__ import annotations

from threading import Lock

from graphrag_engine.agent.workflow import GraphRAGAgent
from graphrag_engine.common.logging import configure_logging
from graphrag_engine.common.providers import HeuristicLLMProvider, build_provider
from graphrag_engine.common.settings import Settings
from graphrag_engine.evaluation.service import EvaluationService
from graphrag_engine.extraction.service import ExtractionService
from graphrag_engine.graph.loader import GraphLoader
from graphrag_engine.generation.verification import LocalNliVerifier
from graphrag_engine.ingestion.service import IngestionService
from graphrag_engine.retrieval.service import HybridRetriever


class GraphRAGRuntime:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()
        configure_logging(self.settings.log_level)
        self.provider = build_provider(self.settings)
        self.ingestion = IngestionService(self.settings)
        self.extraction = ExtractionService(self.settings, self.provider)
        self.graph = GraphLoader(self.settings)
        verifier_dir = self.settings.claim_verifier_model_dir or self.settings.cache_data_path / "claim-verifier" / "nli-deberta-v3-small"
        self.claim_verifier = LocalNliVerifier(verifier_dir)
        self._retriever: HybridRetriever | None = None
        self._catalog_version: tuple[int, int] | None = None
        self._retriever_lock = Lock()

    def build_retriever(self) -> HybridRetriever:
        path = self.settings.processed_data_path / "graph" / "graph_catalog.json"
        with self._retriever_lock:
            stat = path.stat() if path.exists() else None
            version = (stat.st_mtime_ns, stat.st_size) if stat else None
            if self._retriever is None or version != self._catalog_version:
                self._retriever = HybridRetriever(self.settings, self.provider)
                self._catalog_version = version
            return self._retriever

    def build_agent(self) -> GraphRAGAgent:
        return GraphRAGAgent(self.settings, self.provider, self.build_retriever(), verifier=self.claim_verifier)

    def build_evaluator(self) -> EvaluationService:
        evaluation_provider = self.provider
        if self.settings.model_backend.lower() == "local":
            evaluation_provider = HeuristicLLMProvider(self.settings)
        return EvaluationService(
            self.settings,
            GraphRAGAgent(self.settings, evaluation_provider, self.build_retriever(), verifier=self.claim_verifier),
        )
