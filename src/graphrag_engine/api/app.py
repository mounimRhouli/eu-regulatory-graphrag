from __future__ import annotations

import hmac
import json
import time
from collections import deque
from threading import Lock
from pathlib import Path
from typing import Any

from graphrag_engine.common.artifacts import read_json
from graphrag_engine.common.compat import BaseModel, Field
from graphrag_engine.common.models import IngestionJobRecord, QueryRequest
from graphrag_engine.runtime import GraphRAGRuntime

try:
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover - optional dependency
    FastAPI = None
    Depends = None
    Header = None
    HTTPException = RuntimeError

try:
    from neo4j import GraphDatabase  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    GraphDatabase = None


class IngestionRequest(BaseModel):
    source_paths: list[str] = Field(default_factory=list)


def _artifact_counts(runtime: GraphRAGRuntime) -> dict[str, int]:
    graph_catalog = runtime.settings.processed_data_path / "graph" / "graph_catalog.json"
    if not graph_catalog.exists():
        return {"documents": 0, "chunks": 0, "entities": 0, "relations": 0}
    payload = json.loads(graph_catalog.read_text(encoding="utf-8"))
    return {
        "documents": len(payload.get("documents", [])),
        "chunks": len(payload.get("chunks", [])),
        "entities": len(payload.get("entities", [])),
        "relations": len(payload.get("relations", [])),
    }


def _neo4j_status(runtime: GraphRAGRuntime) -> dict[str, Any]:
    if GraphDatabase is None:
        return {"available": False, "reason": "neo4j driver not installed"}
    driver = None
    try:
        driver = GraphDatabase.driver(
            runtime.settings.neo4j_uri,
            auth=(runtime.settings.neo4j_user, runtime.settings.neo4j_password),
        )
        with driver.session() as session:
            result = session.run("RETURN 1 AS ready").single()
        return {"available": bool(result and result.get("ready") == 1)}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
    finally:
        if driver is not None:
            driver.close()


def _runtime_warnings(runtime: GraphRAGRuntime) -> list[str]:
    warnings: list[str] = []
    if runtime.settings.neo4j_password.strip() in {"", "change-me-now", "neo4j"}:
        warnings.append("Default Neo4j password is still configured.")
    if not runtime.settings.api_key.strip():
        warnings.append("API key protection is disabled for /v1 endpoints.")
    if not runtime.settings.admin_api_key.strip():
        warnings.append("Separate admin API key protection is disabled.")
    if runtime.settings.model_backend == "local" and runtime.provider.describe().get("effective_embedding_backend") == "heuristic":
        warnings.append("Local embedding dependencies are unavailable; heuristic embeddings are active.")
    if runtime.settings.model_backend in {"anthropic", "gemini", "openai"}:
        provider_name = runtime.provider.provider_name
        if provider_name != runtime.settings.model_backend:
            warnings.append(
                f"Configured backend '{runtime.settings.model_backend}' fell back to '{provider_name}'."
            )
    return warnings


def create_app(runtime: GraphRAGRuntime | None = None):
    if FastAPI is None:  # pragma: no cover - optional dependency
        raise RuntimeError("fastapi is not installed")

    runtime = runtime or GraphRAGRuntime()
    if runtime.settings.env.strip().lower() in {"prod", "production"} and not runtime.settings.api_key.strip():
        raise RuntimeError("GRAPH_RAG_API_KEY is required in production mode")
    if runtime.settings.env.strip().lower() in {"prod", "production"}:
        admin = runtime.settings.admin_api_key.strip()
        if not admin or hmac.compare_digest(admin.encode("utf-8"), runtime.settings.api_key.strip().encode("utf-8")):
            raise RuntimeError("A distinct GRAPH_RAG_ADMIN_API_KEY is required in production mode")
    app = FastAPI(title="GraphRAG Engine", version="0.1.0")

    limit = runtime.settings.api_rate_limit_per_minute
    if limit < 0:
        raise ValueError("API rate limit must be non-negative")
    buckets: dict[str, deque[float]] = {}
    bucket_lock = Lock()

    @app.middleware("http")
    async def rate_limit_requests(request, call_next):
        if limit and request.url.path.startswith("/v1/"):
            now = time.monotonic()
            # Use the directly connected peer; forwarded headers are not trusted.
            peer = request.client.host if request.client else "unknown"
            with bucket_lock:
                expired = [key for key, timestamps in buckets.items() if not timestamps or timestamps[-1] <= now - 60]
                for key in expired:
                    del buckets[key]
                if peer not in buckets and len(buckets) >= 4096:
                    return JSONResponse(status_code=429, content={"detail": "Rate limit capacity reached"}, headers={"Retry-After": "60"})
                timestamps = buckets.setdefault(peer, deque())
                while timestamps and timestamps[0] <= now - 60:
                    timestamps.popleft()
                if len(timestamps) >= limit:
                    retry = max(1, int(60 - (now - timestamps[0])) + 1)
                    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"}, headers={"Retry-After": str(retry)})
                timestamps.append(now)
        return await call_next(request)

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = runtime.settings.api_key.strip()
        if not expected:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Missing or invalid API key")

    def require_admin_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = runtime.settings.admin_api_key.strip()
        if not expected:
            require_api_key(x_api_key)
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(status_code=403, detail="Missing or invalid admin API key")

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def health_ready() -> dict[str, Any]:
        provider = runtime.provider.describe()
        artifacts = _artifact_counts(runtime)
        neo4j = _neo4j_status(runtime)
        return {
            "status": "ready" if artifacts["chunks"] > 0 else "degraded",
            "provider": provider,
            "model_backend": runtime.settings.model_backend,
            "artifacts": artifacts,
            "neo4j": neo4j,
            "warnings": _runtime_warnings(runtime),
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return health_ready()

    @app.post("/v1/ingestion/jobs")
    def create_ingestion_job(payload: IngestionRequest, _: None = Depends(require_admin_key)) -> dict:
        root = runtime.settings.raw_data_path.resolve()
        paths = []
        for item in payload.source_paths:
            path = Path(item).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in {".pdf", ".txt", ".md"}:
                raise HTTPException(status_code=400, detail="Source files must exist within the configured raw-data directory and use a supported extension")
            paths.append(path)
        paths = paths or None
        return runtime.ingestion.ingest(paths).model_dump()

    @app.get("/v1/ingestion/jobs/{job_id}")
    def get_ingestion_job(job_id: str, _: None = Depends(require_api_key)) -> dict:
        job_path = runtime.settings.processed_data_path / "jobs" / f"{job_id}.json"
        if not job_path.exists():
            raise HTTPException(status_code=404, detail="Ingestion job not found")
        return IngestionJobRecord.model_validate(read_json(job_path)).model_dump()

    @app.post("/v1/query")
    def query(payload: QueryRequest, _: None = Depends(require_api_key)) -> dict:
        return runtime.build_agent().run(payload).model_dump()

    @app.post("/v1/evaluations/run")
    def run_evaluation(_: None = Depends(require_admin_key)) -> dict:
        return runtime.build_evaluator().run().model_dump()

    @app.get("/v1/evaluations/{run_id}")
    def get_evaluation(run_id: str, _: None = Depends(require_api_key)) -> dict:
        path = runtime.settings.processed_data_path / "evaluation" / f"{run_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        return read_json(path)

    @app.get("/v1/system/status")
    def system_status(_: None = Depends(require_api_key)) -> dict[str, Any]:
        evaluation_root = runtime.settings.processed_data_path / "evaluation"
        evaluations = sorted(evaluation_root.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
        latest_evaluation = evaluations[0].name if evaluations else None
        return {
            "provider": runtime.provider.describe(),
            "model_backend": runtime.settings.model_backend,
            "raw_files": sorted(path.name for path in runtime.settings.raw_data_path.glob("*") if path.is_file()),
            "artifact_counts": _artifact_counts(runtime),
            "neo4j": _neo4j_status(runtime),
            "latest_evaluation": latest_evaluation,
            "warnings": _runtime_warnings(runtime),
        }

    return app


app = create_app() if FastAPI is not None else None
