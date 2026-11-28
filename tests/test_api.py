from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from graphrag_engine.api.app import create_app
from graphrag_engine.common.settings import Settings
from graphrag_engine.runtime import GraphRAGRuntime

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover - optional dependency
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi test client is unavailable")
class ApiTests(unittest.TestCase):
    def test_ingestion_rejects_paths_outside_raw_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(data_dir=tmp, model_backend="heuristic")
            outside = Path(tmp) / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            inside = settings.raw_data_path / "legal.txt"
            inside.write_text("Article 1\nGeneral provision.", encoding="utf-8")
            client = TestClient(create_app(GraphRAGRuntime(settings)))
            rejected = client.post("/v1/ingestion/jobs", json={"source_paths": [str(outside)]})
            self.assertEqual(rejected.status_code, 400)
            accepted = client.post("/v1/ingestion/jobs", json={"source_paths": [str(inside)]})
            self.assertEqual(accepted.status_code, 200)
            self.assertEqual(accepted.json()["counts"]["documents"], 1)

    def test_rate_limit_bounds_v1_requests_without_trusting_forwarded_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(data_dir=tmp, model_backend="heuristic", api_key="secret", api_rate_limit_per_minute=2)
            client = TestClient(create_app(GraphRAGRuntime(settings)))
            for forwarded in ("192.0.2.1", "192.0.2.2"):
                response = client.get("/v1/ingestion/jobs/missing", headers={"X-API-Key": "secret", "X-Forwarded-For": forwarded})
                self.assertEqual(response.status_code, 404)
            limited = client.get("/v1/ingestion/jobs/missing", headers={"X-API-Key": "secret", "X-Forwarded-For": "192.0.2.3"})
            self.assertEqual(limited.status_code, 429)
            self.assertIn("Retry-After", limited.headers)
            self.assertEqual(client.get("/health/live").status_code, 200)

    def test_production_api_requires_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = GraphRAGRuntime(Settings(data_dir=tmp, model_backend="heuristic", env="production", api_key=""))
            with self.assertRaisesRegex(RuntimeError, "API_KEY"):
                create_app(runtime)

    def test_production_requires_distinct_admin_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for admin in ("", "query-key"):
                settings = Settings(data_dir=tmp, model_backend="heuristic", env="production", api_key="query-key", admin_api_key=admin)
                with self.assertRaisesRegex(RuntimeError, "ADMIN_API_KEY"):
                    create_app(GraphRAGRuntime(settings))

    def test_admin_key_required_for_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(data_dir=tmp, model_backend="heuristic", env="production", api_key="query-key", admin_api_key="admin-key")
            client = TestClient(create_app(GraphRAGRuntime(settings)))
            path = "/v1/ingestion/jobs"
            self.assertEqual(client.post(path, json={"source_paths": []}, headers={"X-API-Key": "query-key"}).status_code, 403)
            # Use a deliberately invalid path to check authorization without changing artifacts.
            self.assertEqual(client.post(path, json={"source_paths": ["missing.pdf"]}, headers={"X-API-Key": "admin-key"}).status_code, 400)
            self.assertEqual(client.get("/v1/ingestion/jobs/missing", headers={"X-API-Key": "query-key"}).status_code, 404)

    def test_health_and_status_endpoints(self) -> None:
        tmp = Path.cwd() / "data" / "cache" / "test_api_case"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            settings = Settings(
                data_dir=str(tmp),
                model_backend="heuristic",
                neo4j_uri="bolt://127.0.0.1:9999",
            )
            raw_file = settings.raw_data_path / "sample.pdf"
            raw_file.write_text("placeholder", encoding="utf-8")
            graph_dir = settings.processed_data_path / "graph"
            graph_dir.mkdir(parents=True, exist_ok=True)
            (graph_dir / "graph_catalog.json").write_text(
                json.dumps(
                    {
                        "documents": [{"document_id": "doc-1", "name": "AI Act"}],
                        "chunks": [{"chunk_id": "chunk-1"}],
                        "entities": [{"entity_id": "ent-1"}],
                        "relations": [{"relation_id": "rel-1"}],
                    }
                ),
                encoding="utf-8",
            )

            app = create_app(GraphRAGRuntime(settings))
            client = TestClient(app)

            live = client.get("/health/live")
            self.assertEqual(live.status_code, 200)
            self.assertEqual(live.json()["status"], "ok")

            ready = client.get("/health/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertIn("provider", ready.json())
            self.assertEqual(ready.json()["artifacts"]["chunks"], 1)
            self.assertIn("API key protection is disabled for /v1 endpoints.", ready.json()["warnings"])

            status = client.get("/v1/system/status")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(status.json()["artifact_counts"]["documents"], 1)
            self.assertIn("sample.pdf", status.json()["raw_files"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_protected_endpoints_require_api_key_when_configured(self) -> None:
        tmp = Path.cwd() / "data" / "cache" / "test_api_auth_case"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            settings = Settings(
                data_dir=str(tmp),
                model_backend="heuristic",
                api_key="secret-token",
                neo4j_uri="bolt://127.0.0.1:9999",
            )
            graph_dir = settings.processed_data_path / "graph"
            graph_dir.mkdir(parents=True, exist_ok=True)
            (graph_dir / "graph_catalog.json").write_text(
                json.dumps({"documents": [], "chunks": [], "entities": [], "relations": []}),
                encoding="utf-8",
            )

            app = create_app(GraphRAGRuntime(settings))
            client = TestClient(app)

            unauthorized = client.get("/v1/system/status")
            self.assertEqual(unauthorized.status_code, 401)

            authorized = client.get("/v1/system/status", headers={"X-API-Key": "secret-token"})
            self.assertEqual(authorized.status_code, 200)

            ready = client.get("/health/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertNotIn("API key protection is disabled for /v1 endpoints.", ready.json()["warnings"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
