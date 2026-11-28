# Operations Runbook

## Startup

### Full Stack

Copy `.env.example` to `.env` and set a strong `GRAPH_RAG_NEO4J_PASSWORD` before starting. Compose binds ports to localhost. If the Neo4j data directory already exists, update the actual database password separately; changing the environment variable does not rotate stored credentials.

```powershell
docker compose up --build
```

### Health Checks

```powershell
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
curl http://localhost:8000/v1/system/status
```

## Rebuild The Knowledge Base

```powershell
graphrag-engine ingest
graphrag-engine extract
graphrag-engine build-graph
graphrag-engine run-eval
```

## Production Readiness Notes

- Change the default Neo4j password before any serious deployment
- Set `GRAPH_RAG_ENV=production` and distinct strong `GRAPH_RAG_API_KEY` and `GRAPH_RAG_ADMIN_API_KEY` values; production mode refuses to start without both. Restrict network access and secure the dashboard separately.
- API ingestion accepts only supported files within the configured `data/raw` directory; CLI ingestion can still accept other local paths.
- Keep `data/` mounted as a volume so processed artifacts survive restarts
- Use local mode for development and controlled demos
- Use stronger external backends for higher-stakes final validation when keys are available

## Monitoring Signals

Watch these first:

- readiness endpoint status
- graph artifact counts
- benchmark regressions
- retrieval quality on representative questions

## Known Practical Limits

- local model generation is slower than hosted frontier APIs
- benchmark loops are intentionally simplified in local mode
- corpus and graph quality still benefit from periodic extraction refinement

For the optional Neo4j graph-traversal mode and its catalog synchronization requirement, see [retrieval.md](retrieval.md). The API key does not secure the Streamlit dashboard; secure that service separately before exposing it.

## API request limits

The API limits `/v1/` requests to 60 per minute per directly connected peer by default. Configure `GRAPH_RAG_API_RATE_LIMIT_PER_MINUTE`; set it to `0` to disable the local limiter. Health endpoints are not limited. The limit uses in-memory state per process, resets on restart, and intentionally ignores forwarded client headers. Behind a proxy all clients may appear as the proxy; with multiple workers each has a separate quota. For shared deployments use an authenticated gateway with distributed limits and trusted proxy configuration. This limiter does not provide user authentication or protect the Streamlit dashboard.

## API credential scopes

The regular `X-API-Key` authorizes query and read endpoints. A distinct `GRAPH_RAG_ADMIN_API_KEY`, supplied in the same header, authorizes ingestion creation and evaluation runs. In development without an admin key, those operations fall back to the regular API key; in production both keys must be configured and distinct. These are shared credentials, not individual user accounts, and the dashboard is not protected by them. Use an identity-aware gateway for per-user authentication, authorization, audit logging and dashboard access.
