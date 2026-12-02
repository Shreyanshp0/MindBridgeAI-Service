# MindBridge AI Service

Internal **FastAPI + LangChain + LangGraph** RAG service. Node owns authentication, MongoDB, conversations, and personal context. Python owns scoped Qdrant retrieval and Groq generation.

```text
Android → Node/Express (JWT, MongoDB) → FastAPI (service key) → LangGraph → scoped Qdrant + Groq
```

## Endpoints and access

- `GET /health` is public and reports only service status.
- `GET /health/ready` checks Qdrant, the configured text-model credentials, and LiveKit configuration.
- `POST /ask`, `POST /retrieve`, and `POST /ingest` require `X-Service-API-Key` matching `SERVICE_API_KEY`.
- `GET /admin/knowledge-gaps` requires the service key and returns hashed unanswered-question records; private question text is never stored.
- `/ask` accepts a request ID, trusted Node-supplied user ID, conversation ID, required `conversationType` (`WELLNESS` or `STUDY_PLANNER`), message, up to 20 recent role/content messages, bounded context summaries, and bounded generation options. Each type selects its own system prompt and retrieval ranking. It returns the request ID, type, answer, retrieved sources, qualitative confidence, model/provider/prompt version, and usage. Callers cannot supply a system prompt or arbitrary scope.
- `/retrieve` performs retrieval only and never calls the language model. It accepts a query, trusted user ID, request ID, `conversationType`, and a bounded result limit, then returns approved source metadata and snippets for Node-side structured study-plan generation.

Example internal request:

```json
{"requestId":"req-123","userId":"authenticated-user-id","conversationId":"conversation-id","conversationType":"WELLNESS","message":"Explain photosynthesis","recentMessages":[],"context":{},"options":{"temperature":0.2,"maxTokens":1024}}
```

The response contains `requestId`, `answer`, `sources` (empty when nothing suitable was retrieved), `confidence: {"level":"LOW|MEDIUM|HIGH"}`, `model`, `provider`, `promptVersion`, and `usage: {"inputTokens":0,"outputTokens":0,"totalTokens":0}`. Confidence is qualitative, not a calibrated probability.

Retrieval uses multilingual dense embeddings and Qdrant's sparse BM25 hybrid search with reciprocal-rank fusion. The same Qdrant filter and metadata checks continue to constrain results to public `global/mindbridge` resources and private documents whose tenant ID matches the Node-supplied user ID. `STUDY_PLANNER` prioritizes `EDUCATIONAL` resources; `WELLNESS` prioritizes `WELLNESS` resources. Global ingestion accepts an optional `resourceCategory` (`WELLNESS`, `EDUCATIONAL`, or `GENERAL`; default `GENERAL`). Conversation embeddings are not ingested.

The hybrid collection defaults to `mindbridge_knowledge_v2`. To migrate an existing collection, configure `LEGACY_QDRANT_COLLECTION` to its name and run `python -m scripts.reindex`; the script copies document payloads and recomputes embeddings without modifying the source collection.

Ingestion accepts PDF, DOCX, or TXT with matching MIME and extension, up to 10 MB, and either validated base64 or an HTTPS URL whose hostname is in `ALLOWED_STORAGE_HOSTS`. Keep that allowlist limited to trusted storage hosts. For private user ingestion, Node supplies `X-Authenticated-User-Id`; the request body does not accept a tenant ID. Global ingestion is assigned the fixed `mindbridge` tenant. Duplicate ingestion replaces vectors only for the same document and tenant.

## Configuration

Set `GROQ_API_KEY`, `SERVICE_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and optionally `QDRANT_COLLECTION` plus the model and generation settings shown in `.env.example`. `TEXT_LLM_PROVIDER` and `TEXT_LLM_MODEL` select the provider and model; model token limits can be overridden with `MODEL_LIMITS_JSON`. Embeddings use FastEmbed on CPU rather than PyTorch to fit small Render instances. Configure `ALLOWED_STORAGE_HOSTS` only if URL ingestion is needed. The app refuses startup if the provider key, service secret, or Qdrant connection is missing or invalid. The Qdrant API key must be able to create a collection and payload indexes on first startup.

On Render, set `QDRANT_URL` to the cluster endpoint and `QDRANT_API_KEY` to its database API key; no local vector-store disk is needed. Keep both the Qdrant key and service/Groq keys in Render secrets, and use the private service URL from Node. Never put these credentials in Android configuration. Existing Chroma vectors are not copied automatically; re-ingest approved and private documents into Qdrant before switching traffic.

## Local development

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Set GROQ_API_KEY, SERVICE_API_KEY, QDRANT_URL, and QDRANT_API_KEY in .env
.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Docker binds to `0.0.0.0` and uses the assigned `PORT` (default 8000). Qdrant is remote; no vector database volume is needed by this service.

## Tests

With the service dependencies installed, run `.venv/bin/python -m pytest -q` from this directory. Tenant-isolation tests use in-memory Qdrant collections with hybrid retrieval; provider calls are mocked.
