# MindBridge AI Service

Internal **FastAPI + LangChain + LangGraph** RAG service. Node owns authentication, MongoDB, conversations, and personal context. Python owns scoped Chroma retrieval and Groq generation.

```text
Android → Node/Express (JWT, MongoDB) → FastAPI (service key) → LangGraph → scoped Chroma + Groq
```

## Endpoints and access

- `GET /health` is public and reports only service status.
- `POST /ask` and `POST /ingest` require `X-Service-API-Key` matching `SERVICE_API_KEY`.
- `/ask` accepts a request ID, trusted Node-supplied user ID, conversation ID, message, up to 20 recent role/content messages, bounded context summaries, and bounded generation options. It returns the request ID, answer, retrieved sources, qualitative confidence, model/provider/prompt version, and usage. Callers cannot supply a system prompt or arbitrary scope.

Example internal request:

```json
{"requestId":"req-123","userId":"authenticated-user-id","conversationId":"conversation-id","message":"Explain photosynthesis","recentMessages":[],"context":{},"options":{"temperature":0.2,"maxTokens":1024}}
```

The response contains `requestId`, `answer`, `sources` (empty when nothing suitable was retrieved), `confidence: {"level":"LOW|MEDIUM|HIGH"}`, `model`, `provider`, `promptVersion`, and `usage: {"inputTokens":0,"outputTokens":0,"totalTokens":0}`. Confidence is qualitative, not a calibrated probability.

Retrieval applies a Chroma `$or` filter for public `global/mindbridge` approved resources and private documents whose tenant ID matches the Node-supplied user ID. Conversation embeddings are not ingested. Chroma uses one persistent local writer; do not run multiple service instances against the same disk.

Ingestion accepts PDF, DOCX, or TXT with matching MIME and extension, up to 10 MB, and either validated base64 or an HTTPS URL whose hostname is in `ALLOWED_STORAGE_HOSTS`. Keep that allowlist limited to trusted storage hosts. For private user ingestion, Node supplies `X-Authenticated-User-Id`; the request body does not accept a tenant ID. Global ingestion is assigned the fixed `mindbridge` tenant. Duplicate ingestion replaces vectors only for the same document and tenant.

## Configuration

Set `GROQ_API_KEY`, `SERVICE_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `CHROMA_DIR`, `AI_TEMPERATURE`, `AI_MAX_TOKENS`, `AI_SIMILARITY_THRESHOLD`, `AI_CANDIDATE_LIMIT`, `AI_CONTEXT_CHUNK_LIMIT`, `PROMPT_VERSION`, and `PORT`. Configure `ALLOWED_STORAGE_HOSTS` only if URL ingestion is needed. The app refuses startup if the provider key or service secret is missing.

On Render, attach one persistent disk mounted at `/var/data`, set `CHROMA_DIR=/var/data/chroma`, and use the private service URL from Node. Never put the service key or Groq key in Android configuration.

## Local development

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Set GROQ_API_KEY and a random SERVICE_API_KEY in .env
.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Docker binds to `0.0.0.0` and uses the assigned `PORT` (default 8000). Keep Chroma on a persistent volume in deployments.

## Tests

With the service dependencies installed, run `.venv/bin/python -m unittest discover -s tests` from this directory. Scope tests use no paid model calls.
