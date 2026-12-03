import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.graph import compute_confidence, generate_study_plan_json, get_rag_graph, retrieve_node, stream_rag_ask
from app.rag_store import (
    get_qdrant_client,
    get_vector_store,
    ingest_document,
    list_knowledge_gaps,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("mindbridge.rag")


def log_failure(event: str, request_id: str, exc: Exception, **fields):
    logger.error(json.dumps({"event": event, "requestId": request_id, "exceptionType": type(exc).__name__, **fields}))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    provider_key = {
        "groq": settings.groq_api_key,
        "gemini": settings.gemini_api_key,
    }.get(settings.text_llm_provider, "")
    if (
        len(settings.service_api_key) < 32
        or settings.service_api_key.startswith("replace-")
        or not provider_key
        or provider_key.startswith("replace-")
    ):
        raise RuntimeError(
            "SERVICE_API_KEY (at least 32 characters) and the configured text LLM key "
            "must be configured"
        )
    get_vector_store()
    yield


app = FastAPI(title="MindBridge AI Service", version="1.0.0", lifespan=lifespan)


class RecentMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AskOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(default=settings.ai_temperature, ge=0, le=1)
    maxTokens: int = Field(default=settings.ai_max_tokens, ge=1, le=2048)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requestId: str = Field(min_length=1, max_length=100)
    userId: str = Field(min_length=1, max_length=100)
    conversationId: str = Field(min_length=1, max_length=100)
    conversationType: Literal["WELLNESS", "STUDY_PLANNER"]
    message: str = Field(min_length=1, max_length=10000)
    recentMessages: list[RecentMessage] = Field(default_factory=list, max_length=20)
    context: dict[str, str | None] = Field(default_factory=dict)
    options: AskOptions = Field(default_factory=AskOptions)
    stream: bool = False

    @field_validator("context")
    @classmethod
    def limit_context(cls, value):
        if len(value) > 3 or sum(len(item or "") for item in value.values()) > 8000:
            raise ValueError("context exceeds the allowed size")
        return value

    @field_validator("message")
    @classmethod
    def nonblank_message(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requestId: str = Field(min_length=1, max_length=100)
    userId: str = Field(min_length=1, max_length=100)
    query: str = Field(min_length=1, max_length=5000)
    conversationType: Literal["WELLNESS", "STUDY_PLANNER"]
    limit: int = Field(default=5, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    documentId: str = Field(min_length=1, max_length=100)
    tenantType: Literal["global", "user"]
    resourceCategory: Literal["WELLNESS", "EDUCATIONAL", "GENERAL"] = "GENERAL"
    filename: str = Field(min_length=1, max_length=255)
    mimeType: str = Field(min_length=1, max_length=100)
    storageUrl: str | None = Field(default=None, max_length=2048)
    contentBase64: str | None = Field(default=None, max_length=14_000_000)

    @model_validator(mode="after")
    def require_one_source(self):
        if bool(self.storageUrl) == bool(self.contentBase64):
            raise ValueError("provide exactly one storageUrl or contentBase64")
        return self


class StudyPlanSubject(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)


class StudyPlanRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    requestId: str = Field(min_length=1, max_length=100)
    userId: str = Field(min_length=1, max_length=100)
    studentRequirements: str = Field(min_length=1, max_length=5000)
    existingSubjects: list[StudyPlanSubject] = Field(default_factory=list, max_length=100)
    availabilityContext: str = Field(default="Unavailable", max_length=5000)
    personalContext: dict[str, Any] = Field(default_factory=dict)
    educationalSources: list[dict[str, Any]] = Field(default_factory=list)


async def require_service_key(x_service_api_key: str | None = Header(default=None)):
    if not x_service_api_key or not hmac.compare_digest(x_service_api_key.encode(), settings.service_api_key.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid4())
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception as exc:
        log_failure("request_failed", request_id, exc, path=request.url.path)
        response = JSONResponse(status_code=500, content={"detail": "AI service request failed"})
    response.headers["X-Request-Id"] = request_id
    logger.info(json.dumps({"event": "request_complete", "requestId": request_id, "path": request.url.path, "status": response.status_code}))
    return response


@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/ready")
async def readiness():
    llm_key = (
        settings.groq_api_key
        if settings.text_llm_provider == "groq"
        else settings.gemini_api_key
    )
    livekit_values = (
        settings.livekit_url,
        settings.livekit_api_key,
        settings.livekit_api_secret,
    )
    checks = {
        "qdrant": False,
        "llm": bool(llm_key and not llm_key.startswith("replace-")),
        "livekit": all(value and not value.startswith("replace-") for value in livekit_values),
    }
    try:
        get_qdrant_client().get_collection(settings.qdrant_collection)
        checks["qdrant"] = True
    except Exception as exc:
        logger.warning(
            json.dumps(
                {
                    "event": "readiness_check_failed",
                    "check": "qdrant",
                    "exceptionType": type(exc).__name__,
                }
            )
        )
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )


@app.get("/admin/knowledge-gaps", dependencies=[Depends(require_service_key)])
async def knowledge_gaps(
    request: Request,
    limit: int = Query(
        default=settings.knowledge_gaps_default_limit,
        ge=1,
        le=settings.knowledge_gaps_max_limit,
    )
):
    try:
        return {"items": await asyncio.to_thread(list_knowledge_gaps, limit)}
    except Exception as exc:
        log_failure("knowledge_gaps_failed", request.state.request_id, exc)
        raise HTTPException(status_code=502, detail="Knowledge gap retrieval failed") from None


@app.post("/ingest", dependencies=[Depends(require_service_key)])
async def ingest(req: IngestRequest, request: Request, x_authenticated_user_id: str | None = Header(default=None, min_length=1, max_length=100)):
    if req.tenantType == "user" and not x_authenticated_user_id:
        raise HTTPException(status_code=401, detail="Authenticated user identity is required")
    tenant_id = x_authenticated_user_id if req.tenantType == "user" else "mindbridge"
    try:
        return await ingest_document(
            document_id=req.documentId,
            tenant_type=req.tenantType,
            tenant_id=tenant_id,
            filename=req.filename,
            mime_type=req.mimeType,
            storage_url=req.storageUrl,
            content_base64=req.contentBase64,
            resource_category=req.resourceCategory,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log_failure("ingestion_failed", request.state.request_id, exc, documentId=req.documentId)
        raise HTTPException(status_code=500, detail="Document ingestion failed") from None


@app.post("/ask", dependencies=[Depends(require_service_key)])
async def ask(req: AskRequest):
    request_id = req.requestId
    history = [{"role": item.role, "content": item.content} for item in req.recentMessages]
    state = {
        "request_id": request_id,
        "user_id": req.userId,
        "conversation_type": req.conversationType,
        "question": req.message.strip(),
        "recent_messages": history,
        "personal_context": req.context,
        "model": settings.text_llm_model,
        "temperature": req.options.temperature,
        "max_tokens": req.options.maxTokens,
        "similarity_threshold": settings.ai_similarity_threshold,
        "candidate_limit": settings.ai_candidate_limit,
        "context_chunk_limit": settings.ai_context_chunk_limit,
    }
    if req.stream:
        async def event_stream():
            import json
            try:
                async for item in stream_rag_ask(state):
                    yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
            except Exception as exc:
                log_failure("stream_generation_failed", request_id, exc)
                yield 'event: error\ndata: {"message":"AI service request failed"}\n\n'
        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        result = await get_rag_graph(req.conversationType).ainvoke(state)
    except Exception as exc:
        log_failure("generation_failed", request_id, exc)
        provider_status = getattr(exc, "status_code", None)
        if provider_status == 429:
            raise HTTPException(status_code=503, detail="AI service is busy. Please try again later.") from None
        if provider_status == 408 or isinstance(exc, (TimeoutError, httpx.TimeoutException)) or "timeout" in type(exc).__name__.lower():
            raise HTTPException(status_code=504, detail="AI service timed out. Please try again.") from None
        raise HTTPException(status_code=502, detail="AI service could not complete the request") from None
    citations = result.get("citations", [])
    return {
        "requestId": request_id,
        "conversationType": req.conversationType,
        "answer": result.get("answer", ""),
        "sources": citations,
        "confidence": compute_confidence(citations, result.get("passing_count", 0)),
        "model": result.get("model", settings.text_llm_model),
        "provider": result.get("provider", settings.text_llm_provider),
        "promptVersion": settings.prompt_version,
        "usage": result.get("usage", {}),
    }


@app.post("/retrieve", dependencies=[Depends(require_service_key)])
async def retrieve(req: RetrieveRequest, request: Request):
    try:
        result = await retrieve_node({
            "user_id": req.userId,
            "conversation_type": req.conversationType,
            "question": req.query,
            "candidate_limit": min(settings.ai_candidate_limit, req.limit * 2),
            "context_chunk_limit": req.limit,
        })
    except Exception as exc:
        log_failure("retrieval_failed", request.state.request_id, exc)
        raise HTTPException(status_code=502, detail="Approved knowledge retrieval failed") from None
    return {
        "requestId": req.requestId,
        "conversationType": req.conversationType,
        "sources": result["citations"],
    }


@app.post("/v1/study_plan", dependencies=[Depends(require_service_key)])
async def study_plan(req: StudyPlanRequest, request: Request):
    try:
        return await generate_study_plan_json(req.model_dump())
    except (ValueError, json.JSONDecodeError) as exc:
        log_failure("study_plan_invalid_output", request.state.request_id, exc)
        raise HTTPException(status_code=502, detail="AI service returned an invalid study plan") from None
    except Exception as exc:
        log_failure("study_plan_failed", request.state.request_id, exc)
        provider_status = getattr(exc, "status_code", None)
        if provider_status == 429:
            raise HTTPException(status_code=503, detail="AI service is busy. Please try again later.") from None
        if provider_status == 408 or isinstance(exc, (TimeoutError, httpx.TimeoutException)) or "timeout" in type(exc).__name__.lower():
            raise HTTPException(status_code=504, detail="AI service timed out. Please try again.") from None
        raise HTTPException(status_code=502, detail="AI service could not generate the study plan") from None
