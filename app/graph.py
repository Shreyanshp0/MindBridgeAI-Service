import asyncio
import heapq
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Callable, TypedDict

import tiktoken
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import get_model_limits, settings
from app.knowledge_scope import can_read, retrieval_filter
from app.prompts import load_prompt
from app.rag_store import get_vector_store, record_knowledge_gap


@lru_cache(maxsize=1)
def _encoder():
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_encoder().encode(text))


def is_prompt_too_large(err: Exception) -> bool:
    msg = str(err).lower()
    return any(
        k in msg
        for k in (
            "413",
            "request too large",
            "context limit",
            "reduce your input",
            "maximum context length",
        )
    )


def _build_groq(model: str, temperature: float, max_tokens: int) -> ChatGroq:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY must be configured for the Groq text provider")
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.llm_timeout_s,
    )


LLM_FACTORIES: dict[str, Callable[[str, float, int], Any]] = {"groq": _build_groq}


@lru_cache(maxsize=settings.llm_client_cache_size)
def _cached_llm(provider: str, model: str, temperature: float, max_tokens: int):
    try:
        factory = LLM_FACTORIES[provider]
    except KeyError as exc:
        raise ValueError(f"Unsupported text LLM provider: {provider}") from exc
    return factory(model, temperature, max_tokens)


@dataclass(frozen=True)
class PipelineSpec:
    system_prompt_file: str
    preferred_category: str
    context_order: tuple[str, ...]
    section_order: tuple[str, ...]
    max_tokens: int


PIPELINES: dict[str, PipelineSpec] = {
    "wellness_chat": PipelineSpec(
        system_prompt_file="wellness_chat.md",
        preferred_category="WELLNESS",
        context_order=("moodSummary", "assessmentSummary", "studySummary"),
        section_order=("history", "sources", "personal_context", "question"),
        max_tokens=settings.ai_max_tokens,
    ),
    "study_coach_chat": PipelineSpec(
        system_prompt_file="study_coach_chat.md",
        preferred_category="EDUCATIONAL",
        context_order=("studySummary", "moodSummary", "assessmentSummary"),
        section_order=("sources", "personal_context", "history", "question"),
        max_tokens=settings.ai_max_tokens,
    ),
}

_CONVERSATION_PIPELINES = {
    "WELLNESS": "wellness_chat",
    "STUDY_PLANNER": "study_coach_chat",
}


class RagState(TypedDict, total=False):
    request_id: str
    user_id: str
    conversation_type: str
    question: str
    personal_context: dict[str, str | None]
    recent_messages: list[dict[str, Any]]
    model: str
    provider: str
    temperature: float
    max_tokens: int
    similarity_threshold: float
    candidate_limit: int
    context_chunk_limit: int
    chunks: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    passing_count: int
    system_prompt: str
    user_prompt: str
    was_trimmed: bool
    retry_attempts: int
    answer: str
    usage: dict[str, int]
    error: str | None


def _pipeline_spec(conversation_type: str) -> PipelineSpec:
    key = _CONVERSATION_PIPELINES.get(conversation_type)
    if key is None:
        raise ValueError("Unsupported conversation type")
    return PIPELINES[key]


def _format_history(messages: list[dict[str, Any]], was_summarized: bool) -> str:
    if not messages:
        return "No recent conversation history available."
    lines = (
        ["[Earlier conversation context was summarized for context budget management]"]
        if was_summarized
        else []
    )
    for msg in messages:
        sender = "MindBridge" if msg.get("role") == "assistant" else "User"
        lines.append(f"{sender}: {msg.get('content', '')}")
    return "\n".join(lines)


def _format_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return (
            "No suitable approved source material was retrieved; answer from general "
            "knowledge and say so when relevant."
        )
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        if meta.get("filename"):
            page = f", Page {meta['page']}" if meta.get("page") is not None else ""
            label = f"Document: {meta['filename']}{page}"
        else:
            label = f"Message ID: {meta.get('sourceId', 'chat')}"
        parts.append(f"[Source {idx} | {label}]\n{chunk['text']}")
    return "\n\n".join(parts)


def _retrieval_priority(metadata: dict[str, Any], preferred_category: str) -> int:
    if metadata.get("sourceType") == "approved_resource":
        category = metadata.get("resourceCategory", "GENERAL")
        return 0 if category == preferred_category else 2
    if metadata.get("sourceType") == "document":
        return 1
    return 3


async def retrieve_node(state: RagState) -> RagState:
    store = get_vector_store()
    conversation_type = state.get("conversation_type", "WELLNESS")
    spec = _pipeline_spec(conversation_type)
    threshold = state.get("similarity_threshold", settings.ai_similarity_threshold)
    k = state.get("candidate_limit", settings.ai_candidate_limit)
    chunk_limit = state.get("context_chunk_limit", settings.ai_context_chunk_limit)

    search_filter = retrieval_filter(state["user_id"])
    async_search = getattr(store, "asimilarity_search_with_relevance_scores", None)
    if async_search is not None:
        raw_results = await async_search(
            state["question"],
            k=k,
            filter=search_filter,
        )
    else:
        raw_results = await asyncio.to_thread(
            store.similarity_search_with_relevance_scores,
            state["question"],
            k=k,
            filter=search_filter,
        )

    passing = [
        (doc, score)
        for doc, score in raw_results
        if score >= threshold and can_read(doc.metadata or {}, state["user_id"])
    ]
    selected = heapq.nsmallest(
        chunk_limit,
        passing,
        key=lambda item: (
            _retrieval_priority(item[0].metadata or {}, spec.preferred_category),
            -item[1],
        ),
    )

    chunks = []
    citations = []
    for doc, score in selected:
        meta = doc.metadata or {}
        text = (doc.page_content or "").strip()
        chunks.append({"text": text, "metadata": meta})
        snippet = (
            f"{text[: settings.source_snippet_max_chars]}..."
            if len(text) > settings.source_snippet_max_chars
            else text
        )
        citations.append(
            {
                "sourceType": meta.get("sourceType", "document"),
                "documentId": meta.get("documentId") or meta.get("sourceId"),
                "title": meta.get("filename", "Approved resource"),
                "page": meta.get("page"),
                "chunk": meta.get("chunkIndex"),
                "snippet": snippet,
                "similarityScore": round(float(score), 3),
            }
        )

    if not passing:
        await asyncio.to_thread(record_knowledge_gap, state["question"], conversation_type)

    return {
        "chunks": chunks,
        "citations": citations,
        "passing_count": len(passing),
    }


def _assemble_prompts(
    state: RagState,
    chunks: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    was_trimmed: bool,
):
    conversation_type = state.get("conversation_type", "WELLNESS")
    spec = _pipeline_spec(conversation_type)
    system_prompt = load_prompt(spec.system_prompt_file)
    was_summarized = len(state.get("recent_messages", [])) > len(messages)
    history_text = _format_history(messages, was_summarized)
    context_text = _format_context(chunks)
    personal_context = state.get("personal_context") or {}
    personal_context_text = "\n".join(
        f"{key}: {personal_context[key]}"
        for key in spec.context_order
        if personal_context.get(key)
    ) or "No authorized personal summaries were supplied."

    sections = {
        "history": ("Recent conversation:", history_text),
        "sources": ("Relevant approved resources and permitted private documents:", context_text),
        "personal_context": (
            "Authorized personal summaries supplied by the application:",
            personal_context_text,
        ),
        "question": ("Question:", state["question"]),
    }
    user_parts: list[str] = []
    for section in spec.section_order:
        heading, body = sections[section]
        user_parts.extend([heading, body, ""])
    if was_trimmed:
        user_parts.extend(
            ["[Note: Response context was prioritized for relevance within context window limits]"]
        )
    return system_prompt, "\n".join(user_parts).rstrip()


def _history_token_cost(message: dict[str, Any]) -> int:
    sender = "MindBridge" if message.get("role") == "assistant" else "User"
    return count_tokens(f"{sender}: {message.get('content', '')}")


def _chunk_token_cost(chunk: dict[str, Any], index: int) -> int:
    metadata = chunk.get("metadata", {})
    if metadata.get("filename"):
        page = f", Page {metadata['page']}" if metadata.get("page") is not None else ""
        label = f"Document: {metadata['filename']}{page}"
    else:
        label = f"Message ID: {metadata.get('sourceId', 'chat')}"
    return count_tokens(f"[Source {index} | {label}]\n{chunk.get('text', '')}")


def build_prompt_node(state: RagState) -> RagState:
    limits = get_model_limits(state.get("model"))
    max_prompt_tokens = limits["max_prompt_tokens"]
    chunks = list(state.get("chunks", []))
    messages = list(state.get("recent_messages", []))
    history_costs = [_history_token_cost(message) for message in messages]
    chunk_costs = [_chunk_token_cost(chunk, index) for index, chunk in enumerate(chunks, 1)]
    was_trimmed = False

    system_prompt, user_prompt = _assemble_prompts(state, chunks, messages, was_trimmed)
    running_total = count_tokens(system_prompt) + count_tokens(user_prompt)
    running_total += max(16, 2 * (len(history_costs) + len(chunk_costs)))

    while running_total > max_prompt_tokens and messages:
        was_trimmed = True
        messages.pop(0)
        running_total -= history_costs.pop(0)
    while running_total > max_prompt_tokens and chunks:
        was_trimmed = True
        chunks.pop()
        running_total -= chunk_costs.pop()

    system_prompt, user_prompt = _assemble_prompts(state, chunks, messages, was_trimmed)
    exact_total = count_tokens(system_prompt) + count_tokens(user_prompt)
    if exact_total > max_prompt_tokens:
        deficit = exact_total - max_prompt_tokens + 16
        while deficit > 0 and messages:
            was_trimmed = True
            messages.pop(0)
            deficit -= history_costs.pop(0)
        while deficit > 0 and chunks:
            was_trimmed = True
            chunks.pop()
            deficit -= chunk_costs.pop()
        system_prompt, user_prompt = _assemble_prompts(state, chunks, messages, was_trimmed)

    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "was_trimmed": was_trimmed,
        "retry_attempts": state.get("retry_attempts", 0),
    }


def _make_llm(state: RagState, model: str | None = None):
    return _cached_llm(
        state.get("provider", settings.text_llm_provider),
        model or state.get("model") or settings.text_llm_model,
        state.get("temperature", settings.ai_temperature),
        state.get("max_tokens", settings.ai_max_tokens),
    )


def _status_code(error: Exception) -> int | None:
    code = getattr(error, "status_code", None)
    if code is None:
        code = getattr(getattr(error, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def _is_retryable(error: Exception) -> bool:
    status = _status_code(error)
    return status == 429 or (status is not None and 500 <= status <= 599)


async def _retry_delay(attempt: int) -> None:
    base = settings.llm_retry_base_ms / 1000
    await asyncio.sleep(base * (2**attempt) + random.uniform(0, base * 0.25))


async def _invoke_with_retry(state: RagState, messages: list):
    model = state.get("model") or settings.text_llm_model
    fallback = settings.llm_fallback_model
    retries = max(0, settings.llm_max_retries)
    for attempt in range(retries + 1):
        try:
            return await _make_llm(state, model).ainvoke(messages), model, attempt
        except Exception as exc:
            if is_prompt_too_large(exc):
                raise
            if not _is_retryable(exc):
                raise
            if attempt < retries:
                await _retry_delay(attempt)
                continue
            if not fallback or fallback == model:
                raise
            return await _make_llm(state, fallback).ainvoke(messages), fallback, attempt + 1


async def generate_node(state: RagState) -> RagState:
    messages = [
        SystemMessage(content=state["system_prompt"]),
        HumanMessage(content=state["user_prompt"]),
    ]
    try:
        resp, used_model, retries = await _invoke_with_retry(state, messages)
        retry_attempts = state.get("retry_attempts", 0) + retries
        meta_usage = (resp.response_metadata or {}).get("token_usage") or {}
        usage = {
            "inputTokens": meta_usage.get("prompt_tokens", 0),
            "outputTokens": meta_usage.get("completion_tokens", 0),
            "totalTokens": meta_usage.get("total_tokens", 0),
        }
        return {
            "answer": resp.content,
            "usage": usage,
            "error": None,
            "model": used_model,
            "provider": state.get("provider", settings.text_llm_provider),
            "retry_attempts": retry_attempts,
        }
    except Exception as exc:
        if is_prompt_too_large(exc) and state.get("retry_attempts", 0) == 0:
            return {"error": "PROMPT_TOO_LARGE"}
        raise


def shrink_and_retry_node(state: RagState) -> RagState:
    reduced_chunks = state.get("chunks", [])[:2]
    reduced_msgs = state.get("recent_messages", [])[-3:]
    sys_prompt, user_prompt = _assemble_prompts(state, reduced_chunks, reduced_msgs, True)
    return {
        "chunks": reduced_chunks,
        "recent_messages": reduced_msgs,
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "was_trimmed": True,
        "retry_attempts": state.get("retry_attempts", 0) + 1,
        "error": None,
    }


def _route_after_generate(state: RagState) -> str:
    return "shrink_and_retry" if state.get("error") == "PROMPT_TOO_LARGE" else END


def build_rag_graph():
    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("build_prompt", build_prompt_node)
    graph.add_node("generate", generate_node)
    graph.add_node("shrink_and_retry", shrink_and_retry_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "build_prompt")
    graph.add_edge("build_prompt", "generate")
    graph.add_conditional_edges(
        "generate",
        _route_after_generate,
        {"shrink_and_retry": "shrink_and_retry", END: END},
    )
    graph.add_edge("shrink_and_retry", "generate")
    return graph.compile()


rag_graph = build_rag_graph()
wellness_graph = rag_graph
study_planner_graph = rag_graph


def get_rag_graph(conversation_type: str):
    _pipeline_spec(conversation_type)
    return rag_graph


def compute_confidence(citations: list[dict[str, Any]], passing_count: int) -> dict[str, Any]:
    threshold = settings.ai_similarity_threshold
    top_scores = [
        citation["similarityScore"]
        for citation in citations
        if isinstance(citation.get("similarityScore"), (int, float))
        and citation["similarityScore"] >= threshold
    ][:3]
    if passing_count <= 0 or not top_scores:
        return {"level": "LOW"}
    average = sum(top_scores) / len(top_scores)
    level = (
        "HIGH"
        if average >= settings.confidence_high_threshold
        else "MEDIUM"
        if average >= settings.confidence_medium_threshold
        else "LOW"
    )
    return {"level": level}


async def stream_rag_ask(initial_state: RagState):
    yield {"event": "thinking", "data": {"phase": "retrieving_context"}}
    state: RagState = {**initial_state, **await retrieve_node(initial_state)}
    state = {**state, **build_prompt_node(state)}

    yield {"event": "thinking", "data": {"phase": "generating_response"}}
    accumulated = ""
    retry_attempts = 0
    primary = state.get("model") or settings.text_llm_model
    model = primary
    fallback_used = False
    emitted_any = False
    attempt = 0
    retries = max(0, settings.llm_max_retries)

    while True:
        try:
            llm = _make_llm(state, model)
            async for chunk in llm.astream(
                [
                    SystemMessage(content=state["system_prompt"]),
                    HumanMessage(content=state["user_prompt"]),
                ]
            ):
                delta = chunk.content or ""
                if delta:
                    emitted_any = True
                    accumulated += delta
                    yield {"event": "delta", "data": {"delta": delta}}
            break
        except Exception as exc:
            if emitted_any or is_prompt_too_large(exc) or not _is_retryable(exc):
                if is_prompt_too_large(exc) and not emitted_any and not state.get("retry_attempts"):
                    state = {**state, **shrink_and_retry_node(state)}
                    retry_attempts += 1
                    continue
                raise
            if attempt < retries:
                await _retry_delay(attempt)
                attempt += 1
                retry_attempts += 1
                continue
            if not fallback_used and settings.llm_fallback_model and settings.llm_fallback_model != model:
                model = settings.llm_fallback_model
                fallback_used = True
                attempt = 0
                retry_attempts += 1
                continue
            raise

    confidence = compute_confidence(state.get("citations", []), state.get("passing_count", 0))
    yield {
        "event": "complete",
        "data": {
            "answer": accumulated,
            "conversationType": state.get("conversation_type", "WELLNESS"),
            "confidence": confidence,
            "sources": state.get("citations", []),
            "model": model,
            "provider": state.get("provider", settings.text_llm_provider),
            "promptVersion": settings.prompt_version,
            "contextTrimmed": bool(state.get("was_trimmed")),
            "retryAttempts": retry_attempts,
        },
    }


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


async def generate_study_plan_json(payload: dict[str, Any]) -> dict[str, Any]:
    today = datetime.now(timezone.utc).date().isoformat()
    existing_subjects = payload.get("existingSubjects") or []
    allowed_subject_ids = {s["id"] for s in existing_subjects if isinstance(s, dict) and s.get("id")}

    system_prompt = (
        "You are an evidence-based academic study planner. "
        "Return ONLY a single valid JSON object (no markdown fences, no commentary) with exact keys: "
        '"title" (string), "summary" (string), and "sessions" (non-empty array). '
        "Each item in sessions must have: "
        '"subjectId" (string from the supplied existingSubjects IDs, or null if general), '
        '"title" (string), "description" (string), '
        '"date" (YYYY-MM-DD, never earlier than today), '
        '"startTime" (24h HH:MM), "endTime" (24h HH:MM), '
        '"durationMinutes" (integer 1..1440), '
        '"sessionType" ("FOCUS" | "SHORT_BREAK" | "LONG_BREAK"), '
        '"priority" ("LOW" | "MEDIUM" | "HIGH"). '
        "Use available data only; never invent deadlines, preferences, or clinical claims. "
        "Respect availabilityContext, existing commitments, and recovery breaks."
    )
    user_prompt = json.dumps(
        {
            "today": today,
            "studentRequirements": payload.get("studentRequirements", ""),
            "existingSubjects": existing_subjects,
            "availabilityContext": payload.get("availabilityContext", "Unavailable"),
            "personalContext": payload.get("personalContext", {}),
            "educationalSources": payload.get("educationalSources", []),
        },
        ensure_ascii=False,
    )
    state: RagState = {
        "provider": settings.text_llm_provider,
        "model": settings.text_llm_model,
        "temperature": settings.ai_temperature,
        "max_tokens": max(settings.ai_max_tokens, 1536),
    }
    resp, _used_model, _retries = await _invoke_with_retry(
        state,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
    )
    decoded = json.loads(_strip_json_fences(resp.content or ""))
    if not isinstance(decoded, dict) or not isinstance(decoded.get("sessions"), list) or not decoded["sessions"]:
        raise ValueError("AI service returned an invalid study plan structure")

    normalized_sessions = []
    for item in decoded["sessions"]:
        if not isinstance(item, dict):
            continue
        subject_id = item.get("subjectId")
        if subject_id not in allowed_subject_ids:
            subject_id = None
        session_date = str(item.get("date") or today)
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", session_date) or session_date < today:
            session_date = today
        session_type = item.get("sessionType")
        if session_type not in {"FOCUS", "SHORT_BREAK", "LONG_BREAK"}:
            session_type = "FOCUS"
        priority = item.get("priority")
        if priority not in {"LOW", "MEDIUM", "HIGH"}:
            priority = "MEDIUM"
        session_entry: dict[str, Any] = {
            "subjectId": subject_id,
            "title": str(item.get("title") or "Study Session").strip()[:300] or "Study Session",
            "description": str(item.get("description") or "")[:2000],
            "date": session_date,
            "sessionType": session_type,
            "priority": priority,
        }
        start_time = item.get("startTime")
        end_time = item.get("endTime")
        if isinstance(start_time, str) and re.match(r"^([01]\d|2[0-3]):[0-5]\d$", start_time):
            session_entry["startTime"] = start_time
        if isinstance(end_time, str) and re.match(r"^([01]\d|2[0-3]):[0-5]\d$", end_time):
            session_entry["endTime"] = end_time
        duration = item.get("durationMinutes")
        if isinstance(duration, int) and 1 <= duration <= 1440:
            session_entry["durationMinutes"] = duration
        normalized_sessions.append(session_entry)

    if not normalized_sessions:
        raise ValueError("AI service returned no valid study sessions")

    return {
        "requestId": payload.get("requestId"),
        "title": str(decoded.get("title") or "Personalized Study Plan").strip()[:300] or "Personalized Study Plan",
        "summary": str(decoded.get("summary") or "")[:4000],
        "sessions": normalized_sessions,
    }
