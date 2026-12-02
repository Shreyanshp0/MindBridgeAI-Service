from functools import lru_cache
from typing import Any, TypedDict

import tiktoken
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import GLOBAL_SYSTEM_PROMPT, get_model_limits, settings
from app.knowledge_scope import can_read, retrieval_filter
from app.rag_store import get_vector_store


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
        for k in ("413", "request too large", "context limit", "reduce your input", "maximum context length")
    )


class RagState(TypedDict, total=False):
    user_id: str
    question: str
    personal_context: dict[str, str | None]
    recent_messages: list[dict[str, Any]]
    model: str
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


def _format_history(messages: list[dict[str, Any]], was_summarized: bool) -> str:
    if not messages:
        return "No recent conversation history available."
    lines = ["[Earlier conversation context was summarized for context budget management]"] if was_summarized else []
    for msg in messages:
        sender = "MindBridge" if msg.get("role") == "assistant" else "User"
        lines.append(f"{sender}: {msg.get('content', '')}")
    return "\n".join(lines)


def _format_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "No suitable approved source material was retrieved; answer from general knowledge and say so when relevant."
    parts = []
    for idx, c in enumerate(chunks, start=1):
        meta = c.get("metadata", {})
        if meta.get("filename"):
            page = f", Page {meta['page']}" if meta.get("page") is not None else ""
            label = f"Document: {meta['filename']}{page}"
        else:
            label = f"Message ID: {meta.get('sourceId', 'chat')}"
        parts.append(f"[Source {idx} | {label}]\n{c['text']}")
    return "\n\n".join(parts)


def retrieve_node(state: RagState) -> RagState:
    store = get_vector_store()
    threshold = state.get("similarity_threshold", settings.ai_similarity_threshold)
    k = state.get("candidate_limit", settings.ai_candidate_limit)
    chunk_limit = state.get("context_chunk_limit", settings.ai_context_chunk_limit)

    raw_results = store.similarity_search_with_relevance_scores(
        state["question"], k=k, filter=retrieval_filter(state["user_id"]),
    )

    passing = [(doc, score) for doc, score in raw_results if score >= threshold and can_read(doc.metadata or {}, state["user_id"])]
    selected = passing[:chunk_limit]

    chunks = []
    citations = []
    for doc, score in selected:
        meta = doc.metadata or {}
        text = (doc.page_content or "").strip()
        chunks.append({"text": text, "metadata": meta})
        snippet = f"{text[:280]}..." if len(text) > 280 else text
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

    return {
        "chunks": chunks,
        "citations": citations,
        "passing_count": len(passing),
    }


def _assemble_prompts(state: RagState, chunks: list[dict[str, Any]], messages: list[dict[str, Any]], was_trimmed: bool):
    sys_parts = [GLOBAL_SYSTEM_PROMPT]
    system_prompt = "\n\n".join(sys_parts)

    was_summarized = len(state.get("recent_messages", [])) > len(messages)
    history_text = _format_history(messages, was_summarized)
    context_text = _format_context(chunks)

    user_parts = [
        "Recent conversation:",
        history_text,
        "",
        "Relevant context from approved resources and permitted private documents:",
        context_text,
        "",
        "Relevant personal context supplied by the application (may be empty):",
        str(state.get("personal_context") or {}),
        "",
        f"Question: {state['question']}",
    ]
    if was_trimmed:
        user_parts.extend(["", "[Note: Response context was prioritized for relevance within context window limits]"])

    return system_prompt, "\n".join(user_parts)


def build_prompt_node(state: RagState) -> RagState:
    limits = get_model_limits(state.get("model"))
    max_tokens = limits["max_prompt_tokens"]

    chunks = list(state.get("chunks", []))
    messages = list(state.get("recent_messages", []))
    was_trimmed = False

    sys_prompt, user_prompt = _assemble_prompts(state, chunks, messages, was_trimmed)
    while count_tokens(sys_prompt) + count_tokens(user_prompt) > max_tokens and (len(messages) > 2 or len(chunks) > 1):
        was_trimmed = True
        if len(messages) > 2:
            messages = messages[1:]
        elif len(chunks) > 1:
            chunks = chunks[:-1]
        sys_prompt, user_prompt = _assemble_prompts(state, chunks, messages, was_trimmed)

    return {
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "was_trimmed": was_trimmed,
        "retry_attempts": state.get("retry_attempts", 0),
    }


def _make_llm(state: RagState) -> ChatGroq:
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=state.get("model") or settings.groq_model,
        temperature=state.get("temperature", settings.ai_temperature),
        max_tokens=state.get("max_tokens", settings.ai_max_tokens),
    )


async def generate_node(state: RagState) -> RagState:
    llm = _make_llm(state)
    try:
        resp = await llm.ainvoke([
            SystemMessage(content=state["system_prompt"]),
            HumanMessage(content=state["user_prompt"]),
        ])
        meta_usage = (resp.response_metadata or {}).get("token_usage") or {}
        usage = {
            "inputTokens": meta_usage.get("prompt_tokens", 0),
            "outputTokens": meta_usage.get("completion_tokens", 0),
            "totalTokens": meta_usage.get("total_tokens", 0),
        }
        return {"answer": resp.content, "usage": usage, "error": None}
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
    graph.add_conditional_edges("generate", _route_after_generate, {"shrink_and_retry": "shrink_and_retry", END: END})
    graph.add_edge("shrink_and_retry", "generate")
    return graph.compile()


rag_graph = build_rag_graph()


def compute_confidence(citations: list[dict[str, Any]], passing_count: int) -> dict[str, Any]:
    top_scores = [c["similarityScore"] for c in citations if isinstance(c.get("similarityScore"), (int, float)) and c["similarityScore"] >= 0.5][:3]
    if passing_count <= 0 or not top_scores:
        return {"level": "LOW"}
    avg = sum(top_scores) / len(top_scores)
    level = "HIGH" if avg >= 0.75 else "MEDIUM" if avg >= 0.68 else "LOW"
    return {"level": level}


async def stream_rag_ask(initial_state: RagState):
    yield {"event": "thinking", "data": {"phase": "retrieving_context"}}
    retrieved = retrieve_node(initial_state)
    state: RagState = {**initial_state, **retrieved}
    prompt_state = build_prompt_node(state)
    state = {**state, **prompt_state}

    yield {"event": "thinking", "data": {"phase": "generating_response"}}
    llm = _make_llm(state)
    accumulated = ""
    emitted_any = False

    try:
        async for chunk in llm.astream([
            SystemMessage(content=state["system_prompt"]),
            HumanMessage(content=state["user_prompt"]),
        ]):
            delta = chunk.content or ""
            if delta:
                emitted_any = True
                accumulated += delta
                yield {"event": "delta", "data": {"delta": delta}}
    except Exception as exc:
        if is_prompt_too_large(exc) and not emitted_any:
            state = {**state, **shrink_and_retry_node(state)}
            async for chunk in llm.astream([
                SystemMessage(content=state["system_prompt"]),
                HumanMessage(content=state["user_prompt"]),
            ]):
                delta = chunk.content or ""
                if delta:
                    accumulated += delta
                    yield {"event": "delta", "data": {"delta": delta}}
        else:
            raise

    confidence = compute_confidence(state.get("citations", []), state.get("passing_count", 0))
    yield {
        "event": "complete",
        "data": {
            "answer": accumulated,
            "confidence": confidence,
            "sources": state.get("citations", []),
            "model": state.get("model") or settings.groq_model,
            "provider": "groq",
            "promptVersion": settings.prompt_version,
            "contextTrimmed": bool(state.get("was_trimmed")),
            "retryAttempts": state.get("retry_attempts", 0),
        },
    }
