import base64
import hashlib
import hashlib
import ipaddress
import io
import os
import socket
import tempfile
import time
import unicodedata
from collections import OrderedDict
from datetime import UTC, datetime
from threading import RLock
from pathlib import Path
from urllib.parse import urlparse
from functools import lru_cache
from uuid import uuid4, uuid5, NAMESPACE_URL

import docx2txt
import httpx
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from app.config import settings


class QueryEmbeddingCache:
    def __init__(self, max_size: int, ttl_s: float, clock=time.monotonic) -> None:
        self._max_size = max(0, max_size)
        self._ttl_s = max(0.0, ttl_s)
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()
        self._lock = RLock()

    def get_or_compute(self, query: str, compute) -> list[float]:
        normalized = " ".join(unicodedata.normalize("NFKC", query).casefold().split())
        key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        now = self._clock()
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                expires_at, vector = cached
                if expires_at > now:
                    self._entries.move_to_end(key)
                    return vector
                del self._entries[key]

        vector = compute()
        if self._max_size and self._ttl_s:
            with self._lock:
                self._entries[key] = (self._clock() + self._ttl_s, vector)
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_size:
                    self._entries.popitem(last=False)
        return vector


_query_embedding_cache = QueryEmbeddingCache(
    settings.embed_cache_size, settings.embed_cache_ttl_s
)


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    model = TextEmbedding(model_name=settings.embedding_model, threads=1)
    sparse_model = FastEmbedSparse(model_name=settings.sparse_model)

    class FastEmbedAdapter(Embeddings):
        sparse_embedding = sparse_model

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [vector.tolist() for vector in model.passage_embed(texts)]

        def embed_query(self, text: str) -> list[float]:
            return _query_embedding_cache.get_or_compute(
                text, lambda: next(model.query_embed(text)).tolist()
            )

    return FastEmbedAdapter()


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if not settings.qdrant_url or not settings.qdrant_api_key:
        raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be configured")
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=10)
    try:
        if not client.collection_exists(settings.qdrant_collection):
            client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=models.VectorParams(
                    size=len(get_embeddings().embed_query("MindBridge collection dimension")),
                    distance=models.Distance.COSINE,
                ),
                sparse_vectors_config={
                    "langchain-sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                },
            )
    except Exception:
        if not client.collection_exists(settings.qdrant_collection):
            raise
    for field in ("tenantType", "tenantId", "knowledgeScope", "visibility", "documentId"):
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name=f"metadata.{field}",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    return client


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
        distance="Cosine",
        retrieval_mode=RetrievalMode.HYBRID,
        sparse_embedding=get_embeddings().sparse_embedding,
    )


def record_knowledge_gap(question: str, pipeline: str) -> dict[str, str]:
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    gap = {
        "question_hash": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "pipeline": pipeline,
        "ts": datetime.now(UTC).isoformat(),
    }
    client = get_qdrant_client()
    collection = settings.knowledge_gaps_collection
    if not client.collection_exists(collection):
        try:
            client.create_collection(collection_name=collection, vectors_config={})
        except Exception:
            if not client.collection_exists(collection):
                raise
    client.upsert(
        collection_name=collection,
        points=[models.PointStruct(id=str(uuid4()), vector={}, payload=gap)],
        wait=True,
    )
    return gap


def list_knowledge_gaps(limit: int) -> list[dict]:
    client = get_qdrant_client()
    collection = settings.knowledge_gaps_collection
    if not client.collection_exists(collection):
        return []
    points, _ = client.scroll(
        collection_name=collection,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    return sorted(
        (point.payload or {} for point in points),
        key=lambda item: item.get("ts", ""),
        reverse=True,
    )


async def _fetch_bytes(storage_url: str | None, content_base64: str | None) -> bytes:
    if content_base64:
        try:
            raw = base64.b64decode(content_base64, validate=True)
        except Exception as exc:
            raise ValueError("Invalid base64 document") from exc
        if len(raw) > 10 * 1024 * 1024:
            raise ValueError("Document exceeds the 10 MB limit")
        return raw
    if not storage_url:
        raise ValueError("Either storageUrl or contentBase64 is required")
    parsed = urlparse(storage_url)
    allowed_hosts = {host.strip().lower() for host in settings.allowed_storage_hosts.split(",") if host.strip()}
    if parsed.scheme != "https" or not parsed.hostname or parsed.hostname.lower() not in allowed_hosts:
        raise ValueError("Storage URL host is not allowed")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        if any(ipaddress.ip_address(item[4][0]).is_private or ipaddress.ip_address(item[4][0]).is_loopback for item in addresses):
            raise ValueError("Storage URL host is not allowed")
    except OSError as exc:
        raise ValueError("Storage URL host could not be resolved") from exc
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
        async with client.stream("GET", storage_url) as resp:
            resp.raise_for_status()
            chunks = []
            size = 0
            async for chunk in resp.aiter_bytes():
                size += len(chunk)
                if size > 10 * 1024 * 1024:
                    raise ValueError("Document exceeds the 10 MB limit")
                chunks.append(chunk)
            return b"".join(chunks)


def _extract_pages(raw_bytes: bytes, filename: str, mime_type: str) -> list[tuple[str, int | None]]:
    lower_name = (filename or "").lower()
    lower_mime = (mime_type or "").lower()

    if "pdf" in lower_mime or lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((text, idx))
        return pages

    if "word" in lower_mime or "officedocument" in lower_mime or lower_name.endswith((".docx", ".doc")):
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        try:
            text = (docx2txt.process(tmp_path) or "").strip()
        finally:
            os.unlink(tmp_path)
        return [(text, None)] if text else []

    if not lower_name.endswith(".txt") and "text/plain" not in lower_mime:
        raise ValueError("Only PDF, DOCX, and TXT files are supported")
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    return [(text, None)] if text else []


async def ingest_document(
    *,
    document_id: str,
    tenant_type: str,
    tenant_id: str,
    filename: str,
    mime_type: str = "",
    storage_url: str | None = None,
    content_base64: str | None = None,
    resource_category: str = "GENERAL",
) -> dict:
    filename = os.path.basename(filename).replace("\\", "_")
    ext = Path(filename).suffix.lower()
    expected_mime = {".pdf": "application/pdf", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".txt": "text/plain"}
    if ext not in expected_mime or mime_type.strip().lower() not in (expected_mime[ext], "application/octet-stream"):
        raise ValueError("File extension and MIME type must match a supported document")
    if tenant_type not in {"global", "user"} or (tenant_type == "user" and not tenant_id):
        raise ValueError("Invalid document tenant")
    if tenant_type == "global" and tenant_id != "mindbridge":
        raise ValueError("Invalid global tenant")
    if resource_category not in {"WELLNESS", "EDUCATIONAL", "GENERAL"}:
        raise ValueError("Invalid resource category")
    raw_bytes = await _fetch_bytes(storage_url, content_base64)
    pages = _extract_pages(raw_bytes, filename, mime_type)
    if not pages:
        raise ValueError("Document parser returned no text content")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs: list[Document] = []
    ids: list[str] = []
    chunk_idx = 0

    for page_text, page_num in pages:
        for chunk in splitter.split_text(page_text):
            if not chunk.strip():
                continue
            vec_id = str(uuid5(NAMESPACE_URL, f"mindbridge:{tenant_type}:{tenant_id}:{document_id}:{chunk_idx}"))
            meta = {
                "tenantType": tenant_type,
                "tenantId": str(tenant_id),
                "knowledgeScope": "global" if tenant_type == "global" else "private",
                "visibility": "public" if tenant_type == "global" else "private",
                "documentId": str(document_id),
                "sourceId": str(document_id),
                "sourceType": "approved_resource" if tenant_type == "global" else "document",
                "resourceCategory": resource_category if tenant_type == "global" else "GENERAL",
                "filename": filename,
                "mimeType": mime_type,
                "chunkIndex": chunk_idx,
            }
            if page_num is not None:
                meta["page"] = page_num
            docs.append(Document(page_content=chunk, metadata=meta))
            ids.append(vec_id)
            chunk_idx += 1

    if not docs:
        raise ValueError("No non-empty chunks produced from document")

    store = get_vector_store()
    existing = []
    offset = None
    duplicate_filter = models.Filter(must=[
        models.FieldCondition(key="metadata.documentId", match=models.MatchValue(value=str(document_id))),
        models.FieldCondition(key="metadata.tenantType", match=models.MatchValue(value=tenant_type)),
        models.FieldCondition(key="metadata.tenantId", match=models.MatchValue(value=str(tenant_id))),
    ])
    while True:
        points, offset = get_qdrant_client().scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=duplicate_filter,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        existing.extend(point.id for point in points)
        if offset is None:
            break
    store.add_documents(documents=docs, ids=ids)
    new_ids = set(ids)
    stale_ids = [str(vec_id) for vec_id in existing if str(vec_id) not in new_ids]
    if stale_ids:
        get_qdrant_client().delete(
            collection_name=settings.qdrant_collection,
            points_selector=models.PointIdsList(points=stale_ids),
            wait=True,
        )

    return {
        "documentId": str(document_id),
        "chunkCount": len(docs),
        "vectorIds": ids,
        "embeddingVersion": settings.embedding_model,
    }
