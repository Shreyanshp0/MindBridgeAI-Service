import base64
import hashlib
import ipaddress
import io
import os
import socket
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from functools import lru_cache

import docx2txt
import httpx
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name="mindbridge_knowledge",
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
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
) -> dict:
    filename = os.path.basename(filename).replace("\\", "_")
    ext = Path(filename).suffix.lower()
    expected_mime = {".pdf": "application/pdf", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".txt": "text/plain"}
    if ext not in expected_mime or mime_type.strip().lower() not in (expected_mime[ext], "application/octet-stream"):
        raise ValueError("File extension and MIME type must match a supported document")
    if tenant_type == "global" and tenant_id != "mindbridge":
        raise ValueError("Invalid global tenant")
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
            vec_id = hashlib.sha1(f"{tenant_type}:{tenant_id}:{document_id}:{chunk_idx}".encode()).hexdigest()
            meta = {
                "tenantType": tenant_type,
                "tenantId": str(tenant_id),
                "knowledgeScope": "global" if tenant_type == "global" else "private",
                "visibility": "public" if tenant_type == "global" else "private",
                "documentId": str(document_id),
                "sourceId": str(document_id),
                "sourceType": "approved_resource" if tenant_type == "global" else "document",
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
    existing = store.get(where={"$and": [{"documentId": str(document_id)}, {"tenantType": tenant_type}, {"tenantId": str(tenant_id)}]}, include=["metadatas"]).get("ids", [])
    store.add_documents(documents=docs, ids=ids)
    new_ids = set(ids)
    stale_ids = [vec_id for vec_id in existing if vec_id not in new_ids]
    if stale_ids:
        store.delete(ids=stale_ids)

    return {
        "documentId": str(document_id),
        "chunkCount": len(docs),
        "vectorIds": ids,
        "embeddingVersion": settings.embedding_model,
    }
