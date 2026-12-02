from langchain_core.documents import Document

from app.config import settings
from app.rag_store import get_qdrant_client, get_vector_store


def reindex_documents() -> int:
    source_collection = settings.legacy_qdrant_collection
    target_collection = settings.qdrant_collection
    if source_collection == target_collection:
        raise ValueError("Legacy and target Qdrant collections must be different")

    client = get_qdrant_client()
    if not client.collection_exists(source_collection):
        raise RuntimeError(f"Legacy Qdrant collection does not exist: {source_collection}")

    target = get_vector_store()
    offset = None
    indexed = 0
    while True:
        points, offset = client.scroll(
            collection_name=source_collection,
            limit=settings.reindex_batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if points:
            documents = []
            ids = []
            for point in points:
                payload = point.payload or {}
                content = payload.get("page_content")
                metadata = payload.get("metadata")
                if not isinstance(content, str) or not isinstance(metadata, dict):
                    raise ValueError(f"Malformed payload in legacy point {point.id}")
                documents.append(Document(page_content=content, metadata=metadata))
                ids.append(str(point.id))
            target.add_documents(documents=documents, ids=ids)
            indexed += len(documents)
        if offset is None:
            return indexed


if __name__ == "__main__":
    print(f"Reindexed {reindex_documents()} documents")
