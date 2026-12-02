import base64
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("SERVICE_API_KEY", "test-service-secret-value-32-characters")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key-not-used")

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

from app.graph import rag_graph, retrieve_node
from app.rag_store import ingest_document


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FixedSparseEmbeddings:
    def embed_documents(self, texts):
        return [models.SparseVector(indices=[1], values=[1.0]) for _ in texts]

    def embed_query(self, text):
        return models.SparseVector(indices=[1], values=[1.0])


class FakeLLM:
    async def ainvoke(self, messages):
        return AIMessage(content="Grounded answer.", response_metadata={"token_usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}})


class QdrantIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.collection = f"mindbridge_test_{uuid4().hex[:12]}"
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
            sparse_vectors_config={
                "langchain-sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for field in ("tenantType", "tenantId", "knowledgeScope", "visibility", "documentId"):
            self.client.create_payload_index(collection_name=self.collection, field_name=f"metadata.{field}", field_schema=models.PayloadSchemaType.KEYWORD)
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection,
            embedding=FixedEmbeddings(),
            distance="Cosine",
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_embedding=FixedSparseEmbeddings(),
        )
        with patch("app.rag_store.get_vector_store", return_value=self.store), patch("app.rag_store.get_qdrant_client", return_value=self.client), patch("app.rag_store.settings.qdrant_collection", self.collection):
            await self._ingest("education-id", "global educational knowledge about photosynthesis", "global", "mindbridge", "EDUCATIONAL")
            await self._ingest("wellness-id", "global wellness knowledge about stress", "global", "mindbridge", "WELLNESS")
            await self._ingest("same-doc", "User A private study note", "user", "user-a")
            await self._ingest("same-doc", "User B private study note", "user", "user-b")
        self.store.add_documents([Document(
            page_content="bad source metadata must not be shown",
            metadata={"tenantType": "user", "tenantId": "user-a", "knowledgeScope": "private", "visibility": "private", "sourceType": "conversation", "documentId": "invalid"},
        )], ids=[str(uuid4())])

    async def asyncTearDown(self):
        self.client.close()

    async def _ingest(self, document_id, content, tenant_type, tenant_id, resource_category="GENERAL"):
        await ingest_document(
            document_id=document_id,
            tenant_type=tenant_type,
            tenant_id=tenant_id,
            filename="notes.txt",
            mime_type="text/plain",
            content_base64=base64.b64encode(content.encode()).decode(),
            resource_category=resource_category,
        )

    async def _retrieve(self, user_id, conversation_type="WELLNESS"):
        with patch("app.graph.get_vector_store", return_value=self.store):
            return await retrieve_node({
                "user_id": user_id,
                "conversation_type": conversation_type,
                "question": "photosynthesis",
                "similarity_threshold": 0.5,
            })

    async def test_users_get_global_and_only_their_private_content_and_metadata(self):
        result_a = await self._retrieve("user-a")
        result_b = await self._retrieve("user-b")
        text_a = "\n".join(chunk["text"] for chunk in result_a["chunks"])
        text_b = "\n".join(chunk["text"] for chunk in result_b["chunks"])
        self.assertIn("global educational knowledge", text_a)
        self.assertIn("User A private", text_a)
        self.assertNotIn("User B private", text_a)
        self.assertNotIn("bad source metadata", text_a)
        self.assertIn("global educational knowledge", text_b)
        self.assertIn("User B private", text_b)
        self.assertNotIn("User A private", text_b)
        self.assertNotIn("tenantId", str(result_a["citations"]))

    async def test_duplicate_replacement_is_scoped_to_one_tenant(self):
        with patch("app.rag_store.get_vector_store", return_value=self.store), patch("app.rag_store.get_qdrant_client", return_value=self.client), patch("app.rag_store.settings.qdrant_collection", self.collection):
            await self._ingest("same-doc", "User A replacement note", "user", "user-a")
        result_a = await self._retrieve("user-a")
        result_b = await self._retrieve("user-b")
        text_a = "\n".join(chunk["text"] for chunk in result_a["chunks"])
        text_b = "\n".join(chunk["text"] for chunk in result_b["chunks"])
        self.assertIn("User A replacement", text_a)
        self.assertNotIn("User A private", text_a)
        self.assertIn("User B private", text_b)

    async def test_pipeline_prioritizes_its_approved_resource_category(self):
        wellness = await self._retrieve("user-a", "WELLNESS")
        study = await self._retrieve("user-a", "STUDY_PLANNER")
        self.assertEqual(wellness["citations"][0]["documentId"], "wellness-id")
        self.assertEqual(study["citations"][0]["documentId"], "education-id")

    async def test_ingestion_rejects_invalid_tenant_metadata(self):
        with self.assertRaisesRegex(ValueError, "Invalid document tenant"):
            await self._ingest("invalid-tenant", "must not be stored", "admin", "user-b")
        self.assertEqual(self.client.count(collection_name=self.collection).count, 5)

    async def test_langgraph_pipeline_uses_real_qdrant_and_mocked_llm(self):
        with patch("app.graph.get_vector_store", return_value=self.store), patch("app.graph._make_llm", return_value=FakeLLM()), patch("app.graph.count_tokens", return_value=0):
            result = await rag_graph.ainvoke({
                "request_id": "graph-1", "user_id": "user-a", "question": "photosynthesis",
                "recent_messages": [], "personal_context": {}, "model": "test-model",
                "temperature": 0.2, "max_tokens": 64, "similarity_threshold": 0.5,
                "candidate_limit": 10, "context_chunk_limit": 4,
            })
        self.assertEqual(result["answer"], "Grounded answer.")
        source_ids = {source["documentId"] for source in result["citations"]}
        self.assertIn("education-id", source_ids)
        self.assertIn("same-doc", source_ids)
        self.assertEqual(result["usage"]["inputTokens"], 12)


if __name__ == "__main__":
    unittest.main()
