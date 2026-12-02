import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("SERVICE_API_KEY", "test-service-secret-value-32-characters")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key-not-used")

import httpx

from app.config import settings
from app.graph import rag_graph, study_planner_graph
from app.main import app


SERVICE_KEY = os.environ["SERVICE_API_KEY"]
ASK_BODY = {
    "requestId": "req-test-1",
    "userId": "user-a",
    "conversationId": "conversation-a",
    "conversationType": "WELLNESS",
    "message": "Explain photosynthesis",
    "recentMessages": [],
    "context": {},
    "options": {"temperature": 0.2, "maxTokens": 100},
}


class RateLimitError(Exception):
    status_code = 429


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.vector_store_patcher = patch("app.main.get_vector_store")
        self.vector_store_patcher.start()
        self.lifespan = app.router.lifespan_context(app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)
        self.vector_store_patcher.stop()

    async def test_health_is_public_and_minimal(self):
        response = await self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    async def test_readiness_checks_livekit_llm_and_qdrant(self):
        client = Mock()
        with patch("app.main.get_qdrant_client", return_value=client), \
             patch.object(settings, "livekit_url", ""), \
             patch.object(settings, "livekit_api_key", ""), \
             patch.object(settings, "livekit_api_secret", ""):
            response = await self.client.get("/health/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["checks"], {
            "qdrant": True,
            "llm": True,
            "livekit": False,
        })

    async def test_knowledge_gaps_admin_endpoint_is_service_key_protected(self):
        self.assertEqual((await self.client.get("/admin/knowledge-gaps")).status_code, 401)
        with patch("app.main.list_knowledge_gaps", return_value=[]):
            response = await self.client.get(
                "/admin/knowledge-gaps",
                headers={"X-Service-Api-Key": SERVICE_KEY},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": []})

    async def test_startup_rejects_missing_service_or_provider_credentials(self):
        with patch.object(settings, "service_api_key", "short"):
            with self.assertRaises(RuntimeError):
                await app.router.lifespan_context(app).__aenter__()
        with patch.object(settings, "groq_api_key", ""):
            with self.assertRaises(RuntimeError):
                await app.router.lifespan_context(app).__aenter__()

    async def test_service_auth_is_required_and_rejects_wrong_key(self):
        self.assertEqual((await self.client.post("/ask", json=ASK_BODY)).status_code, 401)
        response = await self.client.post("/ingest", json={
            "documentId": "doc-1", "tenantType": "global", "filename": "n.txt",
            "mimeType": "text/plain", "contentBase64": "bm90ZXM=",
        }, headers={"X-Service-Api-Key": "wrong"})
        self.assertEqual(response.status_code, 401)

    async def test_valid_service_auth_returns_contract_and_request_id(self):
        payload = {"answer": "Plants use light to make sugars.", "citations": [], "passing_count": 0,
                   "usage": {"inputTokens": 20, "outputTokens": 10, "totalTokens": 30}}
        with patch.object(rag_graph, "ainvoke", new=AsyncMock(return_value=payload)):
            response = await self.client.post("/ask", json=ASK_BODY, headers={"X-Service-Api-Key": SERVICE_KEY, "X-Request-Id": "req-test-1"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-request-id"], "req-test-1")
        self.assertEqual(response.json()["requestId"], "req-test-1")
        self.assertEqual(response.json()["conversationType"], "WELLNESS")
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(response.json()["confidence"], {"level": "LOW"})
        self.assertEqual(response.json()["usage"]["inputTokens"], 20)

    async def test_study_planner_type_selects_its_own_graph(self):
        payload = {"answer": "Plan answer.", "citations": [], "passing_count": 0, "usage": {}}
        with patch.object(study_planner_graph, "ainvoke", new=AsyncMock(return_value=payload)) as invoke:
            response = await self.client.post(
                "/ask",
                json={**ASK_BODY, "conversationType": "STUDY_PLANNER"},
                headers={"X-Service-Api-Key": SERVICE_KEY},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(invoke.await_args.args[0]["conversation_type"], "STUDY_PLANNER")

    async def test_invalid_request_is_rejected_before_generation(self):
        with patch.object(rag_graph, "ainvoke", new=AsyncMock()) as invoke:
            response = await self.client.post("/ask", json={**ASK_BODY, "message": "  "}, headers={"X-Service-Api-Key": SERVICE_KEY})
        self.assertEqual(response.status_code, 422)
        invoke.assert_not_awaited()

    async def test_conversation_type_is_required_and_validated(self):
        for body in ({key: value for key, value in ASK_BODY.items() if key != "conversationType"},
                     {**ASK_BODY, "conversationType": "OTHER"}):
            with self.subTest(body=body), patch.object(rag_graph, "ainvoke", new=AsyncMock()) as invoke:
                response = await self.client.post("/ask", json=body, headers={"X-Service-Api-Key": SERVICE_KEY})
            self.assertEqual(response.status_code, 422)
            invoke.assert_not_awaited()

    async def test_retrieval_only_endpoint_returns_sources_without_generation(self):
        expected = {
            "chunks": [{"text": "Study technique", "metadata": {}}],
            "citations": [{"documentId": "doc-1", "title": "Learning", "page": 2, "snippet": "Study technique"}],
            "passing_count": 1,
        }
        with patch("app.main.retrieve_node", new=AsyncMock(return_value=expected)) as retrieve, \
             patch.object(rag_graph, "ainvoke", new=AsyncMock()) as invoke:
            response = await self.client.post(
                "/retrieve",
                json={
                    "requestId": "plan-req-1",
                    "userId": "user-a",
                    "query": "Prepare for biology",
                    "conversationType": "STUDY_PLANNER",
                    "limit": 3,
                },
                headers={"X-Service-Api-Key": SERVICE_KEY},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], expected["citations"])
        self.assertEqual(response.json()["conversationType"], "STUDY_PLANNER")
        self.assertEqual(retrieve.await_args.args[0]["conversation_type"], "STUDY_PLANNER")
        invoke.assert_not_awaited()

    async def test_retrieval_only_endpoint_rejects_invalid_type(self):
        response = await self.client.post(
            "/retrieve",
            json={
                "requestId": "plan-req-1",
                "userId": "user-a",
                "query": "Prepare for biology",
                "conversationType": "OTHER",
            },
            headers={"X-Service-Api-Key": SERVICE_KEY},
        )
        self.assertEqual(response.status_code, 422)

    async def test_recent_history_and_options_are_bounded(self):
        too_many = [{"role": "user", "content": "hello"}] * 21
        response = await self.client.post("/ask", json={**ASK_BODY, "recentMessages": too_many}, headers={"X-Service-Api-Key": SERVICE_KEY})
        self.assertEqual(response.status_code, 422)
        response = await self.client.post("/ask", json={**ASK_BODY, "options": {"temperature": 2, "maxTokens": 100}}, headers={"X-Service-Api-Key": SERVICE_KEY})
        self.assertEqual(response.status_code, 422)

    async def test_provider_rate_limit_timeout_and_storage_failure_are_safe(self):
        cases = [(RateLimitError("private provider detail"), 503, "AI service is busy."),
                 (TimeoutError("private timeout detail"), 504, "AI service timed out."),
                 (RuntimeError("private Qdrant connection"), 502, "AI service could not complete the request")]
        for error, status, expected in cases:
            with self.subTest(status=status), patch.object(rag_graph, "ainvoke", new=AsyncMock(side_effect=error)):
                response = await self.client.post("/ask", json=ASK_BODY, headers={"X-Service-Api-Key": SERVICE_KEY})
                self.assertEqual(response.status_code, status)
                self.assertIn(expected, response.json()["detail"])
                self.assertNotIn("private", response.text)

    async def test_provider_exception_messages_are_not_logged(self):
        with self.assertLogs("mindbridge.rag", level="ERROR") as captured:
            with patch.object(rag_graph, "ainvoke", new=AsyncMock(side_effect=RuntimeError("secret key and private prompt"))):
                response = await self.client.post("/ask", json=ASK_BODY, headers={"X-Service-Api-Key": SERVICE_KEY})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret key", "\n".join(captured.output))
        self.assertNotIn("private prompt", "\n".join(captured.output))

    async def test_private_ingestion_identity_is_derived_from_trusted_header(self):
        body = {"documentId": "doc-1", "tenantType": "user", "filename": "n.txt", "mimeType": "text/plain", "contentBase64": "bm90ZXM="}
        with patch("app.main.ingest_document", new=AsyncMock(return_value={"documentId": "doc-1"})) as ingest:
            missing_identity = await self.client.post("/ingest", json=body, headers={"X-Service-Api-Key": SERVICE_KEY})
            self.assertEqual(missing_identity.status_code, 401)
            response = await self.client.post("/ingest", json=body, headers={"X-Service-Api-Key": SERVICE_KEY, "X-Authenticated-User-Id": "user-a"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(ingest.await_args.kwargs["tenant_id"], "user-a")
            spoofed_body = await self.client.post("/ingest", json={**body, "tenantId": "user-b"}, headers={"X-Service-Api-Key": SERVICE_KEY, "X-Authenticated-User-Id": "user-a"})
            self.assertEqual(spoofed_body.status_code, 422)


if __name__ == "__main__":
    unittest.main()
