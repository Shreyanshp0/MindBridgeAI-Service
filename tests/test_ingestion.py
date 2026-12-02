import asyncio
import base64
import unittest
from unittest.mock import patch

from app.rag_store import _fetch_bytes, ingest_document


class IngestionValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_base64_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid base64"):
            await _fetch_bytes(None, "not base64!")

    async def test_oversized_base64_is_rejected(self):
        encoded = base64.b64encode(b"x" * (10 * 1024 * 1024 + 1)).decode()
        with self.assertRaisesRegex(ValueError, "10 MB"):
            await _fetch_bytes(None, encoded)

    async def test_arbitrary_and_non_https_urls_are_rejected_before_fetch(self):
        with patch("app.rag_store.settings.allowed_storage_hosts", ""):
            with self.assertRaisesRegex(ValueError, "host is not allowed"):
                await _fetch_bytes("http://127.0.0.1/private", None)
            with self.assertRaisesRegex(ValueError, "host is not allowed"):
                await _fetch_bytes("https://untrusted.example/file.txt", None)

    async def test_extension_and_mime_must_match_before_storage_mutation(self):
        with patch("app.rag_store.get_vector_store") as get_store:
            with self.assertRaisesRegex(ValueError, "extension and MIME"):
                await ingest_document(
                    document_id="doc", tenant_type="user", tenant_id="user-a",
                    filename="notes.pdf", mime_type="text/plain",
                    content_base64=base64.b64encode(b"text").decode(),
                )
        get_store.assert_not_called()


if __name__ == "__main__":
    unittest.main()
