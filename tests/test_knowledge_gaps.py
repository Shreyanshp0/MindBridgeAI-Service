import unittest
from unittest.mock import patch
from uuid import uuid4

from qdrant_client import QdrantClient

from app.rag_store import list_knowledge_gaps, record_knowledge_gap


class KnowledgeGapTests(unittest.TestCase):
    def test_gap_storage_keeps_only_hash_pipeline_and_timestamp(self):
        client = QdrantClient(":memory:")
        collection = f"gaps_{uuid4().hex[:12]}"
        with (
            patch("app.rag_store.get_qdrant_client", return_value=client),
            patch("app.rag_store.settings.knowledge_gaps_collection", collection),
        ):
            gap = record_knowledge_gap("My private question", "WELLNESS")
            stored = list_knowledge_gaps(10)

        self.assertEqual(len(gap["question_hash"]), 64)
        self.assertEqual(gap["pipeline"], "WELLNESS")
        self.assertNotIn("My private question", str(stored))
        self.assertEqual(stored[0]["question_hash"], gap["question_hash"])
        client.close()
