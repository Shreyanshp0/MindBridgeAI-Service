import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.graph import retrieve_node


class RetrievalScopeTests(unittest.TestCase):
    def test_query_is_scoped_and_unexpected_private_results_are_discarded(self):
        rows = [
            (SimpleNamespace(page_content="global", metadata={"tenantType": "global", "tenantId": "mindbridge", "knowledgeScope": "global", "sourceType": "approved_resource", "visibility": "public"}), 0.9),
            (SimpleNamespace(page_content="mine", metadata={"tenantType": "user", "tenantId": "user-1", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}), 0.9),
            (SimpleNamespace(page_content="other", metadata={"tenantType": "user", "tenantId": "user-2", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}), 0.9),
        ]
        store = SimpleNamespace(similarity_search_with_relevance_scores=lambda *args, **kwargs: rows)
        with patch("app.graph.get_vector_store", return_value=store):
            result = retrieve_node({"user_id": "user-1", "question": "question", "similarity_threshold": 0.5})
        self.assertEqual([chunk["text"] for chunk in result["chunks"]], ["global", "mine"])


if __name__ == "__main__":
    unittest.main()
