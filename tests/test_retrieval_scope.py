import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.graph import retrieve_node


class RetrievalScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_query_is_scoped_and_unexpected_private_results_are_discarded(self):
        rows = [
            (SimpleNamespace(page_content="wellness resource", metadata={"tenantType": "global", "tenantId": "mindbridge", "knowledgeScope": "global", "sourceType": "approved_resource", "visibility": "public", "resourceCategory": "WELLNESS"}), 0.7),
            (SimpleNamespace(page_content="education resource", metadata={"tenantType": "global", "tenantId": "mindbridge", "knowledgeScope": "global", "sourceType": "approved_resource", "visibility": "public", "resourceCategory": "EDUCATIONAL"}), 0.9),
            (SimpleNamespace(page_content="mine", metadata={"tenantType": "user", "tenantId": "user-1", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}), 0.9),
            (SimpleNamespace(page_content="other", metadata={"tenantType": "user", "tenantId": "user-2", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}), 0.9),
        ]
        search = Mock(return_value=rows)
        store = SimpleNamespace(similarity_search_with_relevance_scores=search)
        with patch("app.graph.get_vector_store", return_value=store):
            wellness = await retrieve_node({
                "user_id": "user-1", "question": "question", "similarity_threshold": 0.5,
                "conversation_type": "WELLNESS", "context_chunk_limit": 3,
            })
            study = await retrieve_node({
                "user_id": "user-1", "question": "question", "similarity_threshold": 0.5,
                "conversation_type": "STUDY_PLANNER", "context_chunk_limit": 3,
            })
        self.assertEqual([chunk["text"] for chunk in wellness["chunks"]], ["wellness resource", "mine", "education resource"])
        self.assertEqual([chunk["text"] for chunk in study["chunks"]], ["education resource", "mine", "wellness resource"])
        self.assertEqual(search.call_count, 2)
        for call in search.call_args_list:
            scope_filter = call.kwargs["filter"]
            values = {
                (condition.key, condition.match.value)
                for branch in scope_filter.should
                for condition in branch.must
            }
            self.assertIn(("metadata.tenantId", "user-1"), values)
            self.assertIn(("metadata.tenantId", "mindbridge"), values)


if __name__ == "__main__":
    unittest.main()
