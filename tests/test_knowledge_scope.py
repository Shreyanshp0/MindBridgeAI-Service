import unittest

from app.knowledge_scope import can_read, retrieval_filter


class KnowledgeScopeTests(unittest.TestCase):
    def test_global_and_own_private_documents_are_readable(self):
        self.assertTrue(can_read({"tenantType": "global", "tenantId": "mindbridge", "knowledgeScope": "global", "sourceType": "approved_resource", "visibility": "public"}, "user-1"))
        self.assertTrue(can_read({"tenantType": "user", "tenantId": "user-1", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}, "user-1"))

    def test_other_user_and_malformed_global_metadata_are_rejected(self):
        self.assertFalse(can_read({"tenantType": "user", "tenantId": "user-2", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}, "user-1"))
        self.assertFalse(can_read({"tenantType": "global", "tenantId": "user-1", "knowledgeScope": "private", "sourceType": "document", "visibility": "private"}, "user-1"))

    def test_qdrant_filter_contains_only_global_and_requested_user(self):
        scope_filter = retrieval_filter("user-1")
        values = {(condition.key, condition.match.value) for branch in scope_filter.should for condition in branch.must}
        self.assertEqual(values, {
            ("metadata.tenantType", "global"), ("metadata.tenantId", "mindbridge"),
            ("metadata.knowledgeScope", "global"), ("metadata.visibility", "public"),
            ("metadata.tenantType", "user"), ("metadata.tenantId", "user-1"),
            ("metadata.knowledgeScope", "private"), ("metadata.visibility", "private"),
        })


if __name__ == "__main__":
    unittest.main()
