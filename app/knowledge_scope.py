from qdrant_client import models


def retrieval_filter(user_id: str) -> models.Filter:
    return models.Filter(should=[
        models.Filter(must=[
            models.FieldCondition(key="metadata.tenantType", match=models.MatchValue(value="global")),
            models.FieldCondition(key="metadata.tenantId", match=models.MatchValue(value="mindbridge")),
            models.FieldCondition(key="metadata.knowledgeScope", match=models.MatchValue(value="global")),
            models.FieldCondition(key="metadata.visibility", match=models.MatchValue(value="public")),
        ]),
        models.Filter(must=[
            models.FieldCondition(key="metadata.tenantType", match=models.MatchValue(value="user")),
            models.FieldCondition(key="metadata.tenantId", match=models.MatchValue(value=str(user_id))),
            models.FieldCondition(key="metadata.knowledgeScope", match=models.MatchValue(value="private")),
            models.FieldCondition(key="metadata.visibility", match=models.MatchValue(value="private")),
        ]),
    ])


def can_read(metadata: dict, user_id: str) -> bool:
    return (
        metadata.get("tenantType") == "global"
        and metadata.get("tenantId") == "mindbridge"
        and metadata.get("knowledgeScope") == "global"
        and metadata.get("sourceType") == "approved_resource"
        and metadata.get("visibility") == "public"
    ) or (
        metadata.get("tenantType") == "user"
        and metadata.get("tenantId") == str(user_id)
        and metadata.get("knowledgeScope") == "private"
        and metadata.get("sourceType") == "document"
        and metadata.get("visibility") == "private"
    )
