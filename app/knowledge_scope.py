def retrieval_filter(user_id: str) -> dict:
    return {"$or": [
        {"$and": [
            {"tenantType": "global"}, {"tenantId": "mindbridge"},
            {"knowledgeScope": "global"}, {"visibility": "public"},
        ]},
        {"$and": [
            {"tenantType": "user"}, {"tenantId": str(user_id)},
            {"knowledgeScope": "private"}, {"visibility": "private"},
        ]},
    ]}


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
