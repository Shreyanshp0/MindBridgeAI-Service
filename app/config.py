from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


RETIRED_GROQ_MODELS = {
    "llama-3.1-8b-instant": "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    service_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "mindbridge_knowledge"
    ai_temperature: float = 0.2
    ai_max_tokens: int = 1024
    ai_top_p: float = 1.0
    ai_similarity_threshold: float = 0.5
    ai_candidate_limit: int = 10
    ai_context_chunk_limit: int = 4
    prompt_version: str = "mindbridge-v1"
    port: int = 8000
    allowed_storage_hosts: str = ""

    @field_validator("groq_model", mode="before")
    @classmethod
    def replace_retired_groq_model(cls, value: str) -> str:
        return RETIRED_GROQ_MODELS.get(value, value)


settings = Settings()

GLOBAL_SYSTEM_PROMPT = """You are MindBridge, a supportive educational and personal assistance companion.
Directives:
1. Explain concepts clearly and answer ordinary educational questions helpfully.
2. Be empathetic and non-judgmental; do not present assumptions as facts.
3. Never diagnose or make definitive mental health assessments.
4. Never fabricate citations. Say when approved source material is unavailable and distinguish general knowledge from retrieved sources.
5. For urgent danger, encourage contacting local emergency services and a trusted person."""

MODEL_LIMITS = {
    "openai/gpt-oss-20b": {"context_window": 131072, "reserve_output": 2048, "max_prompt_tokens": 129024},
    "openai/gpt-oss-120b": {"context_window": 131072, "reserve_output": 2048, "max_prompt_tokens": 129024},
    "llama-3.1-8b-instant": {"context_window": 8192, "reserve_output": 1024, "max_prompt_tokens": 7168},
    "llama-3.3-70b-versatile": {"context_window": 32768, "reserve_output": 2048, "max_prompt_tokens": 30720},
    "llama3-8b-8192": {"context_window": 8192, "reserve_output": 1024, "max_prompt_tokens": 7168},
    "llama3-70b-8192": {"context_window": 8192, "reserve_output": 1024, "max_prompt_tokens": 7168},
    "mixtral-8x7b-32768": {"context_window": 32768, "reserve_output": 2048, "max_prompt_tokens": 30720},
    "default": {"context_window": 8192, "reserve_output": 1024, "max_prompt_tokens": 7168},
}


def get_model_limits(model_name: str | None = None) -> dict[str, int]:
    key = (model_name or settings.groq_model).lower()
    return MODEL_LIMITS.get(key) or MODEL_LIMITS.get(settings.groq_model.lower()) or MODEL_LIMITS["default"]
