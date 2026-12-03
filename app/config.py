import json
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_SETTINGS_DIR = Path(__file__).parent


def _default_text_model() -> str:
    return json.loads((_SETTINGS_DIR / "provider_defaults.json").read_text())["text_llm_model"]


def _default_model_limits() -> str:
    return (_SETTINGS_DIR / "model_limits.json").read_text(encoding="utf-8")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    service_api_key: str = ""
    groq_api_key: str = ""
    gemini_api_key: str = ""
    text_llm_provider: str = "groq"
    text_llm_model: str = Field(
        default_factory=_default_text_model,
        validation_alias=AliasChoices("TEXT_LLM_MODEL", "GROQ_MODEL"),
    )
    llm_fallback_model: str = ""
    ai_temperature: float = 0.2
    ai_max_tokens: int = 1024
    ai_top_p: float = 1.0
    llm_max_retries: int = 2
    llm_retry_base_ms: int = 300
    llm_timeout_s: float = 30
    llm_client_cache_size: int = 32
    model_limits_json: str = Field(default_factory=_default_model_limits)

    # Embeddings and RAG
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    sparse_model: str = "Qdrant/bm25"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "mindbridge_knowledge_v2"
    knowledge_gaps_collection: str = "mindbridge_knowledge_gaps"
    knowledge_gaps_default_limit: int = 50
    knowledge_gaps_max_limit: int = 100
    legacy_qdrant_collection: str = "mindbridge_knowledge"
    reindex_batch_size: int = 256
    ai_similarity_threshold: float = 0.5
    ai_candidate_limit: int = 10
    ai_context_chunk_limit: int = 4
    confidence_high_threshold: float = 0.75
    confidence_medium_threshold: float = 0.68
    source_snippet_max_chars: int = 280
    embed_cache_size: int = 512
    embed_cache_ttl_s: float = 900
    retrieval_timeout: float = 0.8
    allowed_storage_hosts: str = ""

    # Safety
    safety_llm_enabled: bool = True
    safety_default_country: str = "IN"

    # Voice and LiveKit
    livekit_url: str = ""
    livekit_api_key: str = ""
    livekit_api_secret: str = ""

    # Pipelines and prompt versioning
    prompt_version: str = "mindbridge-v2"
    port: int = 8000

    @field_validator("text_llm_provider")
    @classmethod
    def validate_text_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"groq", "gemini"}:
            raise ValueError("TEXT_LLM_PROVIDER must be 'groq' or 'gemini'")
        return normalized

    @property
    def groq_model(self) -> str:
        """Compatibility alias for callers using the original text-model setting."""
        return self.text_llm_model

    def get_model_limits(self, model_name: str | None = None) -> dict[str, int]:
        configured_limits = self.model_limits_json.strip() or _default_model_limits()
        try:
            limits = json.loads(configured_limits)
        except json.JSONDecodeError as exc:
            raise ValueError("MODEL_LIMITS_JSON must contain a JSON object") from exc
        if not isinstance(limits, dict):
            raise ValueError("MODEL_LIMITS_JSON must contain a JSON object")
        normalized_limits = {str(key).lower(): value for key, value in limits.items()}
        selected = normalized_limits.get(
            (model_name or self.text_llm_model).lower(),
            normalized_limits.get("default"),
        )
        if not isinstance(selected, dict) or not all(
            isinstance(selected.get(key), int)
            for key in ("context_window", "reserve_output", "max_prompt_tokens")
        ):
            raise ValueError("MODEL_LIMITS_JSON must define integer token limits")
        if (
            selected["context_window"] <= 0
            or selected["reserve_output"] < 0
            or selected["max_prompt_tokens"] <= 0
        ):
            raise ValueError("MODEL_LIMITS_JSON token limits must be positive")
        return selected


settings = Settings()


def get_model_limits(model_name: str | None = None) -> dict[str, int]:
    return settings.get_model_limits(model_name)
