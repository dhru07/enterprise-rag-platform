from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_DEV_JWT_SECRET = (
    "dev-only-insecure-secret-key-change-in-production-32b"
)
_PLACEHOLDER_SECRETS = frozenset(
    {
        DEFAULT_DEV_JWT_SECRET,
        "replace-with-a-32-plus-byte-random-secret-key",
    }
)


class Settings(BaseSettings):
    app_name: str = "Enterprise Knowledge Intelligence Platform"
    app_env: str = "development"
    log_level: str = "INFO"
    log_format: str = "json"
    metrics_enabled: bool = True
    docs_enabled: bool | None = None
    cors_allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=list
    )

    postgres_db: str = "enterprise_knowledge"
    postgres_user: str = "ekp_user"
    postgres_password: str = "local_dev_password"
    postgres_host: str = "localhost"
    postgres_port: int = 5433

    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "document_chunks"

    gemini_api_key: str | None = None
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int = 1536
    gemini_llm_model: str = "gemini-2.5-flash"

    groq_api_key: str | None = None
    groq_llm_model: str = "llama-3.3-70b-versatile"

    chunking_strategy: str = "section_aware"
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50

    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    reranker_cache_dir: str = "/tmp/flashrank"
    reranker_max_length: int = 512

    max_context_tokens: int = 3000
    min_rerank_top_score: float = 0.15
    min_rerank_chunk_score: float = 0.05

    jwt_secret_key: str = DEFAULT_DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 15
    jwt_refresh_token_expire_days: int = 7

    rate_limit_requests_per_minute: int = 60
    storage_root_path: str = "./storage"

    celery_broker_url: str | None = None
    celery_result_backend: str | None = None
    celery_task_always_eager: bool = False
    ingestion_async_enabled: bool = False
    stale_ingestion_timeout_seconds: int = 600
    query_cache_ttl_seconds: int = 300

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if value is None or value == "":
            return []
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                parsed = json.loads(stripped)
                if not isinstance(parsed, list):
                    raise ValueError(
                        "CORS_ALLOWED_ORIGINS JSON must be a list."
                    )
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in stripped.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        raise ValueError("Invalid CORS_ALLOWED_ORIGINS value.")

    @model_validator(mode="after")
    def _validate_production_security(self) -> "Settings":
        if self.app_env.lower() in {"production", "staging"} and (
            self.jwt_secret_key in _PLACEHOLDER_SECRETS
            or len(self.jwt_secret_key.strip()) < 32
        ):
            raise ValueError(
                "Production/staging requires a non-default JWT_SECRET_KEY "
                "of at least 32 characters."
            )
        return self

    @property
    def is_docs_enabled(self) -> bool:
        if self.docs_enabled is not None:
            return self.docs_enabled
        return self.app_env.lower() not in {"production", "staging"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
