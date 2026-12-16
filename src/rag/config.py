from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Models
    embedding_model: str = "intfloat/multilingual-e5-base"

    # Chunking
    chunk_max_tokens: int = 300
    chunk_overlap: int = 70

    # Storage
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333


    # LLM Proxy
    ollama_url: str = "http://localhost:11434"
    openai_url: str = "https://api.openai.com/v1"
    openai_key: SecretStr | None = None
    api_key: SecretStr | None = None
    request_timeout: int = 30
    ollama_timeout: int = 20
    openai_timeout: int = 30
    rate_limit_per_min: int = 60


settings = Settings()