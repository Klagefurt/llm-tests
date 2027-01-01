from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_PATH, 
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str
    llm_api_key: str
    llm_model_primary: str
    llm_model_cheap: str
    llm_model_vision: str = ""

    embed_base_url: str
    embed_model: str
    embed_dim: str
    embed_batch_size: str

    rerank_model: str
    db_url: str

    request_timeout_s: int = 30
    max_retries: int = 3

    openrouter_api_key: str

settings = Settings() # type: ignore[call-arg]
