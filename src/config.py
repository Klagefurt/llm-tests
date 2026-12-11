from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    llm_base_url: str
    llm_api_key: str
    llm_model_primary: str
    llm_model_cheap: str
    llm_model_vision: str = ""

    embed_base_url: str
    embed_api_key: str
    embed_model: str

    request_timeout_s: int = 30
    max_retries: int = 3


setting = Settings() # type: ignore[call-arg]
