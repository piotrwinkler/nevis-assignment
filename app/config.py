from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables; an empty variable counts as not set."""

    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    database_url: str = "postgresql+psycopg://nevis:nevis@localhost:5433/nevis"

    # Where the embedding model is stored. Offline mode never downloads it.
    embedding_cache_dir: Path | None = None
    embedding_offline: bool = False

    # Without a key, summaries are extractive and no document leaves the system.
    anthropic_api_key: SecretStr | None = None
    summary_model: str = "claude-opus-5-6"
