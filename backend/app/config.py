"""
Application configuration — reads from environment variables / a .env file.

Why pydantic-settings instead of scattered os.getenv() calls: this crashes
loudly and immediately at startup if DATABASE_URL is missing, telling you
exactly what's wrong — instead of failing confusingly deep inside some
unrelated function the first time it's used.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    # Optional since Step 4: the live system uses no LLM. Only the offline
    # pre-labelling in scripts/build_text_dataset.py can use Gemini.
    gemini_api_key: str | None = None
    # Optional: web search through Serper (Google results). Without it the
    # project searches with the free ddgs library only (see app/search.py).
    serper_api_key: str | None = None
    # Optional: only for downloading the photo model's training datasets
    # (scripts/prepare_yolo_data.py). Roboflow's PRIVATE API key.
    roboflow_api_key: str | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()


