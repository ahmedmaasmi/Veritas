"""Settings, all read from environment variables (or a .env file)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "mock"  # mock | anthropic | openrouter
    llm_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_timeout_s: float = 60.0
    llm_max_tokens: int = 600
    llm_judge: bool = False

    top_k: int = 4
    max_revisions: int = 2
    min_coverage: float = 0.5
    min_confidence: float = 0.45
    max_steps: int = 40
    max_question_chars: int = 600

    corpus_dir: Path = BASE_DIR / "data" / "corpus"
    trace_path: Path = BASE_DIR / "runs" / "traces.jsonl"
    golden_path: Path = BASE_DIR / "evals" / "golden.jsonl"
    report_path: Path = BASE_DIR / "runs" / "eval_report.json"

    use_langgraph: bool = False
    embedder: str = "tfidf"  # tfidf | sentence-transformers
    frontend_origin: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
