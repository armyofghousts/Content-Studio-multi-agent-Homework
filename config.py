"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Paths
ARTICLES_DIR = BASE_DIR / "articles"
LOGS_DIR = BASE_DIR / "logs"
PROMPTS_DIR = BASE_DIR / "prompts"
EXAMPLES_DIR = BASE_DIR / "examples"

# Ollama
OLLAMA_BASE_URL = _env_str("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_CONTEXT_LENGTH = _env_int("MODEL_CONTEXT_LENGTH", 8192)

RESEARCHER_MODEL = _env_str("RESEARCHER_MODEL", "qwen3:8b")
OUTLINER_MODEL = _env_str("OUTLINER_MODEL", "qwen3:4b")
WRITER_MODEL = _env_str("WRITER_MODEL", "gemma3:12b")
FACT_CHECKER_MODEL = _env_str("FACT_CHECKER_MODEL", "qwen3:14b")
EDITOR_MODEL = _env_str("EDITOR_MODEL", "gemma3:12b")
SEO_MODEL = _env_str("SEO_MODEL", "qwen3:4b")

RESEARCHER_TEMPERATURE = _env_float("RESEARCHER_TEMPERATURE", 0.1)
OUTLINER_TEMPERATURE = _env_float("OUTLINER_TEMPERATURE", 0.3)
WRITER_TEMPERATURE = _env_float("WRITER_TEMPERATURE", 0.7)
FACT_CHECKER_TEMPERATURE = _env_float("FACT_CHECKER_TEMPERATURE", 0.0)
EDITOR_TEMPERATURE = _env_float("EDITOR_TEMPERATURE", 0.3)
SEO_TEMPERATURE = _env_float("SEO_TEMPERATURE", 0.2)

AGENT_MODELS = {
    "researcher": RESEARCHER_MODEL,
    "outliner": OUTLINER_MODEL,
    "writer": WRITER_MODEL,
    "fact_checker": FACT_CHECKER_MODEL,
    "editor": EDITOR_MODEL,
    "seo": SEO_MODEL,
}

AGENT_TEMPERATURES = {
    "researcher": RESEARCHER_TEMPERATURE,
    "outliner": OUTLINER_TEMPERATURE,
    "writer": WRITER_TEMPERATURE,
    "fact_checker": FACT_CHECKER_TEMPERATURE,
    "editor": EDITOR_TEMPERATURE,
    "seo": SEO_TEMPERATURE,
}

# LangSmith (never log the API key)
LANGSMITH_TRACING = _env_bool("LANGSMITH_TRACING", True)
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = _env_str("LANGSMITH_PROJECT", "blogai")
LANGSMITH_ENDPOINT = _env_str(
    "LANGSMITH_ENDPOINT", "https://aws.api.smith.langchain.com"
)

# Generation
MAX_REVISIONS = _env_int("MAX_REVISIONS", 3)
MAX_CONCURRENT_GENERATIONS = _env_int("MAX_CONCURRENT_GENERATIONS", 1)

# Research
MAX_SEARCH_QUERIES = _env_int("MAX_SEARCH_QUERIES", 3)
MAX_SEARCH_RESULTS = _env_int("MAX_SEARCH_RESULTS", 15)
MIN_VALID_SOURCES = _env_int("MIN_VALID_SOURCES", 3)
MAX_VALID_SOURCES = _env_int("MAX_VALID_SOURCES", 8)
REQUEST_TIMEOUT = _env_int("REQUEST_TIMEOUT", 10)
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
HTTP_RETRY_COUNT = 2
MIN_SOURCE_CHARS = 400
SOURCE_CHUNK_CHARS = 3500

# Article defaults
DEFAULT_LANGUAGE = _env_str("DEFAULT_LANGUAGE", "en")
DEFAULT_WORD_COUNT = _env_int("DEFAULT_WORD_COUNT", 1000)
ALLOWED_LANGUAGES = ("en", "cs")
ALLOWED_WORD_COUNTS = (500, 1000, 1500, 2000)
ALLOWED_AUDIENCES = ("general", "beginners", "experts")
ALLOWED_STYLES = ("informative", "professional", "casual", "storytelling")
WORD_COUNT_TOLERANCE = 0.15

# Flask
FLASK_HOST = _env_str("FLASK_HOST", "127.0.0.1")
FLASK_PORT = _env_int("FLASK_PORT", 5000)
FLASK_DEBUG = _env_bool("FLASK_DEBUG", False)


def ensure_directories() -> None:
    """Create local storage directories if they do not exist."""
    ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
