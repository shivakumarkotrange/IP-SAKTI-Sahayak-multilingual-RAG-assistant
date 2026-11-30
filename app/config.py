"""Configuration management for IP-SAKTI Sahayak."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


ROOT_DIR = Path(__file__).resolve().parent.parent
_load_dotenv(ROOT_DIR / ".env")


@dataclass
class Settings:
    """Runtime settings with safe local defaults."""

    root_dir: Path = field(default_factory=lambda: ROOT_DIR)
    corpus_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "corpus")
    uploads_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "uploads")
    static_dir: Path = field(default_factory=lambda: ROOT_DIR / "app" / "static")

    llm_provider: str = field(
        default_factory=lambda: os.getenv("SAHAYAK_LLM_PROVIDER", "auto").lower()
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    )
    gemini_embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_EMBEDDING_MODEL", "text-embedding-004"
        ).strip()
    )

    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )

    top_k: int = field(
        default_factory=lambda: int(os.getenv("SAHAYAK_TOP_K", "5"))
    )
    min_relevance: float = field(
        default_factory=lambda: float(os.getenv("SAHAYAK_MIN_RELEVANCE", "0.14"))
    )
    host: str = field(default_factory=lambda: os.getenv("SAHAYAK_HOST", "127.0.0.1"))
    port: int = field(
        default_factory=lambda: int(
            os.getenv("PORT", os.getenv("SAHAYAK_PORT", "8000"))
        )
    )

    def active_provider(self, override_provider: str | None = None) -> str:
        """Resolve which generation backend will be used."""
        choice = (override_provider or self.llm_provider or "auto").lower()
        if choice == "gemini" and self.gemini_api_key:
            return "gemini"
        if choice == "openai" and self.openai_api_key:
            return "openai"
        if choice == "local":
            return "local"
        if choice == "auto":
            if self.gemini_api_key:
                return "gemini"
            if self.openai_api_key:
                return "openai"
            return "local"
        return "local"


settings = Settings()
