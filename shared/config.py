"""Settings read from environment variables (and `.env` for local runs).

Every new variable must also be added to `.env.example` with a fake value.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class CatalogProviderKind(StrEnum):
    GO_API = "go_api"
    FIXTURE = "fixture"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Webee Rental public API (read only, Stage 7 and 11.2).
    webee_api_base_url: str = "http://localhost:3000/api/v1"
    catalog_provider: CatalogProviderKind = CatalogProviderKind.FIXTURE
    webee_fixture_dir: Path = REPO_ROOT / "data" / "fixtures" / "synthetic"
    webee_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    webee_max_retries: int = Field(default=2, ge=0, le=5)
    # Short cache for catalog, calendar and policy only; availability and
    # quotes are never cached (invariant 4 of the website).
    webee_cache_ttl_seconds: int = Field(default=45, ge=0, le=60)
    # T2 (2026-12-01): service key the website accepts to count availability/quotes
    # per customer (caller header) instead of per IP. Header names must match the
    # website implementation; unset = plain per-IP behaviour.
    webee_service_key: SecretStr | None = None
    webee_service_key_header: str = "X-Assistant-Key"
    webee_caller_header: str = "X-Assistant-Caller"

    # Chatbot's own stores, separate from the website DB.
    database_url: SecretStr = SecretStr("postgresql://assistant:change-me@localhost:5433/assistant")
    redis_url: str = "redis://localhost:6380/0"

    # Go backend -> gateway.
    assistant_api_key: SecretStr = SecretStr("change-me")

    # Hugging Face Hub (models, datasets, checkpoints). Optional locally.
    hf_token: SecretStr | None = None

    # memory | redis | postgres (SessionStore, Stage 8)
    session_store: Literal["memory", "redis", "postgres"] = "memory"
    # none | postgres (chat_logs, PII masked, 12-month retention per T6)
    chat_log: Literal["none", "postgres"] = "none"
    # T4: in production only templates with `status: approved` are indexed.
    policy_require_approved: bool = False
    # Embedding model for policy search (services/retrieval/embedding.py CANDIDATES);
    # "none" = BM25 only. Chosen from eval/reports/retrieval_*.md.
    retrieval_model: str = "e5-small"

    # Gateway (Stage 10). Timeout chain: gateway < Go handler (~30s) < nginx.
    gateway_timeout_seconds: float = Field(default=25.0, gt=0, le=60)
    # T7 (2026-12-01): guests may chat (advice, quotes); limits in messages per minute.
    rate_limit_per_session: int = Field(default=20, ge=1)  # signed-in customer, per session
    rate_limit_per_user: int = Field(default=30, ge=1)  # signed-in customer, per user.ref
    rate_limit_per_guest_session: int = Field(default=10, ge=1)  # guest, per session

    business_timezone: str = "Asia/Ho_Chi_Minh"
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
