"""Central configuration management loading YAML defaults with strict environment-variable precedence."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_repo_root() -> Path:
    """Locate monorepo root containing configs/default.yaml."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "configs" / "default.yaml").exists():
            return parent
    return current.parents[2]


def _load_yaml_defaults(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def _has_env_override(field_name: str, prefix: str = "CIF_") -> bool:
    """Return True if an environment variable for `field_name` is explicitly set (case-insensitive)."""
    target = f"{prefix}{field_name}".upper()
    return any(k.upper() == target for k in os.environ)


class CIFSettings(BaseSettings):
    """Typed, reproducible runtime settings for the Causal Intelligence Framework.

    Precedence (highest to lowest):
      1. Explicit constructor overrides (used in tests)
      2. Environment variables (`CIF_*`)
      3. YAML defaults (`configs/default.yaml`)
      4. Field defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="CIF_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    service_name: str = Field(default="Causal Intelligence Framework API")
    version: str = Field(default="0.1.0-phase1")
    api_version: str = Field(default="v1")
    environment: str = Field(default="development")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    log_level: str = Field(default="INFO")
    json_logging: bool = Field(default=True)
    default_random_seed: int = Field(default=42, ge=0)
    allow_silent_imputation: bool = Field(default=False)
    enforce_abstention_on_insufficient_evidence: bool = Field(default=True)
    enabled_domains: list[str] = Field(
        default_factory=lambda: ["healthcare", "education", "finance", "business"]
    )
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)
    allowed_upload_extensions: list[str] = Field(
        default_factory=lambda: [".csv", ".xlsx", ".json"]
    )
    repo_root: Path = Field(default_factory=_find_repo_root)

    # Production storage, documentation, and security hardening settings
    data_root: Path | None = Field(
        default=None,
        description="Optional persistent storage root for data/, models/, and experiments/runs/. Defaults to repo_root.",
    )
    enable_api_docs: bool | None = Field(
        default=None,
        description="Explicitly enable/disable /docs, /redoc, and /openapi.json. Defaults to False in production.",
    )
    auth_enabled: bool = Field(
        default=False,
        description="When True, protects /api/v1/* endpoints with Bearer / X-CIF-API-Key token verification.",
    )
    api_access_token: str | None = Field(
        default=None,
        repr=False,
        description="Local/vault-only access token required when CIF_AUTH_ENABLED=true. Never logged or exposed.",
    )
    rate_limit_per_minute: int = Field(
        default=0,
        ge=0,
        le=10000,
        description="Optional per-client-IP sliding-window request limit per minute (0 disables throttling).",
    )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def resolved_data_root(self) -> Path:
        return self.data_root if self.data_root is not None else self.repo_root

    @property
    def api_docs_enabled(self) -> bool:
        if self.enable_api_docs is not None:
            return self.enable_api_docs
        return self.environment.strip().lower() != "production"

    @classmethod
    def from_yaml_and_env(cls, config_file: Path | None = None) -> CIFSettings:
        """Load YAML defaults while ensuring `CIF_*` environment variables always take precedence."""
        root = _find_repo_root()
        target = config_file or (root / "configs" / "default.yaml")
        raw = _load_yaml_defaults(target)

        service = raw.get("service", {})
        server = raw.get("server", {})
        logging_cfg = raw.get("logging", {})
        repro = raw.get("reproducibility", {})
        domains = raw.get("domains", {})
        ingestion = raw.get("ingestion", {})

        yaml_candidates: dict[str, Any] = {
            "repo_root": root,
        }
        if "name" in service:
            yaml_candidates["service_name"] = service["name"]
        if "version" in service:
            yaml_candidates["version"] = service["version"]
        if "api_version" in service:
            yaml_candidates["api_version"] = service["api_version"]
        if "environment" in service:
            yaml_candidates["environment"] = service["environment"]
        if "host" in server:
            yaml_candidates["host"] = server["host"]
        if "port" in server:
            yaml_candidates["port"] = server["port"]
        if "cors_origins" in server:
            yaml_candidates["cors_origins"] = server["cors_origins"]
        if "level" in logging_cfg:
            yaml_candidates["log_level"] = logging_cfg["level"]
        if "json_format" in logging_cfg:
            yaml_candidates["json_logging"] = logging_cfg["json_format"]
        if "default_random_seed" in repro:
            yaml_candidates["default_random_seed"] = repro["default_random_seed"]
        if "allow_silent_imputation" in repro:
            yaml_candidates["allow_silent_imputation"] = bool(repro["allow_silent_imputation"])
        if "enforce_abstention_on_insufficient_evidence" in repro:
            yaml_candidates["enforce_abstention_on_insufficient_evidence"] = bool(
                repro["enforce_abstention_on_insufficient_evidence"]
            )
        if "enabled" in domains:
            yaml_candidates["enabled_domains"] = domains["enabled"]
        if "max_upload_size_mb" in ingestion:
            yaml_candidates["max_upload_size_mb"] = int(ingestion["max_upload_size_mb"])
        if "allowed_extensions" in ingestion:
            yaml_candidates["allowed_upload_extensions"] = list(ingestion["allowed_extensions"])

        # Only supply YAML values when no corresponding CIF_* env var is present so env vars ALWAYS win.
        init_kwargs = {
            field: value
            for field, value in yaml_candidates.items()
            if not _has_env_override(field)
        }
        return cls(**init_kwargs)


@lru_cache(maxsize=1)
def get_settings() -> CIFSettings:
    """Return cached CIF runtime configuration."""
    return CIFSettings.from_yaml_and_env()
