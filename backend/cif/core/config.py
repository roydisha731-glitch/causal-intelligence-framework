"""Central configuration management loading YAML defaults with environment overrides."""

from __future__ import annotations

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


class CIFSettings(BaseSettings):
    """Typed, reproducible runtime settings for the Causal Intelligence Framework."""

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

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @classmethod
    def from_yaml_and_env(cls, config_file: Path | None = None) -> CIFSettings:
        root = _find_repo_root()
        target = config_file or (root / "configs" / "default.yaml")
        raw = _load_yaml_defaults(target)

        service = raw.get("service", {})
        server = raw.get("server", {})
        logging_cfg = raw.get("logging", {})
        repro = raw.get("reproducibility", {})
        domains = raw.get("domains", {})
        ingestion = raw.get("ingestion", {})

        init_kwargs: dict[str, Any] = {"repo_root": root}
        if "name" in service:
            init_kwargs["service_name"] = service["name"]
        if "version" in service:
            init_kwargs["version"] = service["version"]
        if "api_version" in service:
            init_kwargs["api_version"] = service["api_version"]
        if "environment" in service:
            init_kwargs["environment"] = service["environment"]
        if "host" in server:
            init_kwargs["host"] = server["host"]
        if "port" in server:
            init_kwargs["port"] = server["port"]
        if "cors_origins" in server:
            init_kwargs["cors_origins"] = server["cors_origins"]
        if "level" in logging_cfg:
            init_kwargs["log_level"] = logging_cfg["level"]
        if "json_format" in logging_cfg:
            init_kwargs["json_logging"] = logging_cfg["json_format"]
        if "default_random_seed" in repro:
            init_kwargs["default_random_seed"] = repro["default_random_seed"]
        if "allow_silent_imputation" in repro:
            init_kwargs["allow_silent_imputation"] = bool(repro["allow_silent_imputation"])
        if "enforce_abstention_on_insufficient_evidence" in repro:
            init_kwargs["enforce_abstention_on_insufficient_evidence"] = bool(
                repro["enforce_abstention_on_insufficient_evidence"]
            )
        if "enabled" in domains:
            init_kwargs["enabled_domains"] = domains["enabled"]
        if "max_upload_size_mb" in ingestion:
            init_kwargs["max_upload_size_mb"] = int(ingestion["max_upload_size_mb"])
        if "allowed_extensions" in ingestion:
            init_kwargs["allowed_upload_extensions"] = list(ingestion["allowed_extensions"])

        return cls(**init_kwargs)


@lru_cache(maxsize=1)
def get_settings() -> CIFSettings:
    """Return cached CIF runtime configuration."""
    return CIFSettings.from_yaml_and_env()
