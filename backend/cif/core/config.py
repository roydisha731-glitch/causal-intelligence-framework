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


def _read_dotenv_nonempty_keys(env_path: Path | None) -> set[str]:
    """Return uppercase variable names that have non-empty values in a local .env file (never logs values)."""
    if env_path is None or not env_path.exists():
        return set()
    keys: set[str] = set()
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            key = key.strip()
            val = raw_val.strip().strip('"').strip("'")
            if key and val != "":
                keys.add(key.upper())
    except OSError:
        return set()
    return keys


def _has_env_override(
    field_name: str,
    prefix: str = "CIF_",
    dotenv_keys: set[str] | None = None,
) -> bool:
    """Return True if an environment variable (or non-empty .env entry) overrides `field_name`."""
    target = f"{prefix}{field_name}".upper()
    if any(k.upper() == target for k in os.environ):
        return True
    if dotenv_keys and target in dotenv_keys:
        return True
    return False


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
        description="When True, rejects anonymous API requests unless valid Bearer / X-CIF-API-Key or session cookie is supplied.",
    )
    auth_mode: str | None = Field(
        default=None,
        description="Access-control mode: 'rbac' (three-role Admin/Reviewer/Public Viewer, mandatory in production) or 'dev_open' (local dev/tests only).",
    )
    api_access_token: str | None = Field(
        default=None,
        repr=False,
        description="Optional local/vault-only admin API token for programmatic automation. Never logged or exposed.",
    )
    session_cookie_name: str = Field(
        default="cif_session",
        description="HttpOnly session cookie name used for Admin and Reviewer authentication.",
    )
    session_ttl_hours: int = Field(
        default=8,
        ge=1,
        le=168,
        description="Session cookie lifetime in hours.",
    )
    trusted_proxies: list[str] = Field(
        default_factory=lambda: ["127.0.0.1", "::1"],
        description="IPs/CIDRs trusted to supply X-Forwarded-For headers for rate-limiting and audit logs.",
    )
    rate_limit_per_minute: int = Field(
        default=0,
        ge=0,
        le=10000,
        description="Optional per-client-IP sliding-window request limit per minute (0 disables general throttling).",
    )
    reviewer_rate_limit_per_minute: int = Field(
        default=20,
        ge=1,
        le=600,
        description="Per-reviewer compute demonstration request limit per minute.",
    )
    reviewer_compute_hourly_limit: int = Field(
        default=30,
        ge=1,
        le=1000,
        description="Per-reviewer hourly cap on sandbox demonstration executions.",
    )
    reviewer_compute_concurrency: int = Field(
        default=2,
        ge=1,
        le=16,
        description="Maximum concurrent reviewer demonstration executions on this worker.",
    )
    reviewer_max_sandbox_artifacts: int = Field(
        default=20,
        ge=1,
        le=500,
        description="Maximum active sandbox artifacts retained per reviewer.",
    )
    login_max_failed_attempts: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Consecutive failed login attempts before temporary lockout.",
    )
    login_lockout_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description="Account/IP login lockout duration in minutes.",
    )

    # Phase 6: Multi-user registration, password recovery email links, PII protection & per-user quotas
    public_registration_enabled: bool = Field(
        default=True,
        description=(
            "Allow public self-registration via POST /api/v1/auth/register. "
            "Set to false on ephemeral free-tier demonstration deployments without durable storage."
        ),
    )
    frontend_base_url: str = Field(
        default="http://localhost:5173",
        description="Public frontend origin used when constructing single-use password recovery links.",
    )
    email_provider: str | None = Field(
        default=None,
        description=(
            "Transactional email provider used for password-recovery links: 'smtp', 'resend', "
            "or (non-production tests only) 'dev_console'. Registration does not require email delivery."
        ),
    )
    email_from: str = Field(
        default="no-reply@cif.local",
        description="Verified sender email address for OTP verification and password-recovery emails.",
    )
    smtp_host: str | None = Field(default=None, description="SMTP server hostname when CIF_EMAIL_PROVIDER=smtp.")
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str | None = Field(default=None)
    smtp_password: str | None = Field(default=None, repr=False)
    smtp_use_tls: bool = Field(
        default=True,
        description="Use STARTTLS upgrade on plain SMTP connection (typically port 587).",
    )
    smtp_use_ssl: bool = Field(
        default=False,
        description="Use implicit SSL/TLS (SMTPS, typically port 465).",
    )
    email_timeout_seconds: int = Field(default=15, ge=3, le=60)
    email_api_key: str | None = Field(default=None, repr=False, description="Transactional email API key (e.g., Resend).")
    pii_encryption_key: str | None = Field(
        default=None,
        repr=False,
        description="Server secret key for encrypting protected PII fields (date of birth) at rest.",
    )
    otp_pepper: str | None = Field(
        default=None,
        repr=False,
        description="Server-side secret pepper mixed into HMAC-SHA256 password-recovery token hashes.",
    )
    password_reset_ttl_minutes: int = Field(default=30, ge=5, le=120)
    password_reset_cooldown_seconds: int = Field(default=60, ge=5, le=600)
    otp_ttl_minutes: int = Field(default=10, ge=1, le=60)
    otp_max_attempts: int = Field(default=5, ge=1, le=20)
    otp_resend_cooldown_seconds: int = Field(default=60, ge=5, le=600)
    min_registration_age_years: int = Field(default=16, ge=13, le=21)
    unverified_account_ttl_hours: int = Field(default=24, ge=1, le=168)
    user_max_upload_size_mb: int = Field(default=15, ge=1, le=250)
    user_storage_quota_mb: int = Field(default=100, ge=10, le=10240)
    user_max_datasets: int = Field(default=10, ge=1, le=500)
    user_max_models: int = Field(default=10, ge=1, le=500)
    user_compute_hourly_limit: int = Field(default=60, ge=1, le=5000)
    user_compute_concurrency: int = Field(default=4, ge=1, le=32)
    workspace_cache_max_entries: int = Field(default=32, ge=2, le=512)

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

    @property
    def resolved_auth_mode(self) -> str:
        """Resolve effective access-control mode ('rbac' or 'dev_open').

        Production environments ALWAYS enforce 'rbac' (refusing 'dev_open').
        """
        is_prod = self.environment.strip().lower() == "production"
        if self.auth_mode is not None:
            normalized = self.auth_mode.strip().lower()
            if normalized not in {"rbac", "dev_open"}:
                raise ValueError(f"Unsupported CIF_AUTH_MODE '{self.auth_mode}'. Must be 'rbac' or 'dev_open'.")
            if is_prod and normalized == "dev_open":
                raise ValueError("CIF_AUTH_MODE=dev_open is prohibited when CIF_ENVIRONMENT=production.")
            return normalized
        return "rbac" if is_prod else "dev_open"

    @property
    def security_db_path(self) -> Path:
        return self.resolved_data_root / "security" / "cif_security.db"

    @property
    def reviewer_sandboxes_dir(self) -> Path:
        return self.resolved_data_root / "reviewer_sandboxes"

    @property
    def user_workspaces_dir(self) -> Path:
        return self.resolved_data_root / "workspaces" / "users"

    @property
    def user_max_upload_size_bytes(self) -> int:
        return self.user_max_upload_size_mb * 1024 * 1024

    @property
    def user_storage_quota_bytes(self) -> int:
        return self.user_storage_quota_mb * 1024 * 1024

    @classmethod
    def from_yaml_and_env(
        cls,
        config_file: Path | None = None,
        env_file: Path | None = None,
    ) -> CIFSettings:
        """Load YAML defaults, optional local `.env`, and OS `CIF_*` environment variables.

        Precedence (highest to lowest):
          1. OS environment variables (`CIF_*`)
          2. Local `.env` file (`<repo_root>/.env` or `<repo_root>/backend/.env`, if present)
          3. YAML defaults (`configs/default.yaml`)
          4. Pydantic field defaults
        """
        root = _find_repo_root()
        target = config_file or (root / "configs" / "default.yaml")
        raw = _load_yaml_defaults(target)

        resolved_env_file: Path | None = None
        if env_file is not None:
            resolved_env_file = env_file if env_file.exists() else None
        else:
            for candidate in (root / ".env", root / "backend" / ".env"):
                if candidate.exists():
                    resolved_env_file = candidate
                    break
        dotenv_keys = _read_dotenv_nonempty_keys(resolved_env_file)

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

        # Only supply YAML values when neither OS env nor .env provides CIF_<FIELD>.
        init_kwargs = {
            field: value
            for field, value in yaml_candidates.items()
            if not _has_env_override(field, dotenv_keys=dotenv_keys)
        }
        if resolved_env_file is not None:
            return cls(_env_file=resolved_env_file, **init_kwargs)
        return cls(**init_kwargs)


@lru_cache(maxsize=1)
def get_settings() -> CIFSettings:
    """Return cached CIF runtime configuration."""
    return CIFSettings.from_yaml_and_env()
