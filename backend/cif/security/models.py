"""Typed Pydantic models and enums for CIF's multi-user authentication, RBAC, and workspace isolation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Role(str, Enum):
    """CIF access-control roles (Public Landing/Showcase + 3 authenticated roles)."""

    PUBLIC_VIEWER = "public_viewer"
    USER = "user"
    REVIEWER = "reviewer"
    ADMIN = "admin"


class Visibility(str, Enum):
    """Fail-closed visibility classification for Admin/shared CIF datasets and scientific artifacts."""

    PRIVATE = "private"
    REVIEWER_DEMO = "reviewer_demo"
    PUBLISHED_PUBLIC = "published_public"
    REVIEWER_SANDBOX = "reviewer_sandbox"


class Principal(BaseModel):
    """Authenticated or anonymous caller identity attached to each request."""

    model_config = ConfigDict(extra="forbid")

    role: Role = Field(default=Role.PUBLIC_VIEWER)
    user_id: str | None = Field(default=None)
    username: str | None = Field(default=None)
    full_name: str | None = Field(default=None)
    email: str | None = Field(default=None)
    email_verified: bool = Field(default=False)
    authenticated: bool = Field(default=False)
    auth_method: str = Field(default="anonymous")  # anonymous | session | api_token | dev_open
    session_id: str | None = Field(default=None)
    csrf_token: str | None = Field(default=None, repr=False)
    expires_at: datetime | None = Field(default=None)

    @property
    def is_admin(self) -> bool:
        return self.role == Role.ADMIN

    @property
    def is_reviewer(self) -> bool:
        return self.role == Role.REVIEWER

    @property
    def is_user(self) -> bool:
        return self.role == Role.USER

    @property
    def is_public(self) -> bool:
        return self.role == Role.PUBLIC_VIEWER


class RoleCapabilities(BaseModel):
    """Explicit UI/API capability flags derived from the authenticated role."""

    can_upload_datasets: bool = False
    can_manage_configs: bool = False
    can_train_models: bool = False
    can_run_demos: bool = False
    can_run_full_analyses: bool = False
    can_publish_artifacts: bool = False
    can_manage_users: bool = False
    can_view_audit_logs: bool = False
    can_submit_monitoring_feedback: bool = False
    can_delete_own_artifacts: bool = False
    can_clone_public_samples: bool = False
    can_manage_own_account: bool = False
    is_sandboxed: bool = False
    has_private_workspace: bool = False
    workspace_scope: str = "public"


class WorkspaceQuotaSummary(BaseModel):
    """Storage and compute quota status for a user's private workspace."""

    storage_used_bytes: int = 0
    storage_quota_bytes: int = 100 * 1024 * 1024
    max_upload_size_bytes: int = 15 * 1024 * 1024
    datasets_count: int = 0
    max_datasets: int = 10
    models_count: int = 0
    max_models: int = 10
    compute_runs_last_hour: int = 0
    compute_hourly_limit: int = 60


class AuthMeResponse(BaseModel):
    """Response returned by GET /api/v1/auth/me (never exposes DOB or secrets)."""

    authenticated: bool
    role: Role
    auth_mode: str
    public_registration_enabled: bool = True
    user_id: str | None = None
    username: str | None = None
    full_name: str | None = None
    email: str | None = None
    email_verified: bool = True
    expires_at: datetime | None = None
    csrf_token: str | None = None
    capabilities: RoleCapabilities
    workspace_quota: WorkspaceQuotaSummary | None = None


class RegisterRequest(BaseModel):
    """Self-service registration payload (always creates Role.USER; never accepts a role field)."""

    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=160)
    date_of_birth: str = Field(..., description="ISO YYYY-MM-DD date of birth (protected PII; never an auth factor).")
    password: str = Field(..., min_length=12, max_length=256, repr=False)
    confirm_password: str = Field(..., min_length=12, max_length=256, repr=False)


class LoginRequest(BaseModel):
    """Unified email/username + password login payload for Admin, Academic Reviewer, and Registered User."""

    model_config = ConfigDict(extra="forbid")

    email: str | None = Field(default=None, max_length=160)
    username: str | None = Field(default=None, max_length=160)
    password: str = Field(..., min_length=1, max_length=256, repr=False)


class ForgotPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=5, max_length=160)


class ResetPasswordRequest(BaseModel):
    """Single-use password reset link redemption payload."""

    model_config = ConfigDict(extra="forbid")

    token: str = Field(..., min_length=16, max_length=256, repr=False)
    new_password: str = Field(..., min_length=12, max_length=256, repr=False)
    confirm_password: str = Field(..., min_length=12, max_length=256, repr=False)


class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(..., min_length=1, max_length=256, repr=False)
    new_password: str = Field(..., min_length=12, max_length=256, repr=False)
    confirm_password: str = Field(..., min_length=12, max_length=256, repr=False)


class DeleteAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(..., min_length=1, max_length=256, repr=False)
    confirm_phrase: str = Field(..., description="Must equal 'DELETE MY WORKSPACE'.")


class SessionSummary(BaseModel):
    session_id: str
    issued_at: datetime
    expires_at: datetime
    last_seen_at: datetime
    device_label: str | None = None
    is_current: bool = False


class WorkspaceSummaryResponse(BaseModel):
    user_id: str
    role: Role
    quota: WorkspaceQuotaSummary | None = None
    counts: dict[str, int]


class UserSummary(BaseModel):
    """Safe non-secret user record returned to Admins (never returns DOB or password hashes)."""

    user_id: str
    username: str
    full_name: str = ""
    email: str | None = None
    role: Role
    email_verified: bool = True
    is_active: bool
    expires_at: datetime | None = None
    storage_quota_bytes: int = 100 * 1024 * 1024
    storage_used_bytes: int = 0
    created_at: datetime
    created_by: str | None = None
    last_login_at: datetime | None = None
    has_access_code: bool = False
    notes: str = ""


class CreateReviewerRequest(BaseModel):
    """Admin request to provision a time-limited Academic Reviewer with unified email + password credentials."""

    model_config = ConfigDict(extra="forbid")

    username: str | None = Field(default=None, min_length=3, max_length=160)
    full_name: str | None = Field(default=None, max_length=120)
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=12, max_length=256, repr=False)
    expires_in_days: int = Field(default=14, ge=1, le=365)
    notes: str = Field(default="", max_length=500)


class CreateReviewerResponse(BaseModel):
    """Response returned when Admin provisions a Reviewer account."""

    user: UserSummary


class UpdateUserRequest(BaseModel):
    """Admin request to promote/demote a user between user and reviewer, adjust status/quota/expiry, or revoke sessions."""

    model_config = ConfigDict(extra="forbid")

    role: Role | None = Field(
        default=None,
        description="Optional role transition strictly between 'user' and 'reviewer' (Admin promotion/demotion only).",
    )
    is_active: bool | None = None
    expires_in_days: int | None = Field(default=None, ge=1, le=365)
    clear_expiration: bool = False
    storage_quota_mb: int | None = Field(default=None, ge=10, le=10240)
    revoke_sessions: bool = False
    notes: str | None = Field(default=None, max_length=500)


class VisibilityRecord(BaseModel):
    """Persisted visibility binding for a CIF dataset or scientific artifact."""

    artifact_type: str
    artifact_id: str
    visibility: Visibility = Visibility.PRIVATE
    owner_id: str | None = None
    allow_raw_preview: bool = False
    published_by: str | None = None
    published_at: datetime | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str = ""


class UpdateVisibilityRequest(BaseModel):
    """Admin request to promote or demote an artifact's visibility."""

    model_config = ConfigDict(extra="forbid")

    visibility: Visibility = Field(..., description="Target visibility: private, reviewer_demo, or published_public.")
    allow_raw_preview: bool = Field(
        default=False,
        description="For datasets only: explicitly permits raw row /preview access for non-Admin readers.",
    )
    notes: str = Field(default="", max_length=500)


class AuditEventRecord(BaseModel):
    """Structured security and governance audit log entry."""

    event_id: str
    timestamp: datetime
    request_id: str | None = None
    actor_id: str | None = None
    actor_role: str
    action: str
    resource_type: str | None = None
    resource_id: str | None = None
    status_code: int | None = None
    client_ip: str | None = None
    outcome: str
    details: dict[str, Any] = Field(default_factory=dict)


class PublicShowcaseResponse(BaseModel):
    """Curated read-only payload for unauthenticated Public Viewers and Sample Cloning."""

    role: Role
    published_datasets: list[dict[str, Any]] = Field(default_factory=list)
    published_graphs: list[dict[str, Any]] = Field(default_factory=list)
    published_identifications: list[dict[str, Any]] = Field(default_factory=list)
    published_estimates: list[dict[str, Any]] = Field(default_factory=list)
    published_decisions: list[dict[str, Any]] = Field(default_factory=list)
    published_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    published_experiments: list[dict[str, Any]] = Field(default_factory=list)
    notice: str = (
        "Public Showcase Mode (Read-Only). Only explicitly published scientific artifacts and vetted synthetic "
        "demonstrations are displayed. Create an account to upload your own datasets and run CIF."
    )


def capabilities_for_role(role: Role, auth_mode: str = "rbac") -> RoleCapabilities:
    """Return explicit capability booleans for a resolved principal role."""
    if role == Role.ADMIN:
        return RoleCapabilities(
            can_upload_datasets=True,
            can_manage_configs=True,
            can_train_models=True,
            can_run_demos=True,
            can_run_full_analyses=True,
            can_publish_artifacts=True,
            can_manage_users=auth_mode == "rbac",
            can_view_audit_logs=auth_mode == "rbac",
            can_submit_monitoring_feedback=True,
            can_delete_own_artifacts=True,
            can_clone_public_samples=True,
            can_manage_own_account=True,
            is_sandboxed=False,
            has_private_workspace=True,
            workspace_scope="platform",
        )
    if role == Role.USER:
        return RoleCapabilities(
            can_upload_datasets=True,
            can_manage_configs=True,
            can_train_models=True,
            can_run_demos=True,
            can_run_full_analyses=True,
            can_publish_artifacts=False,
            can_manage_users=False,
            can_view_audit_logs=False,
            can_submit_monitoring_feedback=True,  # Scoped strictly to user's own private workspace
            can_delete_own_artifacts=True,
            can_clone_public_samples=True,
            can_manage_own_account=True,
            is_sandboxed=False,
            has_private_workspace=True,
            workspace_scope="personal",
        )
    if role == Role.REVIEWER:
        return RoleCapabilities(
            can_upload_datasets=False,
            can_manage_configs=False,
            can_train_models=False,
            can_run_demos=True,
            can_run_full_analyses=False,
            can_publish_artifacts=False,
            can_manage_users=False,
            can_view_audit_logs=False,
            can_submit_monitoring_feedback=False,
            can_delete_own_artifacts=False,
            can_clone_public_samples=False,
            can_manage_own_account=True,
            is_sandboxed=True,
            has_private_workspace=False,
            workspace_scope="reviewer_sandbox",
        )
    return RoleCapabilities(workspace_scope="public")
