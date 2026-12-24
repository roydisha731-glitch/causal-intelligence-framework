"""Core SecurityService combining multi-user registration, OTP verification, recovery, sessions, CSRF, RBAC & audit."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

from fastapi import HTTPException, Request, status

from cif.core.config import CIFSettings
from cif.security.email import EmailProvider, create_email_provider
from cif.security.models import (
    AuditEventRecord,
    ChangePasswordRequest,
    CreateReviewerRequest,
    CreateReviewerResponse,
    ForgotPasswordRequest,
    LoginRequest,
    Principal,
    RegisterRequest,
    ResetPasswordRequest,
    Role,
    SessionSummary,
    UpdateUserRequest,
    UserSummary,
    Visibility,
    VisibilityRecord,
)
from cif.security.otp import mask_email
from cif.security.password import (
    generate_csrf_token,
    generate_session_token,
    hash_secret,
    hash_session_token,
    verify_secret,
)
from cif.security.pii import decrypt_pii, encrypt_pii, validate_date_of_birth
from cif.security.sandbox import ReviewerSandboxManager
from cif.security.store import SecurityStore

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _ip_matches_trusted(client_ip: str, trusted_entries: list[str]) -> bool:
    if not client_ip:
        return False
    try:
        addr = ipaddress.ip_address(client_ip)
    except ValueError:
        return client_ip in trusted_entries
    for entry in trusted_entries:
        try:
            if "/" in entry:
                if addr in ipaddress.ip_network(entry, strict=False):
                    return True
            else:
                if addr == ipaddress.ip_address(entry):
                    return True
        except ValueError:
            if client_ip == entry:
                return True
    return False


def _validate_strong_password(password: str, confirm_password: str, *, email: str = "", dob: str = "") -> None:
    if password != confirm_password:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error_code": "PASSWORD_MISMATCH", "message": "Password and confirmation password must match."},
        )
    if len(password) < 12:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error_code": "WEAK_PASSWORD", "message": "Password must be at least 12 characters long."},
        )
    has_letter = any(c.isalpha() for c in password)
    has_digit = any(c.isdigit() for c in password)
    if not (has_letter and has_digit):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "error_code": "WEAK_PASSWORD",
                "message": "Password must contain both letters and numbers.",
            },
        )
    if dob and dob.strip():
        dob_clean = dob.strip()
        dob_compact = dob_clean.replace("-", "")
        if dob_clean in password or (len(dob_compact) >= 6 and dob_compact in password):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "error_code": "WEAK_PASSWORD",
                    "message": "Password must not contain your date of birth.",
                },
            )
    if email and "@" in email:
        local = email.split("@", 1)[0].lower()
        if len(local) >= 4 and local in password.lower():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "error_code": "WEAK_PASSWORD",
                    "message": "Password must not contain your email address.",
                },
            )


def _derive_device_label(request: Request | None) -> str:
    if request is None:
        return "API Client"
    ua = (request.headers.get("User-Agent") or "").lower()
    if "chrome" in ua and "edg" not in ua:
        browser = "Chrome"
    elif "safari" in ua and "chrome" not in ua:
        browser = "Safari"
    elif "firefox" in ua:
        browser = "Firefox"
    elif "edg" in ua:
        browser = "Edge"
    else:
        browser = "Browser/Client"
    if "mac" in ua:
        os_name = "macOS"
    elif "windows" in ua:
        os_name = "Windows"
    elif "linux" in ua:
        os_name = "Linux"
    else:
        os_name = "Unknown OS"
    return f"{browser} on {os_name}"


class SecurityService:
    """Authoritative runtime service for CIF multi-user auth, OTP, sessions, RBAC, and audit logging."""

    def __init__(self, settings: CIFSettings, *, email_provider: EmailProvider | None = None) -> None:
        self.settings = settings
        self.auth_mode = settings.resolved_auth_mode
        self.store = SecurityStore(settings.security_db_path)
        self.email_provider: EmailProvider = email_provider or create_email_provider(settings)
        self.workspace_pool: Any | None = None
        self.sandbox = ReviewerSandboxManager(
            store=self.store,
            sandboxes_dir=settings.reviewer_sandboxes_dir,
            per_minute_limit=settings.reviewer_rate_limit_per_minute,
            hourly_limit=settings.reviewer_compute_hourly_limit,
            max_concurrency=settings.reviewer_compute_concurrency,
            max_artifacts_per_reviewer=settings.reviewer_max_sandbox_artifacts,
        )

    def _pii_master_key(self) -> str:
        if self.settings.pii_encryption_key:
            return self.settings.pii_encryption_key
        if self.settings.environment.strip().lower() == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "PII_ENCRYPTION_KEY_MISSING",
                    "message": "CIF_PII_ENCRYPTION_KEY must be configured in production.",
                },
            )
        return "cif-local-dev-ephemeral-pii-key"

    def _otp_pepper(self) -> str:
        if self.settings.otp_pepper:
            return self.settings.otp_pepper
        if self.settings.environment.strip().lower() == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "OTP_PEPPER_MISSING",
                    "message": "CIF_OTP_PEPPER must be configured in production.",
                },
            )
        return "cif-local-dev-ephemeral-otp-pepper"

    # ------------------------------------------------------------------
    # Client IP & Request Token Extraction
    # ------------------------------------------------------------------
    def resolve_client_ip(self, request: Request) -> str:
        """Trust X-Forwarded-For ONLY when the direct peer IP is in CIF_TRUSTED_PROXIES."""
        peer_ip = request.client.host if request.client else "unknown"
        if _ip_matches_trusted(peer_ip, self.settings.trusted_proxies):
            xff = request.headers.get("X-Forwarded-For", "").strip()
            if xff:
                first_hop = xff.split(",")[0].strip()
                if first_hop:
                    return first_hop
        return peer_ip

    def _extract_api_token(self, request: Request) -> str | None:
        auth_header = request.headers.get("Authorization")
        if auth_header:
            parts = auth_header.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
        api_key = request.headers.get("X-CIF-API-Key")
        if api_key and api_key.strip():
            return api_key.strip()
        return None

    # ------------------------------------------------------------------
    # Principal Resolution
    # ------------------------------------------------------------------
    def resolve_principal(self, request: Request) -> Principal:
        """Resolve the caller Principal from session cookie, Admin API token, or dev_open mode."""
        raw_cookie = request.cookies.get(self.settings.session_cookie_name)
        if raw_cookie:
            sess = self.store.get_active_session_by_token_hash(hash_session_token(raw_cookie))
            if sess is not None:
                return Principal(
                    role=Role(sess["role"]),
                    user_id=sess["user_id"],
                    username=sess["username"],
                    full_name=sess.get("full_name") or sess["username"],
                    email=sess.get("email"),
                    email_verified=bool(sess.get("email_verified", 1)),
                    authenticated=True,
                    auth_method="session",
                    session_id=sess["session_id"],
                    csrf_token=sess["csrf_token"],
                    expires_at=_parse_dt(sess["expires_at"]),
                )

        supplied_token = self._extract_api_token(request)
        expected_token = self.settings.api_access_token
        if supplied_token and expected_token and hmac.compare_digest(supplied_token, expected_token):
            return Principal(
                role=Role.ADMIN,
                user_id="api-admin",
                username="api-admin",
                full_name="API Administrator",
                email_verified=True,
                authenticated=True,
                auth_method="api_token",
            )

        if self.auth_mode == "dev_open" and not self.settings.auth_enabled:
            return Principal(
                role=Role.ADMIN,
                user_id="dev-local-admin",
                username="local-dev",
                full_name="Local Developer",
                email_verified=True,
                authenticated=False,
                auth_method="dev_open",
            )

        return Principal(
            role=Role.PUBLIC_VIEWER,
            user_id=None,
            username=None,
            authenticated=False,
            auth_method="anonymous",
        )

    def verify_csrf(self, request: Request, principal: Principal) -> bool:
        """Verify X-CIF-CSRF-Token for cookie-authenticated state-changing requests."""
        if principal.auth_method != "session":
            return True
        supplied = request.headers.get("X-CIF-CSRF-Token", "").strip()
        expected = principal.csrf_token or ""
        return bool(supplied and expected and hmac.compare_digest(supplied, expected))

    # ------------------------------------------------------------------
    # Unified Public Self-Registration & Single-Use Password Reset Links
    # ------------------------------------------------------------------
    def _decrypt_user_dob_safe(self, user_row: dict[str, Any] | None) -> str:
        if not user_row:
            return ""
        enc = user_row.get("date_of_birth_enc")
        if not enc:
            return ""
        try:
            return decrypt_pii(enc, master_key=self._pii_master_key())
        except Exception:
            return ""

    def _hash_reset_token(self, raw_token: str) -> str:
        return hmac.new(
            self._otp_pepper().encode("utf-8"),
            f"password_reset:{raw_token.strip()}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _build_reset_link(self, raw_token: str) -> str:
        base = self.settings.frontend_base_url.strip().rstrip("/")
        return f"{base}/?{urlencode({'reset_token': raw_token})}"

    def _require_email_provider_configured(self, *, email: str) -> None:
        """Fail closed BEFORE user lookup when password-recovery email delivery is unconfigured."""
        if not getattr(self.email_provider, "is_configured", self.email_provider.provider_name != "unconfigured"):
            self.email_provider.send_password_reset_link(
                to_email=email,
                full_name="",
                reset_url="",
                expires_minutes=self.settings.password_reset_ttl_minutes,
            )

    def register_user_and_create_session(
        self,
        payload: RegisterRequest,
        *,
        request: Request | None = None,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> tuple[Principal, str]:
        """Validate and immediately create an ordinary Role.USER account + authenticated session (no OTP)."""
        if not self.settings.public_registration_enabled:
            self.record_audit(
                request_id=request_id,
                actor_id=None,
                actor_role=Role.PUBLIC_VIEWER.value,
                action="auth.register",
                resource_type="user",
                status_code=403,
                client_ip=client_ip,
                outcome="denied",
                details={"reason": "public_registration_disabled"},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "REGISTRATION_DISABLED",
                    "message": (
                        "Public self-registration is currently disabled on this CIF demonstration deployment."
                    ),
                },
            )

        email = payload.email.strip().lower()
        if not _EMAIL_RE.match(email):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error_code": "INVALID_EMAIL", "message": "Please provide a valid email address."},
            )

        full_name = " ".join(payload.full_name.strip().split())
        if len(full_name) < 2:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error_code": "INVALID_FULL_NAME", "message": "Full name must be at least 2 characters."},
            )

        try:
            dob = validate_date_of_birth(
                payload.date_of_birth,
                min_age_years=self.settings.min_registration_age_years,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error_code": "INVALID_DATE_OF_BIRTH", "message": str(exc)},
            ) from exc

        _validate_strong_password(
            payload.password,
            payload.confirm_password,
            email=email,
            dob=dob.isoformat(),
        )

        existing = self.store.get_user_row_by_email(email) or self.store.get_user_row_by_username(email)
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error_code": "EMAIL_ALREADY_REGISTERED",
                    "message": (
                        "An account with this email address already exists. "
                        "Sign in with your email and password or use Forgot Password to recover access."
                    ),
                },
            )

        user_id = f"usr-{uuid.uuid4().hex[:10]}"
        dob_enc = encrypt_pii(dob.isoformat(), master_key=self._pii_master_key())
        self.store.create_user(
            user_id=user_id,
            username=email,
            full_name=full_name,
            email=email,
            date_of_birth_enc=dob_enc,
            role=Role.USER,
            password_hash=hash_secret(payload.password),
            email_verified=True,
            storage_quota_bytes=self.settings.user_storage_quota_bytes,
            created_by="self-registration",
        )
        user_row = self.store.get_user_row_by_id(user_id)
        assert user_row is not None
        principal, raw_token = self._issue_session_for_user(user_row, request=request, client_ip=client_ip)
        self.record_audit(
            request_id=request_id,
            actor_id=user_id,
            actor_role=Role.USER.value,
            action="auth.register",
            resource_type="user",
            resource_id=user_id,
            status_code=201,
            client_ip=client_ip,
            outcome="allowed",
            details={"email": mask_email(email), "session_id": principal.session_id},
        )
        return principal, raw_token

    def request_password_reset(
        self,
        payload: ForgotPasswordRequest,
        *,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> dict[str, Any]:
        """Issue and email a secure, expiring, single-use password reset link (anti-enumeration safe)."""
        email = payload.email.strip().lower()
        self._require_email_provider_configured(email=email)
        user_row = self.store.get_user_row_by_email(email)
        if user_row is not None and user_row["is_active"] and user_row.get("password_hash"):
            now = datetime.now(timezone.utc)
            latest = self.store.get_latest_password_reset_token(email=email)
            in_cooldown = False
            if latest is not None:
                cooldown_until = _parse_dt(latest.get("resend_available_at"))
                if cooldown_until and cooldown_until > now:
                    in_cooldown = True
            recent_count = self.store.count_recent_password_reset_requests(email=email, window_minutes=60)
            if not in_cooldown and recent_count < 5:
                raw_token = secrets.token_urlsafe(32)
                token_hash = self._hash_reset_token(raw_token)
                token_id = f"rst-{uuid.uuid4().hex[:12]}"
                expires_at = now + timedelta(minutes=self.settings.password_reset_ttl_minutes)
                resend_at = now + timedelta(seconds=self.settings.password_reset_cooldown_seconds)
                reset_url = self._build_reset_link(raw_token)

                # Deliver email BEFORE committing/invalidating prior valid reset links
                self.email_provider.send_password_reset_link(
                    to_email=email,
                    full_name=user_row.get("full_name") or user_row["username"],
                    reset_url=reset_url,
                    expires_minutes=self.settings.password_reset_ttl_minutes,
                )
                self.store.create_password_reset_token(
                    token_id=token_id,
                    user_id=user_row["user_id"],
                    email=email,
                    token_hash=token_hash,
                    expires_at=expires_at,
                    resend_available_at=resend_at,
                    request_ip=client_ip,
                )
                self.record_audit(
                    request_id=request_id,
                    actor_id=user_row["user_id"],
                    actor_role=user_row["role"],
                    action="auth.password_reset_requested",
                    resource_type="password_reset_token",
                    resource_id=token_id,
                    status_code=200,
                    client_ip=client_ip,
                    outcome="allowed",
                    details={"recipient": mask_email(email), "provider": self.email_provider.provider_name},
                )
        return {
            "accepted": True,
            "message": "If an account exists for that email, a single-use password reset link has been sent.",
        }

    def reset_password(
        self,
        payload: ResetPasswordRequest,
        *,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> dict[str, Any]:
        """Redeem a single-use expiring password reset token, update password, and revoke all prior sessions."""
        raw_token = payload.token.strip()
        token_hash = self._hash_reset_token(raw_token)
        token_row = self.store.get_password_reset_token_by_hash(token_hash)
        now = datetime.now(timezone.utc)
        if token_row is None or token_row.get("consumed_at") is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "RESET_TOKEN_INVALID_OR_EXPIRED",
                    "message": "Password reset link is invalid or has already been used.",
                },
            )
        exp = _parse_dt(token_row.get("expires_at"))
        if exp is None or exp <= now:
            self.store.consume_password_reset_token(token_row["token_id"])
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "RESET_TOKEN_EXPIRED",
                    "message": "Password reset link has expired. Please request a new reset link.",
                },
            )

        user_id = token_row["user_id"]
        user_row = self.store.get_user_row_by_id(user_id)
        if user_row is None or not user_row["is_active"]:
            self.store.consume_password_reset_token(token_row["token_id"])
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error_code": "ACCOUNT_INACTIVE", "message": "Account is no longer active."},
            )

        stored_dob = self._decrypt_user_dob_safe(user_row)
        _validate_strong_password(
            payload.new_password,
            payload.confirm_password,
            email=user_row.get("email") or token_row.get("email") or "",
            dob=stored_dob,
        )

        # Atomically claim the single-use unexpired token (prevents concurrent double-redemption TOCTOU races)
        if not self.store.consume_password_reset_token(token_row["token_id"], require_unexpired=True):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "RESET_TOKEN_INVALID_OR_EXPIRED",
                    "message": "Password reset link is invalid, expired, or has already been used.",
                },
            )
        self.store.update_password_hash(user_id, hash_secret(payload.new_password))
        if not user_row.get("email_verified"):
            self.store.mark_email_verified(user_id)
        revoked = self.store.revoke_user_sessions(user_id)
        self.record_audit(
            request_id=request_id,
            actor_id=user_id,
            actor_role=user_row["role"],
            action="auth.reset_password",
            resource_type="user",
            resource_id=user_id,
            status_code=200,
            client_ip=client_ip,
            outcome="allowed",
            details={"sessions_revoked": revoked},
        )
        return {
            "reset": True,
            "sessions_revoked": revoked,
            "message": "Password updated successfully. All prior sessions have been signed out; please sign in.",
        }

    def change_password(
        self,
        principal: Principal,
        payload: ChangePasswordRequest,
        *,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> dict[str, Any]:
        if not principal.user_id:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"error_code": "UNAUTHORIZED", "message": "Sign in required."})
        user_row = self.store.get_user_row_by_id(principal.user_id)
        if user_row is None or not verify_secret(payload.current_password, user_row.get("password_hash")):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error_code": "INVALID_CURRENT_PASSWORD", "message": "Current password is incorrect."},
            )
        _validate_strong_password(
            payload.new_password,
            payload.confirm_password,
            email=user_row.get("email") or "",
            dob=self._decrypt_user_dob_safe(user_row),
        )
        self.store.update_password_hash(principal.user_id, hash_secret(payload.new_password))
        revoked = self.store.revoke_user_sessions(principal.user_id, except_session_id=principal.session_id)
        self.record_audit(
            request_id=request_id,
            actor_id=principal.user_id,
            actor_role=principal.role.value,
            action="auth.change_password",
            resource_type="user",
            resource_id=principal.user_id,
            status_code=200,
            client_ip=client_ip,
            outcome="allowed",
            details={"other_sessions_revoked": revoked},
        )
        return {"changed": True, "other_sessions_revoked": revoked}

    # ------------------------------------------------------------------
    # Admin Bootstrap, Reviewer Provisioning & Login
    # ------------------------------------------------------------------
    def bootstrap_admin(self, *, username: str, password: str, email: str | None = None) -> UserSummary:
        if len(password) < 12:
            raise ValueError("Admin password must be at least 12 characters long.")
        existing = self.store.get_user_row_by_username(username)
        if existing is not None:
            raise ValueError(f"User '{username}' already exists.")
        user_id = f"adm-{uuid.uuid4().hex[:10]}"
        return self.store.create_user(
            user_id=user_id,
            username=username,
            full_name="CIF Administrator",
            email=email,
            role=Role.ADMIN,
            password_hash=hash_secret(password),
            email_verified=True,
            created_by="cli-bootstrap",
            notes="Primary CIF Administrator",
        )

    def create_reviewer(
        self,
        req: CreateReviewerRequest,
        *,
        created_by: str,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> CreateReviewerResponse:
        email = req.email.strip().lower()
        if not _EMAIL_RE.match(email):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"error_code": "INVALID_EMAIL", "message": "Please provide a valid reviewer email address."},
            )
        _validate_strong_password(req.password, req.password, email=email)
        username = (req.username or email).strip().lower()
        if (
            self.store.get_user_row_by_email(email) is not None
            or self.store.get_user_row_by_username(username) is not None
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error_code": "USER_ALREADY_EXISTS",
                    "message": "An account with this email or username already exists. Promote the existing user instead.",
                },
            )
        expires_at = datetime.now(timezone.utc) + timedelta(days=req.expires_in_days)
        user_id = f"rev-{uuid.uuid4().hex[:10]}"
        user = self.store.create_user(
            user_id=user_id,
            username=username,
            full_name=(req.full_name or username).strip(),
            email=email,
            role=Role.REVIEWER,
            password_hash=hash_secret(req.password),
            email_verified=True,
            expires_at=expires_at,
            created_by=created_by,
            notes=req.notes,
        )
        self.record_audit(
            request_id=request_id,
            actor_id=created_by,
            actor_role=Role.ADMIN.value,
            action="admin.create_reviewer",
            resource_type="user",
            resource_id=user.user_id,
            status_code=201,
            client_ip=client_ip,
            outcome="allowed",
            details={"email": mask_email(email), "expires_at": expires_at.isoformat()},
        )
        return CreateReviewerResponse(user=user)

    def update_user(
        self,
        user_id: str,
        req: UpdateUserRequest,
        *,
        actor_id: str,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> UserSummary:
        existing = self.store.get_user_row_by_id(user_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error_code": "USER_NOT_FOUND", "message": f"User '{user_id}' was not found."},
            )
        old_role = existing["role"]
        role_changed = False
        target_role: Role | None = None
        if req.role is not None and req.role.value != old_role:
            if old_role == Role.ADMIN.value or req.role not in (Role.USER, Role.REVIEWER):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "error_code": "ROLE_CHANGE_FORBIDDEN",
                        "message": "Only transitions between 'user' and 'reviewer' are permitted via Admin governance.",
                    },
                )
            target_role = req.role
            role_changed = True

        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=req.expires_in_days)
            if req.expires_in_days is not None
            else None
        )
        quota_bytes = req.storage_quota_mb * 1024 * 1024 if req.storage_quota_mb is not None else None
        updated = self.store.update_user(
            user_id=user_id,
            role=target_role,
            is_active=req.is_active,
            expires_at=expires_at,
            clear_expires_at=req.clear_expiration,
            storage_quota_bytes=quota_bytes,
            notes=req.notes,
        )
        assert updated is not None
        sessions_revoked = 0
        if req.revoke_sessions or req.is_active is False or role_changed:
            sessions_revoked = self.store.revoke_user_sessions(user_id)
        action = (
            "admin.promote_reviewer"
            if role_changed and target_role == Role.REVIEWER
            else "admin.demote_reviewer"
            if role_changed and target_role == Role.USER
            else "admin.update_user"
        )
        self.record_audit(
            request_id=request_id,
            actor_id=actor_id,
            actor_role=Role.ADMIN.value,
            action=action,
            resource_type="user",
            resource_id=user_id,
            status_code=200,
            client_ip=client_ip,
            outcome="allowed",
            details={
                "old_role": old_role,
                "new_role": updated.role.value,
                "is_active": updated.is_active,
                "sessions_revoked": sessions_revoked,
            },
        )
        return updated

    def _issue_session_for_user(
        self,
        user_row: dict[str, Any],
        *,
        request: Request | None = None,
        client_ip: str | None = None,
    ) -> tuple[Principal, str]:
        now = datetime.now(timezone.utc)
        user_exp = _parse_dt(user_row.get("expires_at"))
        raw_token = generate_session_token()
        csrf_token = generate_csrf_token()
        session_id = f"sess-{uuid.uuid4().hex[:12]}"
        sess_exp = now + timedelta(hours=self.settings.session_ttl_hours)
        if user_exp and user_exp < sess_exp:
            sess_exp = user_exp

        role = Role(user_row["role"])
        self.store.create_session(
            session_id=session_id,
            token_hash=hash_session_token(raw_token),
            user_id=user_row["user_id"],
            role=role,
            csrf_token=csrf_token,
            expires_at=sess_exp,
            ip_address=client_ip,
            device_label=_derive_device_label(request),
        )
        principal = Principal(
            role=role,
            user_id=user_row["user_id"],
            username=user_row["username"],
            full_name=user_row.get("full_name") or user_row["username"],
            email=user_row.get("email"),
            email_verified=bool(user_row.get("email_verified", 1)),
            authenticated=True,
            auth_method="session",
            session_id=session_id,
            csrf_token=csrf_token,
            expires_at=sess_exp,
        )
        return principal, raw_token

    def authenticate_and_create_session(
        self,
        payload: LoginRequest,
        *,
        request: Request | None = None,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> tuple[Principal, str]:
        """Unified email/username + password authentication for Admin, Academic Reviewer, and Registered User."""
        now = datetime.now(timezone.utc)
        user_row: dict[str, Any] | None = None
        verified = False
        identifier = (payload.email or payload.username or "").strip()

        if identifier and payload.password:
            user_row = self.store.get_user_row_by_username(identifier)
            if user_row is not None:
                locked_until = _parse_dt(user_row.get("locked_until"))
                if locked_until and locked_until > now:
                    self.record_audit(
                        request_id=request_id,
                        actor_id=user_row["user_id"],
                        actor_role=user_row["role"],
                        action="auth.login",
                        status_code=429,
                        client_ip=client_ip,
                        outcome="locked",
                        details={"reason": "account_temporarily_locked"},
                    )
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail={
                            "error_code": "LOGIN_TEMPORARILY_LOCKED",
                            "message": "Too many failed sign-in attempts. Please wait before trying again.",
                        },
                    )
                verified = verify_secret(payload.password, user_row.get("password_hash"))
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "error_code": "MISSING_CREDENTIALS",
                    "message": "Provide your email address and password to sign in.",
                },
            )

        if user_row is None or not verified:
            if user_row is not None:
                fails = int(user_row.get("failed_login_count") or 0) + 1
                lock_until = (
                    now + timedelta(minutes=self.settings.login_lockout_minutes)
                    if fails >= self.settings.login_max_failed_attempts
                    else None
                )
                self.store.update_user_login_state(
                    user_id=user_row["user_id"],
                    failed_login_count=fails,
                    locked_until=lock_until,
                )
            self.record_audit(
                request_id=request_id,
                actor_id=user_row["user_id"] if user_row else None,
                actor_role=user_row["role"] if user_row else "anonymous",
                action="auth.login",
                status_code=401,
                client_ip=client_ip,
                outcome="denied",
                details={"reason": "invalid_credentials"},
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error_code": "INVALID_CREDENTIALS", "message": "Invalid email or password."},
            )

        user_exp = _parse_dt(user_row.get("expires_at"))
        if not user_row["is_active"] or (user_exp and user_exp <= now):
            self.record_audit(
                request_id=request_id,
                actor_id=user_row["user_id"],
                actor_role=user_row["role"],
                action="auth.login",
                status_code=403,
                client_ip=client_ip,
                outcome="denied",
                details={"reason": "account_inactive_or_expired"},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "ACCOUNT_INACTIVE_OR_EXPIRED",
                    "message": "This account is deactivated or has expired. Contact the CIF administrator.",
                },
            )

        # Preserve & activate any legacy pre-migration account that was previously awaiting OTP
        if not user_row.get("email_verified"):
            self.store.mark_email_verified(user_row["user_id"])
            user_row["email_verified"] = 1

        self.store.update_user_login_state(
            user_id=user_row["user_id"],
            failed_login_count=0,
            locked_until=None,
            last_login_at=now,
        )
        principal, raw_token = self._issue_session_for_user(user_row, request=request, client_ip=client_ip)
        self.record_audit(
            request_id=request_id,
            actor_id=principal.user_id,
            actor_role=principal.role.value,
            action="auth.login",
            status_code=200,
            client_ip=client_ip,
            outcome="allowed",
            details={"session_id": principal.session_id},
        )
        return principal, raw_token

    def logout_session(
        self,
        principal: Principal,
        *,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> None:
        if principal.session_id:
            self.store.revoke_session(principal.session_id)
            self.record_audit(
                request_id=request_id,
                actor_id=principal.user_id,
                actor_role=principal.role.value,
                action="auth.logout",
                status_code=200,
                client_ip=client_ip,
                outcome="allowed",
                details={"session_id": principal.session_id},
            )

    def logout_all_sessions(
        self,
        principal: Principal,
        *,
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> int:
        if not principal.user_id:
            return 0
        revoked = self.store.revoke_user_sessions(principal.user_id)
        self.record_audit(
            request_id=request_id,
            actor_id=principal.user_id,
            actor_role=principal.role.value,
            action="auth.logout_all",
            status_code=200,
            client_ip=client_ip,
            outcome="allowed",
            details={"sessions_revoked": revoked},
        )
        return revoked

    def list_own_sessions(self, principal: Principal) -> list[SessionSummary]:
        if not principal.user_id:
            return []
        return self.store.list_user_sessions(user_id=principal.user_id, current_session_id=principal.session_id)

    def revoke_own_session(self, principal: Principal, session_id: str) -> bool:
        if not principal.user_id:
            return False
        return self.store.revoke_session(session_id, owner_user_id=principal.user_id)

    def verify_user_password(self, user_id: str, password: str) -> bool:
        user_row = self.store.get_user_row_by_id(user_id)
        if user_row is None:
            return False
        return verify_secret(password, user_row.get("password_hash"))

    # ------------------------------------------------------------------
    # Fail-Closed Artifact Visibility (Admin / Reviewer / Public Shared Registry)
    # ------------------------------------------------------------------
    def get_visibility(self, artifact_type: str, artifact_id: str) -> VisibilityRecord:
        rec = self.store.get_visibility(artifact_type, artifact_id)
        if rec is not None:
            return rec
        return VisibilityRecord(
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            visibility=Visibility.PRIVATE,
            allow_raw_preview=False,
        )

    def set_visibility(
        self,
        *,
        artifact_type: str,
        artifact_id: str,
        visibility: Visibility,
        allow_raw_preview: bool,
        actor_id: str,
        notes: str = "",
        request_id: str | None = None,
        client_ip: str | None = None,
    ) -> VisibilityRecord:
        if visibility == Visibility.REVIEWER_SANDBOX:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "error_code": "INVALID_VISIBILITY_TARGET",
                    "message": "Visibility must be 'private', 'reviewer_demo', or 'published_public'.",
                },
            )
        rec = self.store.upsert_visibility(
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            visibility=visibility,
            allow_raw_preview=allow_raw_preview if artifact_type == "dataset" else False,
            published_by=actor_id,
            notes=notes,
        )
        self.record_audit(
            request_id=request_id,
            actor_id=actor_id,
            actor_role=Role.ADMIN.value,
            action="admin.set_visibility",
            resource_type=artifact_type,
            resource_id=artifact_id,
            status_code=200,
            client_ip=client_ip,
            outcome="allowed",
            details={"visibility": visibility.value, "allow_raw_preview": rec.allow_raw_preview},
        )
        return rec

    def can_read_artifact(self, principal: Principal, artifact_type: str, artifact_id: str) -> bool:
        """Return True iff `principal` is permitted to read `(artifact_type, artifact_id)` in their resolved registry.

        Note: Registered Users (Role.USER) are physically routed via `get_registry()` to their own
        isolated WorkspaceRegistryPool CIFRegistry, so all artifacts present inside that registry belong
        exclusively to that user.
        """
        if principal.is_admin or principal.is_user:
            return True
        rec = self.get_visibility(artifact_type, artifact_id)
        if principal.is_public:
            return rec.visibility == Visibility.PUBLISHED_PUBLIC
        if principal.is_reviewer:
            if rec.visibility in (Visibility.PUBLISHED_PUBLIC, Visibility.REVIEWER_DEMO):
                return True
            if rec.visibility == Visibility.REVIEWER_SANDBOX and rec.owner_id == principal.user_id:
                return True
            return False
        return False

    def can_preview_dataset(self, principal: Principal, dataset_id: str) -> bool:
        if principal.is_admin or principal.is_user:
            return True
        rec = self.get_visibility("dataset", dataset_id)
        if not rec.allow_raw_preview:
            return False
        return self.can_read_artifact(principal, "dataset", dataset_id)

    def can_execute_demo_on(self, principal: Principal, artifact_type: str, artifact_id: str) -> bool:
        if principal.is_admin or principal.is_user:
            return True
        if not principal.is_reviewer:
            return False
        rec = self.get_visibility(artifact_type, artifact_id)
        if rec.visibility in (Visibility.REVIEWER_DEMO, Visibility.PUBLISHED_PUBLIC):
            return True
        if rec.visibility == Visibility.REVIEWER_SANDBOX and rec.owner_id == principal.user_id:
            return True
        return False

    def assert_can_read(self, principal: Principal, artifact_type: str, artifact_id: str) -> None:
        if not self.can_read_artifact(principal, artifact_type, artifact_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "ARTIFACT_NOT_FOUND",
                    "message": "The requested artifact was not found or is not accessible.",
                },
            )

    def assert_can_preview(self, principal: Principal, dataset_id: str) -> None:
        if not self.can_read_artifact(principal, "dataset", dataset_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "DATASET_NOT_FOUND",
                    "message": "The requested dataset was not found or is not accessible.",
                },
            )
        if not self.can_preview_dataset(principal, dataset_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "RAW_PREVIEW_DISABLED",
                    "message": "Raw row preview is disabled for this dataset under its current publication policy.",
                },
            )

    def assert_can_execute_demo(self, principal: Principal, artifact_type: str, artifact_id: str) -> None:
        if not self.can_execute_demo_on(principal, artifact_type, artifact_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "DEMO_ACCESS_DENIED",
                    "message": "Referenced artifact is unavailable or not authorized for demonstration execution.",
                },
            )

    # ------------------------------------------------------------------
    # Audit Logging
    # ------------------------------------------------------------------
    def record_audit(
        self,
        *,
        request_id: str | None,
        actor_id: str | None,
        actor_role: str,
        action: str,
        resource_type: str | None = None,
        resource_id: str | None = None,
        status_code: int | None = None,
        client_ip: str | None = None,
        outcome: str = "allowed",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.store.record_audit_event(
            event_id=f"aud-{uuid.uuid4().hex[:12]}",
            request_id=request_id,
            actor_id=actor_id,
            actor_role=actor_role,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            status_code=status_code,
            client_ip=client_ip,
            outcome=outcome,
            details=details,
        )

    def list_audit_events(self, *, limit: int = 100, offset: int = 0) -> list[AuditEventRecord]:
        return self.store.list_audit_events(limit=limit, offset=offset)
