"""Unified email-and-password authentication, immediate registration, password reset links, and session endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from cif.api.v1.deps import get_app_settings, get_workspace_pool
from cif.core.config import CIFSettings
from cif.security import (
    AuthMeResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    Principal,
    RegisterRequest,
    ResetPasswordRequest,
    SecurityService,
    SessionSummary,
    WorkspaceRegistryPool,
    capabilities_for_role,
    get_current_principal,
    get_security_service,
)

router = APIRouter(prefix="/auth", tags=["Authentication & Access Control"])


def _set_session_cookie(response: Response, settings: CIFSettings, raw_session_token: str) -> None:
    is_prod = settings.environment.strip().lower() == "production"
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_session_token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        path="/",
    )


def _build_auth_me(
    principal: Principal,
    security: SecurityService,
    workspace_pool: WorkspaceRegistryPool | None,
) -> AuthMeResponse:
    quota = None
    if principal.is_user and principal.user_id and workspace_pool is not None:
        quota = workspace_pool.get_user_quota_summary(principal.user_id)
    return AuthMeResponse(
        authenticated=principal.authenticated,
        role=principal.role,
        auth_mode=security.auth_mode,
        public_registration_enabled=security.settings.public_registration_enabled,
        user_id=principal.user_id,
        username=principal.username,
        full_name=principal.full_name,
        email=principal.email,
        email_verified=principal.email_verified,
        expires_at=principal.expires_at,
        csrf_token=principal.csrf_token if principal.auth_method == "session" else None,
        capabilities=capabilities_for_role(principal.role, security.auth_mode),
        workspace_quota=quota,
    )


@router.get(
    "/me",
    response_model=AuthMeResponse,
    summary="Return the current caller's resolved role, session metadata, CSRF token, capabilities, and workspace quota",
)
def get_auth_me(
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> AuthMeResponse:
    return _build_auth_me(principal, security, workspace_pool)


@router.post(
    "/register",
    response_model=AuthMeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new ordinary CIF user account immediately and establish an HttpOnly session",
)
def register_user(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    settings: CIFSettings = Depends(get_app_settings),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> AuthMeResponse:
    principal, raw_token = security.register_user_and_create_session(
        payload,
        request=request,
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )
    _set_session_cookie(response, settings, raw_token)
    return _build_auth_me(principal, security, workspace_pool)


@router.post(
    "/login",
    response_model=AuthMeResponse,
    summary="Unified email-and-password sign-in for Admin, Academic Reviewer, and Registered Users",
)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    settings: CIFSettings = Depends(get_app_settings),
    security: SecurityService = Depends(get_security_service),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> AuthMeResponse:
    request_id = getattr(request.state, "request_id", None)
    client_ip = security.resolve_client_ip(request)
    principal, raw_session_token = security.authenticate_and_create_session(
        payload,
        request=request,
        request_id=request_id,
        client_ip=client_ip,
    )
    _set_session_cookie(response, settings, raw_session_token)
    return _build_auth_me(principal, security, workspace_pool)


@router.post(
    "/logout",
    summary="Revoke the active server-side session and clear the session cookie",
)
def logout(
    request: Request,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    settings: CIFSettings = Depends(get_app_settings),
    security: SecurityService = Depends(get_security_service),
) -> dict[str, bool]:
    request_id = getattr(request.state, "request_id", None)
    client_ip = security.resolve_client_ip(request)
    security.logout_session(principal, request_id=request_id, client_ip=client_ip)
    response.delete_cookie(key=settings.session_cookie_name, path="/")
    return {"logged_out": True}


@router.post(
    "/logout-all",
    summary="Revoke every active session for the current user and clear the session cookie",
)
def logout_all(
    request: Request,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    settings: CIFSettings = Depends(get_app_settings),
    security: SecurityService = Depends(get_security_service),
) -> dict[str, Any]:
    revoked = security.logout_all_sessions(
        principal,
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )
    response.delete_cookie(key=settings.session_cookie_name, path="/")
    return {"logged_out_all": True, "sessions_revoked": revoked}


@router.post(
    "/forgot-password",
    summary="Request a single-use expiring password reset email link (anti-enumeration generic response)",
)
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    security: SecurityService = Depends(get_security_service),
) -> dict[str, Any]:
    return security.request_password_reset(
        payload,
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )


@router.post(
    "/reset-password",
    summary="Redeem a single-use password reset token, update password, and revoke all prior sessions",
)
def reset_password(
    payload: ResetPasswordRequest,
    request: Request,
    security: SecurityService = Depends(get_security_service),
) -> dict[str, Any]:
    return security.reset_password(
        payload,
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )


@router.post(
    "/change-password",
    summary="Change the authenticated user's password and revoke other active sessions",
)
def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> dict[str, Any]:
    return security.change_password(
        principal,
        payload,
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )


@router.get(
    "/sessions",
    response_model=list[SessionSummary],
    summary="List active sessions for the authenticated user",
)
def list_sessions(
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[SessionSummary]:
    return security.list_own_sessions(principal)


@router.delete(
    "/sessions/{session_id}",
    summary="Revoke a specific active session owned by the authenticated user",
)
def revoke_session(
    session_id: str,
    request: Request,
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> dict[str, Any]:
    revoked = security.revoke_own_session(principal, session_id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "SESSION_NOT_FOUND", "message": "Session not found or already revoked."},
        )
    security.record_audit(
        request_id=getattr(request.state, "request_id", None),
        actor_id=principal.user_id,
        actor_role=principal.role.value,
        action="auth.revoke_session",
        resource_type="session",
        resource_id=session_id,
        status_code=200,
        client_ip=security.resolve_client_ip(request),
        outcome="allowed",
    )
    return {"revoked": True, "session_id": session_id}
