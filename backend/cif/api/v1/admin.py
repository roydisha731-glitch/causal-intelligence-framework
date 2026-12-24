"""Admin-only governance endpoints for Reviewer accounts, artifact visibility publishing, audit logs, and sandbox purge."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from cif.api.v1.deps import get_admin_registry
from cif.core.registry import CIFRegistry
from cif.security import (
    AuditEventRecord,
    CreateReviewerRequest,
    CreateReviewerResponse,
    Principal,
    Role,
    SecurityService,
    UpdateUserRequest,
    UpdateVisibilityRequest,
    UserSummary,
    Visibility,
    VisibilityRecord,
    get_security_service,
    require_admin,
)

router = APIRouter(prefix="/admin", tags=["Admin Governance & Access Control"])


@router.get(
    "/users",
    response_model=list[UserSummary],
    summary="List registered Admin and Academic Reviewer accounts (credentials never returned)",
)
def list_users(
    role: Role | None = Query(default=None),
    _admin: Principal = Depends(require_admin),
    security: SecurityService = Depends(get_security_service),
) -> list[UserSummary]:
    return security.store.list_users(role=role)


@router.post(
    "/reviewers",
    response_model=CreateReviewerResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Provision a time-limited Academic Reviewer account with unified email + password credentials",
)
def create_reviewer(
    payload: CreateReviewerRequest,
    request: Request,
    admin: Principal = Depends(require_admin),
    security: SecurityService = Depends(get_security_service),
) -> CreateReviewerResponse:
    return security.create_reviewer(
        payload,
        created_by=admin.user_id or "admin",
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )


@router.patch(
    "/users/{user_id}",
    response_model=UserSummary,
    summary="Promote/demote a user between user and reviewer, adjust status/quota/expiry, or revoke active sessions",
)
def update_user(
    user_id: str,
    payload: UpdateUserRequest,
    request: Request,
    admin: Principal = Depends(require_admin),
    security: SecurityService = Depends(get_security_service),
) -> UserSummary:
    return security.update_user(
        user_id,
        payload,
        actor_id=admin.user_id or "admin",
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )


@router.get(
    "/visibility",
    response_model=list[VisibilityRecord],
    summary="List explicit artifact visibility bindings (unlisted artifacts default strictly to private)",
)
def list_visibility_bindings(
    artifact_type: str | None = Query(default=None),
    visibility: Visibility | None = Query(default=None),
    _admin: Principal = Depends(require_admin),
    security: SecurityService = Depends(get_security_service),
) -> list[VisibilityRecord]:
    return security.store.list_visibility(artifact_type=artifact_type, visibility=visibility)


@router.put(
    "/visibility/{artifact_type}/{artifact_id}",
    response_model=VisibilityRecord,
    summary="Promote or demote an artifact's visibility between private, reviewer_demo, and published_public",
)
def set_artifact_visibility(
    artifact_type: str,
    artifact_id: str,
    payload: UpdateVisibilityRequest,
    request: Request,
    admin: Principal = Depends(require_admin),
    security: SecurityService = Depends(get_security_service),
) -> VisibilityRecord:
    return security.set_visibility(
        artifact_type=artifact_type,
        artifact_id=artifact_id,
        visibility=payload.visibility,
        allow_raw_preview=payload.allow_raw_preview,
        actor_id=admin.user_id or "admin",
        notes=payload.notes,
        request_id=getattr(request.state, "request_id", None),
        client_ip=security.resolve_client_ip(request),
    )


@router.get(
    "/audit-logs",
    response_model=list[AuditEventRecord],
    summary="Retrieve paginated security and access-control audit events",
)
def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _admin: Principal = Depends(require_admin),
    security: SecurityService = Depends(get_security_service),
) -> list[AuditEventRecord]:
    return security.list_audit_events(limit=limit, offset=offset)


@router.delete(
    "/reviewer-sandboxes/{user_id}",
    summary="Purge all isolated demonstration artifacts created by a specific Reviewer",
)
def purge_reviewer_sandbox(
    user_id: str,
    request: Request,
    admin: Principal = Depends(require_admin),
    registry: CIFRegistry = Depends(get_admin_registry),
    security: SecurityService = Depends(get_security_service),
) -> dict[str, Any]:
    request_id = getattr(request.state, "request_id", None)
    client_ip = security.resolve_client_ip(request)
    try:
        validated_id = security.sandbox.validate_reviewer_id(user_id)
        removed_count = security.sandbox.purge_reviewer_sandbox(user_id=validated_id, registry=registry)
    except HTTPException as exc:
        security.record_audit(
            request_id=request_id,
            actor_id=admin.user_id or "admin",
            actor_role="admin",
            action="admin.purge_reviewer_sandbox",
            resource_type="reviewer_sandbox",
            resource_id=user_id[:64],
            status_code=exc.status_code,
            client_ip=client_ip,
            outcome="denied",
            details={"reason": "invalid_reviewer_id_or_sandbox_path"},
        )
        raise
    security.record_audit(
        request_id=request_id,
        actor_id=admin.user_id or "admin",
        actor_role="admin",
        action="admin.purge_reviewer_sandbox",
        resource_type="reviewer_sandbox",
        resource_id=validated_id,
        status_code=200,
        client_ip=client_ip,
        outcome="allowed",
        details={"removed_artifacts": removed_count},
    )
    return {"user_id": validated_id, "removed_artifacts": removed_count}
