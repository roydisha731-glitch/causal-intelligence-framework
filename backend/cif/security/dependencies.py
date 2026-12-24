"""FastAPI dependency helpers for accessing Principal and SecurityService inside route handlers."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status

from cif.security.models import Principal, Role
from cif.security.service import SecurityService


def get_security_service(request: Request) -> SecurityService:
    return request.app.state.security


def get_current_principal(request: Request) -> Principal:
    principal = getattr(request.state, "principal", None)
    if principal is not None:
        return principal
    security: SecurityService = request.app.state.security
    resolved = security.resolve_principal(request)
    request.state.principal = resolved
    return resolved


def require_roles(*allowed: Role) -> Callable[..., Principal]:
    allowed_set = frozenset(allowed)

    def _checker(principal: Principal = Depends(get_current_principal)) -> Principal:
        if principal.role not in allowed_set:
            if not principal.authenticated:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail={
                        "error_code": "AUTHENTICATION_REQUIRED",
                        "message": "Authentication is required to access this CIF endpoint.",
                    },
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error_code": "INSUFFICIENT_PERMISSIONS",
                    "message": f"Role '{principal.role.value}' is not permitted to perform this action.",
                },
            )
        return principal

    return _checker


require_admin = require_roles(Role.ADMIN)
require_reviewer_or_admin = require_roles(Role.REVIEWER, Role.ADMIN)
