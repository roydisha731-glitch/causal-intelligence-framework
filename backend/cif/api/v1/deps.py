"""FastAPI dependency helpers for accessing CIFSettings, isolated per-user CIFRegistry, and WorkspaceRegistryPool."""

from __future__ import annotations

from fastapi import Request

from cif.core.config import CIFSettings
from cif.core.registry import CIFRegistry
from cif.security.models import Role
from cif.security.workspace_pool import WorkspaceRegistryPool


def get_app_settings(request: Request) -> CIFSettings:
    return request.app.state.settings


def get_admin_registry(request: Request) -> CIFRegistry:
    """Return the primary Admin / Published / Reviewer-Demo CIFRegistry."""
    return request.app.state.registry


def get_workspace_pool(request: Request) -> WorkspaceRegistryPool:
    return request.app.state.workspace_pool


def get_registry(request: Request) -> CIFRegistry:
    """Return the caller's workspace-isolated CIFRegistry.

    - Registered Users (Role.USER) receive their physically isolated per-user CIFRegistry.
    - Admins, Reviewers, and Public Viewers receive the primary Admin/Published registry
      (with strict visibility filtering and Reviewer sandbox isolation enforced downstream).
    """
    principal = getattr(request.state, "principal", None)
    if principal is not None and principal.role == Role.USER and principal.user_id:
        pool: WorkspaceRegistryPool = request.app.state.workspace_pool
        return pool.get_user_registry(principal.user_id)
    return request.app.state.registry
