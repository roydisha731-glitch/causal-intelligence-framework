"""FastAPI dependency helpers for accessing CIFSettings and CIFRegistry."""

from __future__ import annotations

from fastapi import Request

from cif.core.config import CIFSettings
from cif.core.registry import CIFRegistry


def get_app_settings(request: Request) -> CIFSettings:
    return request.app.state.settings


def get_registry(request: Request) -> CIFRegistry:
    return request.app.state.registry
