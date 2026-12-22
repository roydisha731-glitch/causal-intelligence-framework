"""Health and runtime system status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from cif.api.v1.deps import get_app_settings, get_registry
from cif.core.config import CIFSettings
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import HealthResponse

router = APIRouter(tags=["System & Health"])


@router.get("/health", response_model=HealthResponse, summary="Backend service health and readiness check")
def health_check(
    settings: CIFSettings = Depends(get_app_settings),
    registry: CIFRegistry = Depends(get_registry),
) -> HealthResponse:
    """Return live backend health, version, registered stages/modules, and honest implementation counts."""
    return HealthResponse(
        status="ok",
        service=settings.service_name,
        version=settings.version,
        api_version=settings.api_version,
        environment=settings.environment,
        pipeline_stages_registered=len(registry.stages),
        pipeline_stages_implemented_count=registry.implemented_stages_count(),
        backend_modules_registered=len(registry.modules),
        domains_registered=registry.domains.registered_domains(),
        algorithms_implemented_count=registry.implemented_algorithms_count(),
        implemented_algorithms_by_stage=registry.implemented_algorithms_breakdown(),
    )
