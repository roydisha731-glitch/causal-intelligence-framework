"""Health, liveness, and readiness endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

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


@router.get("/health/live", summary="Container liveness probe")
def liveness_probe() -> dict[str, str]:
    """Lightweight liveness probe confirming the ASGI process is responsive."""
    return {"status": "alive"}


@router.get("/health/ready", summary="Container readiness probe verifying storage accessibility")
def readiness_probe(
    settings: CIFSettings = Depends(get_app_settings),
    registry: CIFRegistry = Depends(get_registry),
) -> dict[str, Any]:
    """Verify persistent storage directories exist and are writable before accepting traffic."""
    required_dirs = {
        "raw_storage": registry.raw_storage_dir,
        "processed_storage": registry.processed_storage_dir,
        "models_storage": registry.models_storage_dir,
        "discovery_storage": registry.discovery_storage_dir,
        "decisions_storage": registry.decisions_storage_dir,
        "dataset_intelligence_storage": registry.dataset_intelligence_storage_dir,
        "pipeline_runs_storage": registry.pipeline_runs_storage_dir,
    }
    unwritable: list[str] = []
    for name, path in required_dirs.items():
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe_file = path / ".cif_readiness_probe"
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink(missing_ok=True)
        except Exception:
            unwritable.append(name)

    if unwritable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "STORAGE_NOT_READY",
                "message": "One or more persistent CIF storage directories are not writable.",
                "details": {"unwritable_directories": unwritable},
            },
        )

    return {
        "status": "ready",
        "environment": settings.environment,
        "auth_enabled": settings.auth_enabled,
        "pipeline_stages_registered": len(registry.stages),
        "datasets_hydrated": len(registry.datasets),
    }
