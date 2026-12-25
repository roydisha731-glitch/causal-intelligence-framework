"""Health, liveness, and readiness endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from cif.api.v1.deps import get_app_settings, get_registry
from cif.core.config import CIFSettings
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import HealthResponse
from cif.security import Principal, get_current_principal
from cif.security.email import create_email_provider
from cif.security.pii import active_pii_cipher_name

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


@router.head("/health/live", include_in_schema=False)
def liveness_probe_head() -> dict[str, str]:
    return {"status": "alive"}


def build_readiness_response(
    *,
    settings: CIFSettings,
    registry: CIFRegistry,
    principal: Principal | None = None,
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
        "security_storage": settings.security_db_path.parent,
        "user_workspaces_storage": settings.user_workspaces_dir,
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

    is_prod = settings.environment.strip().lower() == "production"
    is_admin = bool(principal.is_admin) if principal is not None else False
    expose_internal_diagnostics = (not is_prod) or (settings.resolved_auth_mode != "rbac") or is_admin

    if unwritable:
        err_detail: dict[str, Any] = {
            "error_code": "STORAGE_NOT_READY",
            "message": "Persistent CIF storage is temporarily unavailable.",
        }
        if expose_internal_diagnostics:
            err_detail["details"] = {"unwritable_directories": unwritable}
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=err_detail,
        )

    email_provider = create_email_provider(settings)
    email_ready = bool(getattr(email_provider, "is_configured", email_provider.provider_name != "unconfigured"))
    pii_key_ready = bool(settings.pii_encryption_key) or not is_prod
    otp_pepper_ready = bool(settings.otp_pepper) or not is_prod
    # Registration requires public registration enabled and PII encryption key; email is required only for recovery links.
    registration_ready = bool(settings.public_registration_enabled) and pii_key_ready
    password_recovery_email_ready = email_ready and otp_pepper_ready

    multiuser_readiness: dict[str, Any] = {
        "registration_ready": registration_ready,
        "password_recovery_email_ready": password_recovery_email_ready,
    }
    if expose_internal_diagnostics:
        multiuser_readiness.update(
            {
                "email_provider": email_provider.provider_name,
                "email_configured": email_ready,
                "email_config_issue": getattr(email_provider, "configuration_issue", None),
                "pii_encryption_key_configured": bool(settings.pii_encryption_key),
                "pii_cipher": active_pii_cipher_name(),
                "otp_pepper_configured": bool(settings.otp_pepper),
            }
        )

    payload: dict[str, Any] = {
        "status": "ready",
        "pipeline_stages_registered": len(registry.stages),
        "multiuser_readiness": multiuser_readiness,
    }
    if expose_internal_diagnostics:
        payload["environment"] = settings.environment
        payload["auth_enabled"] = settings.auth_enabled
        payload["auth_mode"] = settings.resolved_auth_mode
    if settings.resolved_auth_mode != "rbac" or is_admin:
        payload["datasets_hydrated"] = len(registry.datasets)
    return payload


@router.get("/health/ready", summary="Container readiness probe verifying storage accessibility")
def readiness_probe(
    settings: CIFSettings = Depends(get_app_settings),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
) -> dict[str, Any]:
    return build_readiness_response(settings=settings, registry=registry, principal=principal)


@router.head("/health/ready", include_in_schema=False)
def readiness_probe_head(
    settings: CIFSettings = Depends(get_app_settings),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
) -> dict[str, Any]:
    return build_readiness_response(settings=settings, registry=registry, principal=principal)
