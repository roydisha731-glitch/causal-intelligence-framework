"""Pipeline architecture introspection and module placeholder endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import PipelineStageDescriptor

router = APIRouter(prefix="/pipeline", tags=["Pipeline Architecture"])


@router.get(
    "/stages",
    response_model=list[PipelineStageDescriptor],
    summary="List all 15 canonical CIF pipeline stages with current implementation status",
)
def list_pipeline_stages(registry: CIFRegistry = Depends(get_registry)) -> list[PipelineStageDescriptor]:
    return registry.stages


@router.get(
    "/modules",
    summary="List all 12 independent backend module interfaces and their statuses",
)
def list_backend_modules(registry: CIFRegistry = Depends(get_registry)) -> list[dict[str, Any]]:
    return [module.describe() for module in registry.modules.values()]


@router.get(
    "/modules/{module_id}",
    summary="Inspect metadata for a specific backend pipeline module",
)
def get_backend_module(
    module_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> dict[str, Any]:
    module = registry.get_module(module_id)
    return module.describe()


@router.post(
    "/modules/{module_id}/execute",
    summary="Attempt execution of a pipeline module (returns HTTP 501 for Phase 1 placeholders)",
)
def execute_backend_module(
    module_id: str,
    payload: dict[str, Any] | None = None,
    registry: CIFRegistry = Depends(get_registry),
) -> dict[str, Any]:
    module = registry.get_module(module_id)
    return module.execute(payload or {})
