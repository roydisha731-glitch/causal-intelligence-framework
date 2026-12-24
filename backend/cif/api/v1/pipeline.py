"""6-Stage Operational Pipeline Architecture, Workspace Mapping, and Dependency-Aware Execution API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import (
    DatasetPipelineStatus,
    PipelineExecutionRun,
    PipelineStageDescriptor,
    StageExecutionRequest,
    WorkspaceExecutionRequest,
    WorkspaceStageMapping,
)
from cif.security import Principal, SecurityService, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, guard_demo_execution, register_if_reviewer_sandbox

router = APIRouter(prefix="/pipeline", tags=["Pipeline Architecture"])


@router.get(
    "/stages",
    response_model=list[PipelineStageDescriptor],
    summary="List all 6 core operational CIF pipeline stages (with legacy 15-stage traceability)",
)
def list_pipeline_stages(registry: CIFRegistry = Depends(get_registry)) -> list[PipelineStageDescriptor]:
    return registry.stages


@router.get(
    "/workspaces",
    response_model=list[WorkspaceStageMapping],
    summary="List all 8 CIF capability workspaces mapped to their required 6-stage operational dependencies",
)
def list_workspace_stage_mappings(
    registry: CIFRegistry = Depends(get_registry),
) -> list[WorkspaceStageMapping]:
    return registry.pipeline_orchestrator.list_workspace_mappings()


@router.get(
    "/status/{dataset_id}",
    response_model=DatasetPipelineStatus,
    summary="Inspect live 6-stage dependency status, artifact reuse eligibility, invalidations, and refusal gates for a dataset",
)
def get_dataset_pipeline_status(
    dataset_id: str,
    version: str = Query(default="raw", description="'raw' or a processed_dataset_id."),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DatasetPipelineStatus:
    security.assert_can_read(principal, "dataset", dataset_id)
    return registry.pipeline_orchestrator.inspect_dataset_pipeline_status(
        dataset_id=dataset_id,
        registry=registry,
        dataset_version=version,
    )


@router.post(
    "/execute/stage/{stage_number}",
    response_model=PipelineExecutionRun,
    summary="Execute a single operational stage (1–6) with dependency resolution, artifact reuse, and scientific refusal guards",
)
def execute_pipeline_stage(
    stage_number: int,
    request: StageExecutionRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> PipelineExecutionRun:
    with guard_demo_execution(principal, security, refs=[("dataset", request.dataset_id)]):
        try:
            run = registry.pipeline_orchestrator.execute_stage(
                stage_number=stage_number,
                request=request,
                registry=registry,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "INVALID_PIPELINE_STAGE", "message": str(exc)},
            ) from exc
        register_if_reviewer_sandbox(principal, security, "pipeline_run", run.run_id, registry=registry)
        return run


@router.post(
    "/execute/workspace/{workspace_id}",
    response_model=PipelineExecutionRun,
    summary="Execute ONLY the operational stages required by a CIF capability workspace, reusing valid upstream artifacts",
)
def execute_workspace_pipeline(
    workspace_id: str,
    request: WorkspaceExecutionRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> PipelineExecutionRun:
    with guard_demo_execution(principal, security, refs=[("dataset", request.dataset_id)]):
        try:
            run = registry.pipeline_orchestrator.execute_workspace(
                workspace_id=workspace_id,
                request=request,
                registry=registry,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "UNKNOWN_WORKSPACE_ID", "message": str(exc)},
            ) from exc
        register_if_reviewer_sandbox(principal, security, "pipeline_run", run.run_id, registry=registry)
        return run


@router.get(
    "/runs",
    response_model=list[PipelineExecutionRun],
    summary="List persisted dependency-aware 6-stage pipeline execution audit records",
)
def list_pipeline_runs(
    dataset_id: str | None = Query(default=None),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[PipelineExecutionRun]:
    if dataset_id is not None:
        security.assert_can_read(principal, "dataset", dataset_id)
    runs = registry.pipeline_orchestrator.list_runs(dataset_id=dataset_id)
    return filter_visible_items(principal, security, "pipeline_run", runs, lambda r: r.run_id)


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
    summary="Execute or inspect a backend pipeline module interface",
)
def execute_backend_module(
    module_id: str,
    payload: dict[str, Any] | None = None,
    registry: CIFRegistry = Depends(get_registry),
) -> dict[str, Any]:
    module = registry.get_module(module_id)
    return module.execute(payload or {})
