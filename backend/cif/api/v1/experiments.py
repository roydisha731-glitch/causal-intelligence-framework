"""Reproducible experiment configuration registry endpoints (Phase 1 — no fabricated execution metrics)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry, get_workspace_pool
from cif.core.exceptions import ResourceNotFoundError
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import ExperimentCreateRequest, ExperimentRecord, ExperimentStatus
from cif.security import Principal, SecurityService, WorkspaceRegistryPool, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items

router = APIRouter(prefix="/experiments", tags=["Experiment Management"])


@router.get(
    "",
    response_model=list[ExperimentRecord],
    summary="List registered experiment configurations",
)
def list_experiments(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[ExperimentRecord]:
    return filter_visible_items(
        principal,
        security,
        "experiment",
        registry.experiments.values(),
        lambda exp: exp.experiment_id,
    )


@router.post(
    "",
    response_model=ExperimentRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Register a reproducible experiment configuration without executing Phase 2+ algorithms",
)
def register_experiment(
    payload: ExperimentCreateRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> ExperimentRecord:
    if principal.is_user and principal.user_id:
        workspace_pool.check_storage_quota(principal.user_id)
    experiment_id = f"exp-{uuid.uuid4().hex[:8]}"
    record = ExperimentRecord(
        experiment_id=experiment_id,
        name=payload.name,
        domain=payload.domain,
        dataset_id=payload.dataset_id,
        status=ExperimentStatus.NOT_EXECUTED,
        config_path=payload.config_path,
        random_seed=payload.random_seed,
        missing_data_policy=payload.missing_data_policy,
        hypothesis=payload.hypothesis,
        notes=payload.notes,
        results_available=False,
    )
    registry.register_experiment(record)
    if principal.is_user and principal.user_id:
        workspace_pool.measure_storage_bytes(principal.user_id)
    return record


@router.get(
    "/{experiment_id}",
    response_model=ExperimentRecord,
    summary="Fetch a registered experiment configuration by ID",
)
def get_experiment(
    experiment_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ExperimentRecord:
    security.assert_can_read(principal, "experiment", experiment_id)
    record = registry.experiments.get(experiment_id)
    if record is None:
        raise ResourceNotFoundError("Experiment", experiment_id)
    return record
