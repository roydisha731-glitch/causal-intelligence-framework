"""Reproducible experiment configuration registry endpoints (Phase 1 — no fabricated execution metrics)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry
from cif.core.exceptions import ResourceNotFoundError
from cif.core.registry import CIFRegistry
from cif.schemas.pipeline import ExperimentCreateRequest, ExperimentRecord, ExperimentStatus

router = APIRouter(prefix="/experiments", tags=["Experiment Management"])


@router.get(
    "",
    response_model=list[ExperimentRecord],
    summary="List registered experiment configurations",
)
def list_experiments(registry: CIFRegistry = Depends(get_registry)) -> list[ExperimentRecord]:
    return list(registry.experiments.values())


@router.post(
    "",
    response_model=ExperimentRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Register a reproducible experiment configuration without executing Phase 2+ algorithms",
)
def register_experiment(
    payload: ExperimentCreateRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExperimentRecord:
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
    registry.experiments[experiment_id] = record
    return record


@router.get(
    "/{experiment_id}",
    response_model=ExperimentRecord,
    summary="Fetch a registered experiment configuration by ID",
)
def get_experiment(
    experiment_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> ExperimentRecord:
    record = registry.experiments.get(experiment_id)
    if record is None:
        raise ResourceNotFoundError("Experiment", experiment_id)
    return record
