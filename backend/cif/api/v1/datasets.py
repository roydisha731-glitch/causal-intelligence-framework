"""Dataset metadata registration and contract validation endpoints (Phase 1)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.core.exceptions import ResourceNotFoundError
from cif.core.registry import CIFRegistry
from cif.schemas.dataset import DatasetMetadata

router = APIRouter(prefix="/datasets", tags=["Dataset Management"])


@router.get(
    "",
    response_model=list[DatasetMetadata],
    summary="List registered dataset metadata schemas (empty by default in Phase 1)",
)
def list_datasets(registry: CIFRegistry = Depends(get_registry)) -> list[DatasetMetadata]:
    return list(registry.datasets.values())


@router.get(
    "/{dataset_id}",
    response_model=DatasetMetadata,
    summary="Fetch a registered dataset metadata contract by ID",
)
def get_dataset(
    dataset_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> DatasetMetadata:
    dataset = registry.datasets.get(dataset_id)
    if dataset is None:
        raise ResourceNotFoundError("Dataset", dataset_id)
    return dataset


@router.post(
    "/validate",
    status_code=status.HTTP_200_OK,
    summary="Validate a DatasetMetadata contract against core schemas and domain adapter rules",
)
def validate_dataset_contract(
    dataset: DatasetMetadata,
    register: bool = Query(
        default=False,
        description="If true and validation passes with zero domain issues, register metadata in Phase 1 session store.",
    ),
    registry: CIFRegistry = Depends(get_registry),
) -> dict[str, Any]:
    domain_issues: list[str] = []
    if dataset.domain.domain_type.value in registry.domains.registered_domains():
        adapter = registry.domains.get(dataset.domain.domain_type)
        domain_issues = adapter.validate_dataset_metadata(dataset)

    valid = len(domain_issues) == 0
    registered = False
    if register and valid:
        registry.datasets[dataset.dataset_id] = dataset
        registered = True

    return {
        "valid": valid,
        "registered": registered,
        "dataset_id": dataset.dataset_id,
        "feature_count": dataset.feature_count,
        "missing_data_policy": dataset.missing_data_policy.value,
        "domain_issues": domain_issues,
    }
