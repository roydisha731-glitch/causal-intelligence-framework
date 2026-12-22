"""Versioned FastAPI endpoints for Stage 7: Causal Effect Estimation Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.causal_estimation import (
    EstimationComparisonReport,
    EstimationComparisonRequest,
    EstimationConfig,
    EstimationDiagnosticsReport,
    EstimationResultRecord,
    EstimationValidationReport,
    EstimatorDescriptor,
)

router = APIRouter(prefix="/causal-estimation", tags=["Causal Effect Estimation (Stage 7)"])


@router.get(
    "/estimators",
    response_model=list[EstimatorDescriptor],
    summary="List registered baseline causal effect estimators, assumptions, and limitations",
)
def list_effect_estimators(
    registry: CIFRegistry = Depends(get_registry),
) -> list[EstimatorDescriptor]:
    return registry.causal_estimation_service.list_estimators()


@router.post(
    "/validate",
    response_model=EstimationValidationReport,
    summary="Validate causal effect estimation configuration against Stage 6 identification and dataset",
)
def validate_estimation_config(
    config: EstimationConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> EstimationValidationReport:
    identification = registry.causal_identification_service.get_result(config.identification_id)
    dataset_meta = registry.get_dataset_metadata(identification.dataset_id)
    df, _, _ = registry.get_dataframe(identification.dataset_id, identification.dataset_version)
    graph_rec = registry.causal_discovery_service.result_manager.graphs_by_id.get(identification.graph_id)
    registered_graph = (
        graph_rec.candidate_graph if graph_rec is not None else identification.query.inline_graph
    )
    return registry.causal_estimation_service.validate_config(
        config,
        identification,
        df,
        graph=registered_graph,
        dataset_meta=dataset_meta,
        domain_registry=registry.domains,
    )


@router.post(
    "/run",
    response_model=EstimationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute causal effect estimation strictly conditioned on a verified Stage 6 identification",
)
def run_causal_estimation(
    config: EstimationConfig,
    registry: CIFRegistry = Depends(get_registry),
) -> EstimationResultRecord:
    identification = registry.causal_identification_service.get_result(config.identification_id)
    dataset_meta = registry.get_dataset_metadata(identification.dataset_id)
    df, _, _ = registry.get_dataframe(identification.dataset_id, identification.dataset_version)
    graph_rec = registry.causal_discovery_service.result_manager.graphs_by_id.get(identification.graph_id)
    registered_graph = (
        graph_rec.candidate_graph if graph_rec is not None else identification.query.inline_graph
    )
    schema_hash = (
        dataset_meta.provenance.extra_metadata.get("sha256_checksum")
        or dataset_meta.provenance.config_hash
        if dataset_meta.provenance
        else None
    )
    return registry.causal_estimation_service.run_estimation(
        config,
        identification,
        df,
        schema_hash=schema_hash,
        graph=registered_graph,
        dataset_meta=dataset_meta,
        domain_registry=registry.domains,
    )


@router.get(
    "/results",
    response_model=list[EstimationResultRecord],
    summary="List all persisted Stage 7 causal effect estimation results",
)
def list_estimation_results(
    registry: CIFRegistry = Depends(get_registry),
) -> list[EstimationResultRecord]:
    return registry.causal_estimation_service.list_results()


@router.get(
    "/results/{estimation_id}",
    response_model=EstimationResultRecord,
    summary="Retrieve a specific Stage 7 causal effect estimation result by ID",
)
def get_estimation_result(
    estimation_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> EstimationResultRecord:
    return registry.causal_estimation_service.get_result(estimation_id)


@router.get(
    "/results/{estimation_id}/diagnostics",
    response_model=EstimationDiagnosticsReport,
    summary="Retrieve covariate balance, propensity overlap, and weight diagnostics for an estimation result",
)
def get_estimation_diagnostics(
    estimation_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> EstimationDiagnosticsReport:
    return registry.causal_estimation_service.get_diagnostics(estimation_id)


@router.post(
    "/compare",
    response_model=EstimationComparisonReport,
    summary="Compare two or more Stage 7 causal effect estimation results for specification sensitivity",
)
def compare_estimation_results(
    payload: EstimationComparisonRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EstimationComparisonReport:
    return registry.causal_estimation_service.compare_results(payload.estimation_ids)
