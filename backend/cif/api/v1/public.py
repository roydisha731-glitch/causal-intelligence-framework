"""Public Showcase read-only endpoint serving strictly published_public CIF artifacts."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from cif.api.v1.deps import get_admin_registry
from cif.core.registry import CIFRegistry
from cif.security import (
    Principal,
    PublicShowcaseResponse,
    SecurityService,
    Visibility,
    get_current_principal,
    get_security_service,
)

router = APIRouter(prefix="/public", tags=["Public Showcase"])


@router.get(
    "/showcase",
    response_model=PublicShowcaseResponse,
    summary="Return curated read-only catalog of explicitly published CIF datasets, graphs, estimates, and decisions",
)
def get_public_showcase(
    principal: Principal = Depends(get_current_principal),
    registry: CIFRegistry = Depends(get_admin_registry),
    security: SecurityService = Depends(get_security_service),
) -> PublicShowcaseResponse:
    def _is_published(artifact_type: str, artifact_id: str) -> bool:
        return security.get_visibility(artifact_type, artifact_id).visibility == Visibility.PUBLISHED_PUBLIC

    published_datasets = [
        {
            "dataset_id": ds.dataset_id,
            "name": ds.name,
            "description": ds.description,
            "domain_type": ds.domain.domain_type.value,
            "record_count": ds.record_count,
            "feature_count": ds.feature_count,
            "allow_raw_preview": security.get_visibility("dataset", ds.dataset_id).allow_raw_preview,
        }
        for ds in registry.datasets.values()
        if _is_published("dataset", ds.dataset_id)
    ]

    published_graphs = [
        res.model_dump(mode="json")
        for res in registry.causal_discovery_service.list_results()
        if _is_published("discovery_result", res.result_id)
        or (res.graph_id and _is_published("causal_graph", res.graph_id))
    ]

    published_identifications = [
        res.model_dump(mode="json")
        for res in registry.causal_identification_service.list_results()
        if _is_published("identification", res.identification_id)
    ]

    published_estimates = [
        res.model_dump(mode="json")
        for res in registry.causal_estimation_service.list_results()
        if _is_published("estimation", res.estimation_id)
    ]

    published_decisions = [
        res.model_dump(mode="json")
        for res in registry.decision_service.list_results()
        if _is_published("decision", res.decision_id)
    ]

    published_recommendations = [
        res.model_dump(mode="json")
        for res in registry.recommendation_service.list_results()
        if _is_published("recommendation", res.recommendation_id)
    ]

    published_experiments = [
        exp.model_dump(mode="json")
        for exp in registry.experiments.values()
        if _is_published("experiment", exp.experiment_id)
    ]

    return PublicShowcaseResponse(
        role=principal.role,
        published_datasets=published_datasets,
        published_graphs=published_graphs,
        published_identifications=published_identifications,
        published_estimates=published_estimates,
        published_decisions=published_decisions,
        published_recommendations=published_recommendations,
        published_experiments=published_experiments,
    )
