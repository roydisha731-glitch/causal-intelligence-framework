"""Versioned FastAPI endpoints for Stage 14: Explainable Decision Recommendations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, guard_demo_execution, register_if_reviewer_sandbox
from cif.schemas.recommendations import (
    RecommendationExplanation,
    RecommendationGenerateRequest,
    RecommendationResultRecord,
    RecommendationSummary,
    RecommendationValidateRequest,
    RecommendationValidationReport,
)

router = APIRouter(prefix="/recommendations", tags=["Explainable Recommendations (Stage 14)"])


@router.post(
    "/validate",
    response_model=RecommendationValidationReport,
    summary="Check whether Stage 12 decision and Stage 13 abstention artifacts permit recommendation generation",
)
def validate_recommendation_eligibility(
    request: RecommendationValidateRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> RecommendationValidationReport:
    if getattr(request, "decision_id", None):
        security.assert_can_read(principal, "decision", request.decision_id)
    if getattr(request, "abstention_id", None):
        security.assert_can_read(principal, "abstention", request.abstention_id)
    return registry.recommendation_service.validate(
        request,
        decision_service=registry.decision_service,
        abstention_service=registry.abstention_service,
    )


@router.post(
    "/generate",
    response_model=RecommendationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Generate an evidence-linked Stage 14 recommendation (strictly refused HTTP 422 if Stage 13 abstained)",
)
def generate_recommendation(
    request: RecommendationGenerateRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> RecommendationResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("decision", getattr(request, "decision_id", None)),
        ("abstention", getattr(request, "abstention_id", None)),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        rec = registry.recommendation_service.generate(
            request,
            decision_service=registry.decision_service,
            abstention_service=registry.abstention_service,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
            counterfactual_service=registry.counterfactual_service,
            explainability_service=registry.explainability_service,
            reliability_service=registry.reliability_service,
            evidence_service=registry.evidence_service,
        )
        register_if_reviewer_sandbox(principal, security, "recommendation", rec.recommendation_id, registry=registry)
        return rec


@router.get(
    "/results",
    response_model=list[RecommendationSummary],
    summary="List stored immutable Stage 14 recommendation summaries with Stage 15 outdated overlay flags",
)
def list_recommendations(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[RecommendationSummary]:
    items = registry.recommendation_service.list_results(
        outdated_ids=registry.monitoring_service.outdated_recommendation_ids()
    )
    return filter_visible_items(principal, security, "recommendation", items, lambda r: r.recommendation_id)


@router.get(
    "/results/{recommendation_id}",
    response_model=RecommendationResultRecord,
    summary="Retrieve a stored immutable Stage 14 recommendation artifact by ID",
)
def get_recommendation_result(
    recommendation_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> RecommendationResultRecord:
    security.assert_can_read(principal, "recommendation", recommendation_id)
    return registry.recommendation_service.get_result(recommendation_id)


@router.get(
    "/results/{recommendation_id}/explanation",
    response_model=RecommendationExplanation,
    summary="Retrieve the structured 10-point causal, uncertainty, and trade-off explanation for a recommendation",
)
def get_recommendation_explanation(
    recommendation_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> RecommendationExplanation:
    security.assert_can_read(principal, "recommendation", recommendation_id)
    return registry.recommendation_service.get_explanation(recommendation_id)
