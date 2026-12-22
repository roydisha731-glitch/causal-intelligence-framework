"""Versioned FastAPI endpoints for Stage 14: Explainable Decision Recommendations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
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
) -> RecommendationValidationReport:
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
) -> RecommendationResultRecord:
    return registry.recommendation_service.generate(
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


@router.get(
    "/results",
    response_model=list[RecommendationSummary],
    summary="List stored immutable Stage 14 recommendation summaries with Stage 15 outdated overlay flags",
)
def list_recommendations(
    registry: CIFRegistry = Depends(get_registry),
) -> list[RecommendationSummary]:
    return registry.recommendation_service.list_results(
        outdated_ids=registry.monitoring_service.outdated_recommendation_ids()
    )


@router.get(
    "/results/{recommendation_id}",
    response_model=RecommendationResultRecord,
    summary="Retrieve a stored immutable Stage 14 recommendation artifact by ID",
)
def get_recommendation_result(
    recommendation_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> RecommendationResultRecord:
    return registry.recommendation_service.get_result(recommendation_id)


@router.get(
    "/results/{recommendation_id}/explanation",
    response_model=RecommendationExplanation,
    summary="Retrieve the structured 10-point causal, uncertainty, and trade-off explanation for a recommendation",
)
def get_recommendation_explanation(
    recommendation_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> RecommendationExplanation:
    return registry.recommendation_service.get_explanation(recommendation_id)
