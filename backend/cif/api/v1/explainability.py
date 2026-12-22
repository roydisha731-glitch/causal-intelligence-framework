"""Versioned FastAPI endpoints for Stage 9: Explainability Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.explainability import (
    CausalEffectExplanationRequest,
    CausalGraphExplanationRequest,
    CausalIdentificationExplanationRequest,
    CausalMediationExplanationRequest,
    CausalPathwayExplanationRequest,
    CounterfactualExplanationRequest,
    ExplainabilityMethodDescriptor,
    ExplanationDiagnosticsReport,
    ExplanationResultRecord,
    ExplanationSummary,
    ExplanationValidationReport,
    ExplanationValidationRequest,
    InterventionExplanationRequest,
    PredictiveComparisonReport,
    PredictiveComparisonRequest,
    PredictiveGlobalExplanationRequest,
    PredictiveLocalExplanationRequest,
)

router = APIRouter(prefix="/explainability", tags=["Explainability Engine (Stage 9)"])


def _dataset_schema_hash(registry: CIFRegistry, dataset_id: str | None) -> str | None:
    if not dataset_id:
        return None
    try:
        meta = registry.get_dataset_metadata(dataset_id)
        return (
            meta.provenance.extra_metadata.get("sha256_checksum")
            or meta.provenance.config_hash
            if meta.provenance
            else None
        )
    except Exception:
        return None


@router.get(
    "/methods",
    response_model=list[ExplainabilityMethodDescriptor],
    summary="List registered predictive (associational) and causal/structural explanation methods",
)
def list_explainability_methods(
    registry: CIFRegistry = Depends(get_registry),
) -> list[ExplainabilityMethodDescriptor]:
    return registry.explainability_service.list_methods()


@router.post(
    "/validate",
    response_model=ExplanationValidationReport,
    summary="Validate explanation eligibility, model-method compatibility, and causal graph/SCM constraints",
)
def validate_explanation(
    request: ExplanationValidationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationValidationReport:
    return registry.explainability_service.validate_request(
        request,
        predictive_service=registry.predictive_service,
        discovery_service=registry.causal_discovery_service,
        identification_service=registry.causal_identification_service,
        estimation_service=registry.causal_estimation_service,
        counterfactual_service=registry.counterfactual_service,
    )


@router.post(
    "/predictive/global",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Generate global associational feature attributions for a trained Stage 3 predictive model",
)
def explain_predictive_global(
    request: PredictiveGlobalExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    model_meta = registry.predictive_service.get_model(request.model_id)
    df, _, _ = registry.get_dataframe(model_meta.dataset_id, model_meta.dataset_version)
    return registry.explainability_service.explain_predictive_global(
        request,
        predictive_service=registry.predictive_service,
        df=df,
        dataset_schema_hash=_dataset_schema_hash(registry, model_meta.dataset_id),
    )


@router.post(
    "/predictive/local",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Generate local associational prediction explanation for a single instance",
)
def explain_predictive_local(
    request: PredictiveLocalExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    model_meta = registry.predictive_service.get_model(request.model_id)
    df, _, _ = registry.get_dataframe(model_meta.dataset_id, model_meta.dataset_version)
    return registry.explainability_service.explain_predictive_local(
        request,
        predictive_service=registry.predictive_service,
        df=df,
        dataset_schema_hash=_dataset_schema_hash(registry, model_meta.dataset_id),
    )


@router.post(
    "/predictive/compare",
    response_model=PredictiveComparisonReport,
    summary="Compare feature rankings across two or more stored predictive attribution explanations",
)
def compare_predictive_explanations(
    request: PredictiveComparisonRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> PredictiveComparisonReport:
    return registry.explainability_service.compare_predictive_explanations(request)


@router.post(
    "/causal/graph",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Explain parents/children, ancestors/descendants, directed/confounding pathways, and CPDAG ambiguities",
)
def explain_causal_graph(
    request: CausalGraphExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    graph = registry.causal_discovery_service.get_graph(request.graph_id)
    return registry.explainability_service.explain_causal_graph(
        request,
        discovery_service=registry.causal_discovery_service,
        dataset_schema_hash=_dataset_schema_hash(registry, graph.dataset_id),
    )


@router.post(
    "/causal/identification",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Explain why a Stage 6 causal query is or is not identifiable and the role of adjustment sets",
)
def explain_causal_identification(
    request: CausalIdentificationExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.explain_causal_identification(
        request,
        identification_service=registry.causal_identification_service,
    )


@router.post(
    "/causal/effect",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Explain a Stage 7 causal effect estimation artifact without recomputing estimators",
)
def explain_causal_effect(
    request: CausalEffectExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.explain_causal_effect(
        request,
        estimation_service=registry.causal_estimation_service,
    )


@router.post(
    "/causal/pathways",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Decompose direct and indirect pathway contributions from a fitted Stage 8 Linear ANM SCM",
)
def explain_causal_pathways(
    request: CausalPathwayExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.explain_causal_pathways(
        request,
        counterfactual_service=registry.counterfactual_service,
    )


@router.post(
    "/causal/mediation",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Explain direct vs. mediator-specific indirect effects with sequential ignorability safeguards",
)
def explain_causal_mediation(
    request: CausalMediationExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.explain_causal_mediation(
        request,
        counterfactual_service=registry.counterfactual_service,
        identification_service=registry.causal_identification_service,
    )


@router.post(
    "/intervention",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Explain a Stage 8 do-operator population intervention mechanism and severed incoming edges",
)
def explain_intervention(
    request: InterventionExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.explain_intervention(
        request,
        counterfactual_service=registry.counterfactual_service,
    )


@router.post(
    "/counterfactual",
    response_model=ExplanationResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Explain a Stage 8 individual Abduction-Action-Prediction counterfactual with optional exogenous redaction",
)
def explain_counterfactual(
    request: CounterfactualExplanationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.explain_counterfactual(
        request,
        counterfactual_service=registry.counterfactual_service,
    )


@router.get(
    "/results",
    response_model=list[ExplanationSummary],
    summary="List stored immutable Stage 9 explanation artifacts",
)
def list_explanation_results(
    explanation_type: str | None = Query(default=None),
    dataset_id: str | None = Query(default=None),
    registry: CIFRegistry = Depends(get_registry),
) -> list[ExplanationSummary]:
    return registry.explainability_service.list_results(
        explanation_type=explanation_type,
        dataset_id=dataset_id,
    )


@router.get(
    "/results/{explanation_id}",
    response_model=ExplanationResultRecord,
    summary="Retrieve a stored Stage 9 explanation artifact by ID",
)
def get_explanation_result(
    explanation_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationResultRecord:
    return registry.explainability_service.get_result(explanation_id)


@router.get(
    "/results/{explanation_id}/diagnostics",
    response_model=ExplanationDiagnosticsReport,
    summary="Retrieve explanation diagnostics (collinearity, additivity error, unresolved edges, assumption gaps)",
)
def get_explanation_diagnostics(
    explanation_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> ExplanationDiagnosticsReport:
    return registry.explainability_service.get_diagnostics(explanation_id)
