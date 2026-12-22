"""Versioned FastAPI endpoints for Stage 11: Evidence and Robustness Check Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.schemas.evidence import (
    AlternativeAdjustmentRequest,
    BootstrapStabilityRequest,
    EstimatorRobustnessRequest,
    EValueRequest,
    EvidenceDiagnosticsReport,
    EvidenceMethodDescriptor,
    EvidenceResultRecord,
    EvidenceSummary,
    EvidenceValidationReport,
    EvidenceValidationRequest,
    GraphRobustnessRequest,
    IntegratedEvidenceRequest,
    PlaceboOutcomeRequest,
    PlaceboTreatmentRequest,
    RandomCommonCauseRequest,
    RosenbaumBoundsRequest,
    SpecificationRobustnessRequest,
    SubsampleStabilityRequest,
    UnmeasuredConfoundingRequest,
)

router = APIRouter(prefix="/evidence", tags=["Evidence & Robustness Check (Stage 11)"])


def _load_df(registry: CIFRegistry, dataset_id: str, version_id: str = "raw"):
    df, _, _ = registry.get_dataframe(dataset_id, version_id)
    return df


@router.get(
    "/methods",
    response_model=list[EvidenceMethodDescriptor],
    summary="List registered Stage 11 refutation, sensitivity, E-value, Rosenbaum, and robustness methods",
)
def list_evidence_methods(
    registry: CIFRegistry = Depends(get_registry),
) -> list[EvidenceMethodDescriptor]:
    return registry.evidence_service.list_methods()


@router.post(
    "/validate",
    response_model=EvidenceValidationReport,
    summary="Validate artifacts, negative-control roles, and eligibility before running Stage 11 checks",
)
def validate_evidence_request(
    request: EvidenceValidationRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceValidationReport:
    return registry.evidence_service.validate_request(
        request,
        discovery_service=registry.causal_discovery_service,
        identification_service=registry.causal_identification_service,
        estimation_service=registry.causal_estimation_service,
        reliability_service=registry.reliability_service,
        dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
    )


@router.post(
    "/refutation/random-common-cause",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test A: introduce reproducible synthetic random common cause covariate",
)
def run_random_common_cause(
    request: RandomCommonCauseRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_random_common_cause(
        request,
        estimation_service=registry.causal_estimation_service,
        df=df,
    )


@router.post(
    "/refutation/placebo-treatment",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test B: replace treatment with type-preserving randomized placebo",
)
def run_placebo_treatment(
    request: PlaceboTreatmentRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_placebo_treatment(
        request,
        estimation_service=registry.causal_estimation_service,
        df=df,
    )


@router.post(
    "/refutation/placebo-outcome",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test C: validated negative-control (placebo outcome) refutation check",
)
def run_placebo_outcome(
    request: PlaceboOutcomeRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_placebo_outcome(
        request,
        estimation_service=registry.causal_estimation_service,
        df=df,
    )


@router.post(
    "/refutation/subsample",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test D: reproducible subsample stability check (not independent replication)",
)
def run_subsample_stability(
    request: SubsampleStabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_subsample_stability(
        request,
        estimation_service=registry.causal_estimation_service,
        df=df,
    )


@router.post(
    "/refutation/bootstrap",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test E: reproducible bootstrap sampling stability check",
)
def run_bootstrap_stability(
    request: BootstrapStabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_bootstrap_stability(
        request,
        estimation_service=registry.causal_estimation_service,
        df=df,
    )


@router.post(
    "/sensitivity/unmeasured-confounding",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Cinelli-Hazlett partial R^2 omitted-variable bias sensitivity, Robustness Value, and tipping points",
)
def run_unmeasured_confounding(
    request: UnmeasuredConfoundingRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    return registry.evidence_service.run_unmeasured_confounding(
        request,
        estimation_service=registry.causal_estimation_service,
    )


@router.post(
    "/sensitivity/e-value",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="VanderWeele-Ding E-value sensitivity analysis for eligible RR, OR, or RD+baseline_risk measures",
)
def run_e_value(
    request: EValueRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    return registry.evidence_service.run_e_value(
        request,
        estimation_service=registry.causal_estimation_service,
    )


@router.post(
    "/sensitivity/rosenbaum",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Rosenbaum hidden-bias sensitivity bounds strictly for valid matched-pair observational designs",
)
def run_rosenbaum_bounds(
    request: RosenbaumBoundsRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    return registry.evidence_service.run_rosenbaum_bounds(
        request,
        estimation_service=registry.causal_estimation_service,
    )


@router.post(
    "/robustness/adjustment-sets",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Re-estimate causal effect across Stage 6 valid adjustment sets (invalid sets refused)",
)
def run_adjustment_set_robustness(
    request: AlternativeAdjustmentRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_adjustment_set_robustness(
        request,
        estimation_service=registry.causal_estimation_service,
        identification_service=registry.causal_identification_service,
        df=df,
    )


@router.post(
    "/robustness/estimators",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Compare persisted Stage 7 estimators without silent substitution of failed runs",
)
def run_estimator_robustness(
    request: EstimatorRobustnessRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    return registry.evidence_service.run_estimator_robustness(
        request,
        estimation_service=registry.causal_estimation_service,
    )


@router.post(
    "/robustness/graph",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate adjustment-set & effect sensitivity across admissible CPDAG orientations",
)
def run_graph_robustness(
    request: GraphRobustnessRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    df = _load_df(registry, request.dataset_id, request.dataset_version)
    return registry.evidence_service.run_graph_robustness(
        request,
        discovery_service=registry.causal_discovery_service,
        df=df,
    )


@router.post(
    "/robustness/specification",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate causal estimate sensitivity across justified functional-form, trimming, and clipping specifications",
)
def run_specification_robustness(
    request: SpecificationRobustnessRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    est = registry.causal_estimation_service.get_result(request.estimation_id)
    df = _load_df(registry, est.dataset_id, est.dataset_version)
    return registry.evidence_service.run_specification_robustness(
        request,
        estimation_service=registry.causal_estimation_service,
        df=df,
    )


@router.post(
    "/evaluate",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Run integrated Stage 11 multi-dimensional Evidence & Robustness Assessment with Stage 10 integration",
)
def evaluate_integrated_evidence(
    request: IntegratedEvidenceRequest,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    return registry.evidence_service.evaluate_integrated(
        request,
        discovery_service=registry.causal_discovery_service,
        identification_service=registry.causal_identification_service,
        estimation_service=registry.causal_estimation_service,
        reliability_service=registry.reliability_service,
        dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
    )


@router.get(
    "/results",
    response_model=list[EvidenceSummary],
    summary="List stored immutable Stage 11 evidence and robustness summaries",
)
def list_evidence_results(
    evaluation_type: str | None = Query(default=None),
    overall_status: str | None = Query(default=None),
    registry: CIFRegistry = Depends(get_registry),
) -> list[EvidenceSummary]:
    return registry.evidence_service.list_results(
        evaluation_type=evaluation_type,
        overall_status=overall_status,
    )


@router.get(
    "/results/{evidence_id}",
    response_model=EvidenceResultRecord,
    summary="Retrieve a stored immutable Stage 11 evidence artifact by ID",
)
def get_evidence_result(
    evidence_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceResultRecord:
    return registry.evidence_service.get_result(evidence_id)


@router.get(
    "/results/{evidence_id}/diagnostics",
    response_model=EvidenceDiagnosticsReport,
    summary="Retrieve diagnostics, failed tests, missing dimensions, and Stage 10 propagated warnings",
)
def get_evidence_diagnostics(
    evidence_id: str,
    registry: CIFRegistry = Depends(get_registry),
) -> EvidenceDiagnosticsReport:
    return registry.evidence_service.get_diagnostics(evidence_id)
