"""Versioned FastAPI endpoints for Stage 11: Evidence and Robustness Check Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, WorkspaceRegistryPool, get_current_principal, get_security_service
from cif.security.guards import (
    assert_can_read_refs,
    filter_visible_items,
    guard_demo_execution,
    register_if_reviewer_sandbox,
)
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
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceValidationReport:
    refs: list[tuple[str, str | None]] = [
        ("estimation", request.estimation_id),
        ("identification", request.identification_id),
        ("causal_graph", request.graph_id),
        ("reliability", request.reliability_id),
    ]
    for eid in request.estimation_ids or []:
        refs.append(("estimation", eid))
    assert_can_read_refs(principal, security, refs)
    return registry.evidence_service.validate_request(
        request,
        discovery_service=registry.causal_discovery_service,
        identification_service=registry.causal_identification_service,
        estimation_service=registry.causal_estimation_service,
        reliability_service=registry.reliability_service,
        dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
    )


def _cap_resamples_for_reviewer(request: object, principal: Principal, security: SecurityService) -> object:
    if principal.is_reviewer:
        cap = security.sandbox.MAX_REVIEWER_RESAMPLES
    elif principal.is_user:
        cap = WorkspaceRegistryPool.MAX_USER_RESAMPLES
    else:
        return request
    updates: dict[str, int] = {}
    for field_name in ("n_simulations", "n_subsamples", "n_bootstraps", "n_resamples"):
        val = getattr(request, field_name, None)
        if isinstance(val, int) and val > cap:
            updates[field_name] = cap
    return request.model_copy(update=updates) if updates and hasattr(request, "model_copy") else request


@router.post(
    "/refutation/random-common-cause",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test A: introduce reproducible synthetic random common cause covariate",
)
def run_random_common_cause(
    request: RandomCommonCauseRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        eff_req = _cap_resamples_for_reviewer(request, principal, security)
        est = registry.causal_estimation_service.get_result(eff_req.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_random_common_cause(
            eff_req,
            estimation_service=registry.causal_estimation_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/refutation/placebo-treatment",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test B: replace treatment with type-preserving randomized placebo",
)
def run_placebo_treatment(
    request: PlaceboTreatmentRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        eff_req = _cap_resamples_for_reviewer(request, principal, security)
        est = registry.causal_estimation_service.get_result(eff_req.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_placebo_treatment(
            eff_req,
            estimation_service=registry.causal_estimation_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/refutation/placebo-outcome",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test C: validated negative-control (placebo outcome) refutation check",
)
def run_placebo_outcome(
    request: PlaceboOutcomeRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        est = registry.causal_estimation_service.get_result(request.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_placebo_outcome(
            request,
            estimation_service=registry.causal_estimation_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/refutation/subsample",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test D: reproducible subsample stability check (not independent replication)",
)
def run_subsample_stability(
    request: SubsampleStabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        eff_req = _cap_resamples_for_reviewer(request, principal, security)
        est = registry.causal_estimation_service.get_result(eff_req.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_subsample_stability(
            eff_req,
            estimation_service=registry.causal_estimation_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/refutation/bootstrap",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Refutation Test E: reproducible bootstrap sampling stability check",
)
def run_bootstrap_stability(
    request: BootstrapStabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        eff_req = _cap_resamples_for_reviewer(request, principal, security)
        est = registry.causal_estimation_service.get_result(eff_req.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_bootstrap_stability(
            eff_req,
            estimation_service=registry.causal_estimation_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/sensitivity/unmeasured-confounding",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Cinelli-Hazlett partial R^2 omitted-variable bias sensitivity, Robustness Value, and tipping points",
)
def run_unmeasured_confounding(
    request: UnmeasuredConfoundingRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        rec = registry.evidence_service.run_unmeasured_confounding(
            request,
            estimation_service=registry.causal_estimation_service,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/sensitivity/e-value",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="VanderWeele-Ding E-value sensitivity analysis for eligible RR, OR, or RD+baseline_risk measures",
)
def run_e_value(
    request: EValueRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", getattr(request, "estimation_id", None))]):
        rec = registry.evidence_service.run_e_value(
            request,
            estimation_service=registry.causal_estimation_service,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/sensitivity/rosenbaum",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Rosenbaum hidden-bias sensitivity bounds strictly for valid matched-pair observational designs",
)
def run_rosenbaum_bounds(
    request: RosenbaumBoundsRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", getattr(request, "estimation_id", None))]):
        rec = registry.evidence_service.run_rosenbaum_bounds(
            request,
            estimation_service=registry.causal_estimation_service,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/robustness/adjustment-sets",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Re-estimate causal effect across Stage 6 valid adjustment sets (invalid sets refused)",
)
def run_adjustment_set_robustness(
    request: AlternativeAdjustmentRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        est = registry.causal_estimation_service.get_result(request.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_adjustment_set_robustness(
            request,
            estimation_service=registry.causal_estimation_service,
            identification_service=registry.causal_identification_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/robustness/estimators",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Compare persisted Stage 7 estimators without silent substitution of failed runs",
)
def run_estimator_robustness(
    request: EstimatorRobustnessRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    refs = [("estimation", eid) for eid in getattr(request, "estimation_ids", [])]
    with guard_demo_execution(principal, security, refs=refs):
        rec = registry.evidence_service.run_estimator_robustness(
            request,
            estimation_service=registry.causal_estimation_service,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/robustness/graph",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate adjustment-set & effect sensitivity across admissible CPDAG orientations",
)
def run_graph_robustness(
    request: GraphRobustnessRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("dataset", request.dataset_id),
        ("causal_graph", getattr(request, "graph_id", None)),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        df = _load_df(registry, request.dataset_id, request.dataset_version)
        rec = registry.evidence_service.run_graph_robustness(
            request,
            discovery_service=registry.causal_discovery_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/robustness/specification",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate causal estimate sensitivity across justified functional-form, trimming, and clipping specifications",
)
def run_specification_robustness(
    request: SpecificationRobustnessRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    with guard_demo_execution(principal, security, refs=[("estimation", request.estimation_id)]):
        est = registry.causal_estimation_service.get_result(request.estimation_id)
        df = _load_df(registry, est.dataset_id, est.dataset_version)
        rec = registry.evidence_service.run_specification_robustness(
            request,
            estimation_service=registry.causal_estimation_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.post(
    "/evaluate",
    response_model=EvidenceResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Run integrated Stage 11 multi-dimensional Evidence & Robustness Assessment with Stage 10 integration",
)
def evaluate_integrated_evidence(
    request: IntegratedEvidenceRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("estimation", getattr(request, "estimation_id", None)),
        ("identification", getattr(request, "identification_id", None)),
        ("causal_graph", getattr(request, "graph_id", None)),
        ("reliability", getattr(request, "reliability_id", None)),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        eff_req = _cap_resamples_for_reviewer(request, principal, security)
        rec = registry.evidence_service.evaluate_integrated(
            eff_req,
            discovery_service=registry.causal_discovery_service,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
            reliability_service=registry.reliability_service,
            dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
        )
        register_if_reviewer_sandbox(principal, security, "evidence", rec.evidence_id, registry=registry)
        return rec


@router.get(
    "/results",
    response_model=list[EvidenceSummary],
    summary="List stored immutable Stage 11 evidence and robustness summaries",
)
def list_evidence_results(
    evaluation_type: str | None = Query(default=None),
    overall_status: str | None = Query(default=None),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[EvidenceSummary]:
    items = registry.evidence_service.list_results(
        evaluation_type=evaluation_type,
        overall_status=overall_status,
    )
    return filter_visible_items(principal, security, "evidence", items, lambda r: r.evidence_id)


@router.get(
    "/results/{evidence_id}",
    response_model=EvidenceResultRecord,
    summary="Retrieve a stored immutable Stage 11 evidence artifact by ID",
)
def get_evidence_result(
    evidence_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceResultRecord:
    security.assert_can_read(principal, "evidence", evidence_id)
    return registry.evidence_service.get_result(evidence_id)


@router.get(
    "/results/{evidence_id}/diagnostics",
    response_model=EvidenceDiagnosticsReport,
    summary="Retrieve diagnostics, failed tests, missing dimensions, and Stage 10 propagated warnings",
)
def get_evidence_diagnostics(
    evidence_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> EvidenceDiagnosticsReport:
    security.assert_can_read(principal, "evidence", evidence_id)
    return registry.evidence_service.get_diagnostics(evidence_id)
