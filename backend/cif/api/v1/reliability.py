"""Versioned FastAPI endpoints for Stage 10: Reliability and Uncertainty Evaluation Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, get_current_principal, get_security_service
from cif.security.guards import (
    assert_can_read_refs,
    filter_visible_items,
    guard_demo_execution,
    register_if_reviewer_sandbox,
)
from cif.schemas.reliability import (
    CausalReliabilityRequest,
    CounterfactualReliabilityRequest,
    DistributionShiftRequest,
    IntegratedReliabilityRequest,
    PredictiveCalibrationRequest,
    PredictiveReliabilityRequest,
    PredictiveUncertaintyRequest,
    ReliabilityDiagnosticsReport,
    ReliabilityMethodDescriptor,
    ReliabilityResultRecord,
    ReliabilitySummary,
    ReliabilityValidationReport,
    ReliabilityValidationRequest,
    SCMReliabilityRequest,
)

router = APIRouter(prefix="/reliability", tags=["Reliability & Uncertainty Evaluation (Stage 10)"])


def _load_df(registry: CIFRegistry, dataset_id: str, version_id: str = "raw"):
    df, _, _ = registry.get_dataframe(dataset_id, version_id)
    return df


@router.get(
    "/methods",
    response_model=list[ReliabilityMethodDescriptor],
    summary="List registered Stage 10 reliability, calibration, uncertainty, shift, and gate methods",
)
def list_reliability_methods(
    registry: CIFRegistry = Depends(get_registry),
) -> list[ReliabilityMethodDescriptor]:
    return registry.reliability_service.list_methods()


@router.post(
    "/validate",
    response_model=ReliabilityValidationReport,
    summary="Validate artifacts, labels, and eligibility before running a reliability evaluation",
)
def validate_reliability_request(
    request: ReliabilityValidationRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityValidationReport:
    assert_can_read_refs(
        principal,
        security,
        [
            ("model", request.model_id),
            ("identification", request.identification_id),
            ("estimation", request.estimation_id),
            ("scm", request.scm_id),
            ("counterfactual_run", request.run_id),
            ("dataset", request.reference_dataset_id),
            ("dataset", request.evaluation_dataset_id),
        ],
    )
    return registry.reliability_service.validate_request(
        request,
        predictive_service=registry.predictive_service,
        identification_service=registry.causal_identification_service,
        estimation_service=registry.causal_estimation_service,
        counterfactual_service=registry.counterfactual_service,
        dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
    )


@router.post(
    "/predictive/evaluate",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate predictive model reliability (classification calibration / regression interval coverage & residuals)",
)
def evaluate_predictive_reliability(
    request: PredictiveReliabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("model", request.model_id),
        ("dataset", request.evaluation_dataset_id),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        model_meta = registry.predictive_service.get_model(request.model_id)
        is_external = request.evaluation_dataset_id is not None
        ds_id = request.evaluation_dataset_id or model_meta.dataset_id
        ds_ver = request.evaluation_dataset_version if is_external else model_meta.dataset_version
        df = _load_df(registry, ds_id, ds_ver)
        rec = registry.reliability_service.evaluate_predictive(
            request,
            predictive_service=registry.predictive_service,
            df=df,
            is_external_eval_dataset=is_external,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/predictive/calibration",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate classification calibration and optionally apply split-safe Platt or Isotonic recalibration",
)
def evaluate_predictive_calibration(
    request: PredictiveCalibrationRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    with guard_demo_execution(principal, security, refs=[("model", request.model_id)]):
        model_meta = registry.predictive_service.get_model(request.model_id)
        df = _load_df(registry, model_meta.dataset_id, model_meta.dataset_version)
        rec = registry.reliability_service.evaluate_calibration(
            request,
            predictive_service=registry.predictive_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/predictive/uncertainty",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Quantify predictive uncertainty separating epistemic (bootstrap/ensemble) and aleatoric components",
)
def evaluate_predictive_uncertainty(
    request: PredictiveUncertaintyRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    with guard_demo_execution(principal, security, refs=[("model", request.model_id)]):
        model_meta = registry.predictive_service.get_model(request.model_id)
        df = _load_df(registry, model_meta.dataset_id, model_meta.dataset_version)
        rec = registry.reliability_service.evaluate_predictive_uncertainty(
            request,
            predictive_service=registry.predictive_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/causal/evaluate",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate causal identification and effect estimation reliability across separated dimensions",
)
def evaluate_causal_reliability(
    request: CausalReliabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("identification", getattr(request, "identification_id", None)),
        ("estimation", getattr(request, "estimation_id", None)),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        rec = registry.reliability_service.evaluate_causal(
            request,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/scm/evaluate",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate Structural Causal Model (SCM) equation fit, residual diagnostics, and data reproduction",
)
def evaluate_scm_reliability(
    request: SCMReliabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    with guard_demo_execution(principal, security, refs=[("scm", request.scm_id)]):
        scm = registry.counterfactual_service.get_scm(request.scm_id)
        df = _load_df(registry, scm.dataset_id, scm.dataset_version)
        rec = registry.reliability_service.evaluate_scm(
            request,
            counterfactual_service=registry.counterfactual_service,
            df=df,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/counterfactual/evaluate",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate Stage 8 intervention or individual counterfactual reliability, support, and extrapolation",
)
def evaluate_counterfactual_reliability(
    request: CounterfactualReliabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    with guard_demo_execution(principal, security, refs=[("counterfactual_run", request.run_id)]):
        rec = registry.reliability_service.evaluate_counterfactual(
            request,
            counterfactual_service=registry.counterfactual_service,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/distribution-shift/evaluate",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate covariate shift (PSI/Wasserstein/SMD/TVD), missingness shift, and labeled concept drift",
)
def evaluate_distribution_shift(
    request: DistributionShiftRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("dataset", request.reference_dataset_id),
        ("dataset", request.evaluation_dataset_id),
        ("model", getattr(request, "model_id", None)),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        ref_df = _load_df(registry, request.reference_dataset_id, request.reference_dataset_version)
        eval_df = _load_df(registry, request.evaluation_dataset_id, request.evaluation_dataset_version)
        rec = registry.reliability_service.evaluate_distribution_shift(
            request,
            ref_df=ref_df,
            eval_df=eval_df,
            predictive_service=registry.predictive_service,
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.post(
    "/evaluate",
    response_model=ReliabilityResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Run integrated Stage 10 multi-dimensional reliability gate and 7-way uncertainty decomposition",
)
def evaluate_integrated_reliability(
    request: IntegratedReliabilityRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    refs: list[tuple[str, str | None]] = [
        ("model", getattr(request, "model_id", None)),
        ("identification", getattr(request, "identification_id", None)),
        ("estimation", getattr(request, "estimation_id", None)),
        ("scm", getattr(request, "scm_id", None)),
        ("counterfactual_run", getattr(request, "run_id", None)),
    ]
    with guard_demo_execution(principal, security, refs=refs):
        rec = registry.reliability_service.evaluate_integrated(
            request,
            predictive_service=registry.predictive_service,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
            counterfactual_service=registry.counterfactual_service,
            dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
        )
        register_if_reviewer_sandbox(principal, security, "reliability", rec.reliability_id, registry=registry)
        return rec


@router.get(
    "/results",
    response_model=list[ReliabilitySummary],
    summary="List stored immutable Stage 10 reliability evaluation summaries",
)
def list_reliability_results(
    evaluation_type: str | None = Query(default=None),
    overall_status: str | None = Query(default=None),
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[ReliabilitySummary]:
    items = registry.reliability_service.list_results(
        evaluation_type=evaluation_type,
        overall_status=overall_status,
    )
    return filter_visible_items(principal, security, "reliability", items, lambda r: r.reliability_id)


@router.get(
    "/results/{reliability_id}",
    response_model=ReliabilityResultRecord,
    summary="Retrieve a stored immutable Stage 10 reliability artifact by ID",
)
def get_reliability_result(
    reliability_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityResultRecord:
    security.assert_can_read(principal, "reliability", reliability_id)
    return registry.reliability_service.get_result(reliability_id)


@router.get(
    "/results/{reliability_id}/diagnostics",
    response_model=ReliabilityDiagnosticsReport,
    summary="Retrieve diagnostics, missing-evidence flags, and abstention signals for a reliability artifact",
)
def get_reliability_diagnostics(
    reliability_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> ReliabilityDiagnosticsReport:
    security.assert_can_read(principal, "reliability", reliability_id)
    return registry.reliability_service.get_diagnostics(reliability_id)
