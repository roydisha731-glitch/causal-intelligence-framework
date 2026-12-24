"""Versioned FastAPI endpoints for Stage 12: Decision Intelligence Engine."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, guard_demo_execution, register_if_reviewer_sandbox
from cif.schemas.decision_intelligence import (
    DecisionDiagnosticsReport,
    DecisionMethodDescriptor,
    DecisionProblemRequest,
    DecisionResultRecord,
    DecisionSummary,
    DecisionValidationReport,
)

router = APIRouter(prefix="/decisions", tags=["Decision Intelligence (Stage 12)"])


@router.get(
    "/methods",
    response_model=list[DecisionMethodDescriptor],
    summary="List registered Stage 12 utility, cost-benefit, MCDA, and constrained optimization methods",
)
def list_decision_methods(
    registry: CIFRegistry = Depends(get_registry),
) -> list[DecisionMethodDescriptor]:
    return registry.decision_service.list_methods()


def _decision_refs(request: DecisionProblemRequest) -> list[tuple[str, str | None]]:
    refs: list[tuple[str, str | None]] = [
        ("dataset", getattr(request, "dataset_id", None)),
        ("identification", getattr(request, "identification_id", None)),
        ("estimation", getattr(request, "estimation_id", None)),
    ]
    for opt in getattr(request, "options", []) or []:
        if getattr(opt, "estimation_id", None):
            refs.append(("estimation", opt.estimation_id))
        if getattr(opt, "counterfactual_run_id", None):
            refs.append(("counterfactual_run", opt.counterfactual_run_id))
    return refs


@router.post(
    "/validate",
    response_model=DecisionValidationReport,
    summary="Validate a Stage 12 decision problem, upstream artifacts, costs, and domain prohibitions",
)
def validate_decision_problem(
    request: DecisionProblemRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionValidationReport:
    if not principal.is_admin:
        for atype, aid in _decision_refs(request):
            if aid:
                security.assert_can_read(principal, atype, aid)
    return registry.decision_service.validate_problem(
        request,
        domain_registry=registry.domains,
        identification_service=registry.causal_identification_service,
        estimation_service=registry.causal_estimation_service,
        counterfactual_service=registry.counterfactual_service,
        reliability_service=registry.reliability_service,
        evidence_service=registry.evidence_service,
    )


@router.post(
    "/evaluate",
    response_model=DecisionResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Evaluate candidate interventions with causal effect extraction, cost-benefit, utility, MCDA, and constraints",
)
def evaluate_decision(
    request: DecisionProblemRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionResultRecord:
    with guard_demo_execution(principal, security, refs=_decision_refs(request)):
        rec = registry.decision_service.evaluate_decision(
            request,
            domain_registry=registry.domains,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
            counterfactual_service=registry.counterfactual_service,
            reliability_service=registry.reliability_service,
            evidence_service=registry.evidence_service,
            strict_infeasible_refusal=False,
        )
        register_if_reviewer_sandbox(principal, security, "decision", rec.decision_id, registry=registry)
        return rec


@router.post(
    "/compare",
    response_model=DecisionResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Compare candidate interventions against baseline with dominance and weight sensitivity analysis",
)
def compare_interventions(
    request: DecisionProblemRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionResultRecord:
    with guard_demo_execution(principal, security, refs=_decision_refs(request)):
        rec = registry.decision_service.evaluate_decision(
            request,
            domain_registry=registry.domains,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
            counterfactual_service=registry.counterfactual_service,
            reliability_service=registry.reliability_service,
            evidence_service=registry.evidence_service,
            strict_infeasible_refusal=False,
        )
        register_if_reviewer_sandbox(principal, security, "decision", rec.decision_id, registry=registry)
        return rec


@router.post(
    "/optimize",
    response_model=DecisionResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute constrained discrete decision optimization (refuses HTTP 422 when strictly infeasible)",
)
def optimize_decision(
    request: DecisionProblemRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionResultRecord:
    with guard_demo_execution(principal, security, refs=_decision_refs(request)):
        rec = registry.decision_service.evaluate_decision(
            request,
            domain_registry=registry.domains,
            identification_service=registry.causal_identification_service,
            estimation_service=registry.causal_estimation_service,
            counterfactual_service=registry.counterfactual_service,
            reliability_service=registry.reliability_service,
            evidence_service=registry.evidence_service,
            strict_infeasible_refusal=True,
        )
        register_if_reviewer_sandbox(principal, security, "decision", rec.decision_id, registry=registry)
        return rec


@router.get(
    "/results",
    response_model=list[DecisionSummary],
    summary="List stored immutable Stage 12 decision evaluation summaries",
)
def list_decision_results(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[DecisionSummary]:
    return filter_visible_items(
        principal,
        security,
        "decision",
        registry.decision_service.list_results(),
        lambda r: r.decision_id,
    )


@router.get(
    "/results/{decision_id}",
    response_model=DecisionResultRecord,
    summary="Retrieve a stored immutable Stage 12 decision artifact by ID",
)
def get_decision_result(
    decision_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionResultRecord:
    security.assert_can_read(principal, "decision", decision_id)
    return registry.decision_service.get_result(decision_id)


@router.get(
    "/results/{decision_id}/diagnostics",
    response_model=DecisionDiagnosticsReport,
    summary="Retrieve feasibility, missing-data, applicability, and weight-sensitivity diagnostics",
)
def get_decision_diagnostics(
    decision_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionDiagnosticsReport:
    security.assert_can_read(principal, "decision", decision_id)
    return registry.decision_service.get_diagnostics(decision_id)
