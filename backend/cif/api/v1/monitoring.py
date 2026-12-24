"""Versioned FastAPI endpoints for Stage 15: Human Feedback and Monitoring."""

from __future__ import annotations

from contextlib import nullcontext

from fastapi import APIRouter, Depends, status

from cif.api.v1.deps import get_registry, get_workspace_pool
from cif.core.registry import CIFRegistry
from cif.security import Principal, SecurityService, WorkspaceRegistryPool, get_current_principal, get_security_service
from cif.security.guards import filter_visible_items, sanitize_artifact_paths
from cif.schemas.decision_intelligence import DecisionSummary
from cif.schemas.monitoring import (
    DecisionAuditTrailRecord,
    HumanFeedbackRecord,
    HumanFeedbackRequest,
    MonitoringAlertRecord,
    MonitoringRunRequest,
    MonitoringRunResultRecord,
    ObservedOutcomeRecord,
    ObservedOutcomeRequest,
    ReassessmentEventRecord,
    ReassessmentRequest,
)

router = APIRouter(prefix="/monitoring", tags=["Human Feedback & Monitoring (Stage 15)"])


def _load_df(registry: CIFRegistry, dataset_id: str, version_id: str = "raw"):
    df, _, _ = registry.get_dataframe(dataset_id, version_id)
    return df


@router.post(
    "/feedback",
    response_model=HumanFeedbackRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Submit human acceptance, rejection, or modification feedback without mutating the original recommendation",
)
def submit_human_feedback(
    request: HumanFeedbackRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> HumanFeedbackRecord:
    if principal.is_user and principal.user_id:
        workspace_pool.check_storage_quota(principal.user_id)
    rec = registry.monitoring_service.submit_feedback(
        request,
        recommendation_service=registry.recommendation_service,
    )
    if principal.is_user and principal.user_id:
        workspace_pool.measure_storage_bytes(principal.user_id)
    return sanitize_artifact_paths(rec, principal)


@router.get(
    "/feedback",
    response_model=list[HumanFeedbackRecord],
    summary="List all immutable Stage 15 human feedback records",
)
def list_human_feedback(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[HumanFeedbackRecord]:
    return filter_visible_items(
        principal,
        security,
        "feedback",
        registry.monitoring_service.list_feedback(),
        lambda r: r.feedback_id,
    )


@router.get(
    "/feedback/{feedback_id}",
    response_model=HumanFeedbackRecord,
    summary="Retrieve a specific immutable human feedback record by ID",
)
def get_human_feedback(
    feedback_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> HumanFeedbackRecord:
    security.assert_can_read(principal, "feedback", feedback_id)
    return registry.monitoring_service.get_feedback(feedback_id)


@router.post(
    "/outcomes",
    response_model=ObservedOutcomeRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Record post-decision observed outcomes (monitoring signal only, never conflated with causal effects)",
)
def record_observed_outcome(
    request: ObservedOutcomeRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> ObservedOutcomeRecord:
    if principal.is_user and principal.user_id:
        workspace_pool.check_storage_quota(principal.user_id)
    rec = registry.monitoring_service.record_outcome(
        request,
        recommendation_service=registry.recommendation_service,
    )
    if principal.is_user and principal.user_id:
        workspace_pool.measure_storage_bytes(principal.user_id)
    return sanitize_artifact_paths(rec, principal)


@router.get(
    "/decisions",
    response_model=list[DecisionSummary],
    summary="List monitored Stage 12 decision records available for audit trail inspection",
)
def list_monitored_decisions(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[DecisionSummary]:
    return filter_visible_items(
        principal,
        security,
        "decision",
        registry.decision_service.list_results(),
        lambda d: d.decision_id,
    )


@router.get(
    "/decisions/{decision_id}/audit",
    response_model=DecisionAuditTrailRecord,
    summary="Retrieve complete immutable Stages 12-15 audit trail for a decision_id",
)
def get_decision_audit(
    decision_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> DecisionAuditTrailRecord:
    security.assert_can_read(principal, "decision", decision_id)
    return registry.monitoring_service.get_decision_audit_trail(
        decision_id,
        decision_service=registry.decision_service,
        abstention_service=registry.abstention_service,
        recommendation_service=registry.recommendation_service,
    )


@router.post(
    "/monitor",
    response_model=MonitoringRunResultRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Execute outcome deviation, missingness, and Stage 10 distribution-shift monitoring with optional reassessment",
)
def run_monitoring_check(
    request: MonitoringRunRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> MonitoringRunResultRecord:
    if principal.is_user and principal.user_id:
        workspace_pool.check_storage_quota(principal.user_id)
    slot = (
        workspace_pool.acquire_user_compute_slot(principal.user_id, operation="monitoring.run")
        if principal.is_user and principal.user_id
        else nullcontext()
    )
    with slot:
        rec = registry.monitoring_service.run_monitoring(
            request,
            recommendation_service=registry.recommendation_service,
            reliability_service=registry.reliability_service,
            predictive_service=registry.predictive_service,
            dataframe_loader=lambda ds_id, ver="raw": _load_df(registry, ds_id, ver),
        )
        if principal.is_user and principal.user_id:
            workspace_pool.measure_storage_bytes(principal.user_id)
        return sanitize_artifact_paths(rec, principal)


@router.get(
    "/alerts",
    response_model=list[MonitoringAlertRecord],
    summary="List all emitted Stage 15 monitoring alerts",
)
def list_monitoring_alerts(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[MonitoringAlertRecord]:
    return filter_visible_items(
        principal,
        security,
        "monitoring_alert",
        registry.monitoring_service.list_alerts(),
        lambda a: a.alert_id,
    )


@router.get(
    "/alerts/{alert_id}",
    response_model=MonitoringAlertRecord,
    summary="Retrieve a specific Stage 15 monitoring alert by ID",
)
def get_monitoring_alert(
    alert_id: str,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> MonitoringAlertRecord:
    security.assert_can_read(principal, "monitoring_alert", alert_id)
    return registry.monitoring_service.get_alert(alert_id)


@router.post(
    "/reassess",
    response_model=ReassessmentEventRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create a formal reassessment event and Stage 15 -> Stage 2 feedback trigger (preserves original recommendation)",
)
def trigger_reassessment(
    request: ReassessmentRequest,
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    workspace_pool: WorkspaceRegistryPool = Depends(get_workspace_pool),
) -> ReassessmentEventRecord:
    if principal.is_user and principal.user_id:
        workspace_pool.check_storage_quota(principal.user_id)
    slot = (
        workspace_pool.acquire_user_compute_slot(principal.user_id, operation="monitoring.reassess")
        if principal.is_user and principal.user_id
        else nullcontext()
    )
    with slot:
        rec = registry.monitoring_service.trigger_reassessment(
            request,
            recommendation_service=registry.recommendation_service,
        )
        if principal.is_user and principal.user_id:
            workspace_pool.measure_storage_bytes(principal.user_id)
        return sanitize_artifact_paths(rec, principal)


@router.get(
    "/events",
    response_model=list[MonitoringRunResultRecord],
    summary="List chronological Stage 15 monitoring, feedback, outcome, and reassessment events",
)
def list_monitoring_events(
    registry: CIFRegistry = Depends(get_registry),
    principal: Principal = Depends(get_current_principal),
    security: SecurityService = Depends(get_security_service),
) -> list[MonitoringRunResultRecord]:
    return filter_visible_items(
        principal,
        security,
        "monitoring_event",
        registry.monitoring_service.list_events(),
        lambda e: e.monitoring_id,
    )
