"""Stage 15 Human Feedback and Monitoring Service implementing MonitoringInterface."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from cif.abstention.service import AbstentionService
from cif.core.logging import get_logger
from cif.decision_engine.service import DecisionIntelligenceService
from cif.monitoring.alert_manager import AlertManager
from cif.monitoring.audit_trail import AuditTrailAssembler
from cif.monitoring.distribution_monitor import DistributionMonitor
from cif.monitoring.feedback_manager import FeedbackManager
from cif.monitoring.interface import MonitoringInterface
from cif.monitoring.outcome_monitor import OutcomeMonitor
from cif.monitoring.performance_monitor import PerformanceMonitor
from cif.monitoring.provenance import MonitoringProvenanceBuilder
from cif.monitoring.reassessment_engine import ReassessmentEngine
from cif.monitoring.registry import MonitoringMethodRegistry
from cif.monitoring.result_manager import MonitoringResultManager
from cif.predictive_engine.service import PredictiveIntelligenceService
from cif.recommendations.service import RecommendationService
from cif.reliability.service import ReliabilityService
from cif.schemas.common import ImplementationStatus
from cif.schemas.decision import DecisionRecommendation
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

logger = get_logger("monitoring")


class MonitoringService(MonitoringInterface):
    """Orchestrates Stage 15 human review feedback, outcome/shift monitoring, alerts, reassessment, and Stage 2 feedback."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.registry = MonitoringMethodRegistry()
        self.result_manager = MonitoringResultManager(storage_dir)

    @property
    def module_id(self) -> str:
        return "monitoring"

    @property
    def display_name(self) -> str:
        return "Human Feedback and Monitoring"

    @property
    def stage_numbers(self) -> list[int]:
        return [15]

    @property
    def implementation_status(self) -> ImplementationStatus:
        return ImplementationStatus.IMPLEMENTED

    @property
    def algorithmic_capabilities_implemented(self) -> bool:
        return True

    @property
    def planned_phase(self) -> str:
        return "Phase 10"

    def list_methods(self) -> list[dict[str, Any]]:
        return self.registry.list_methods()

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "status": "implemented",
            "methods_count": len(self.list_methods()),
            "note": "Use /api/v1/monitoring/* endpoints for human feedback, outcomes, shift monitoring, and reassessment.",
        }

    def record_human_feedback(
        self,
        recommendation: DecisionRecommendation,
        feedback: dict[str, Any],
    ) -> dict[str, Any]:
        """Legacy Phase 1 MonitoringInterface bridge."""
        signal = ReassessmentEngine.build_stage2_signal(
            trigger_reason=str(feedback.get("reason") or "Human expert feedback recorded."),
            dataset_ids=[],
        )
        return {
            "recommendation_id": recommendation.recommendation_id,
            "feedback_recorded": True,
            "original_recommendation_preserved": True,
            "stage2_feedback_signal": signal.model_dump(mode="json"),
        }

    def emit_preprocessing_feedback(self, monitoring_window_id: str) -> dict[str, Any]:
        """Emit validated Stage 15 -> Stage 2 controlled feedback payload."""
        signal = ReassessmentEngine.build_stage2_signal(
            trigger_reason=f"Controlled Stage 15 -> Stage 2 feedback trigger for window '{monitoring_window_id}'.",
            dataset_ids=[],
        )
        return signal.model_dump(mode="json")

    def submit_feedback(
        self,
        request: HumanFeedbackRequest,
        *,
        recommendation_service: RecommendationService,
    ) -> HumanFeedbackRecord:
        rec = recommendation_service.get_result(request.recommendation_id)
        record = FeedbackManager.build_feedback_record(request, rec)
        persisted = self.result_manager.save_feedback(record)

        # Also log lightweight event record
        ev = MonitoringRunResultRecord(
            event_id=f"mev-{uuid.uuid4().hex[:8]}",
            event_type="human_feedback",
            recommendation_id=rec.recommendation_id,
            decision_id=rec.decision_id,
            summary=(
                f"Reviewer '{persisted.reviewer_id}' marked recommendation '{rec.recommendation_id}' "
                f"as '{persisted.human_decision.value}' (implementation={persisted.implementation_status.value}). "
                "Original recommendation preserved unchanged."
            ),
            provenance={"feedback_id": persisted.feedback_id},
        )
        self.result_manager.save_monitoring_event(ev)
        logger.info("Stage 15 human feedback recorded", extra={"module_id": self.module_id})
        return persisted

    def record_outcome(
        self,
        request: ObservedOutcomeRequest,
        *,
        recommendation_service: RecommendationService,
    ) -> ObservedOutcomeRecord:
        rec = recommendation_service.get_result(request.recommendation_id)
        record = OutcomeMonitor.build_outcome_record(request, rec)
        persisted = self.result_manager.save_outcome(record)

        ev = MonitoringRunResultRecord(
            event_id=f"mev-{uuid.uuid4().hex[:8]}",
            event_type="observed_outcome",
            recommendation_id=rec.recommendation_id,
            decision_id=rec.decision_id,
            summary=(
                f"Recorded post-decision observed outcome mean={persisted.observed_outcome_mean} "
                f"(n={persisted.observed_sample_size}, deviation={persisted.outcome_deviation})."
            ),
            outcome_monitoring_summary={"outcome_record_id": persisted.outcome_record_id},
            provenance={"outcome_record_id": persisted.outcome_record_id},
        )
        self.result_manager.save_monitoring_event(ev)
        logger.info("Stage 15 observed outcome recorded", extra={"module_id": self.module_id})
        return persisted

    def run_monitoring(
        self,
        request: MonitoringRunRequest,
        *,
        recommendation_service: RecommendationService,
        reliability_service: ReliabilityService,
        predictive_service: PredictiveIntelligenceService,
        dataframe_loader: Callable[[str, str], pd.DataFrame],
    ) -> MonitoringRunResultRecord:
        rec = recommendation_service.get_result(request.recommendation_id)
        outcomes = self.result_manager.list_outcomes(recommendation_id=rec.recommendation_id)
        feedbacks = self.result_manager.list_feedback(recommendation_id=rec.recommendation_id)

        shift_record = None
        shift_summary = None
        if request.reference_dataset_id and request.evaluation_dataset_id:
            shift_record, shift_summary = DistributionMonitor.run_shift_check(
                reference_dataset_id=request.reference_dataset_id,
                evaluation_dataset_id=request.evaluation_dataset_id,
                target_column=request.target_column,
                model_id=request.model_id,
                reliability_service=reliability_service,
                predictive_service=predictive_service,
                dataframe_loader=dataframe_loader,
            )

        alerts = AlertManager.evaluate_alerts(
            recommendation=rec,
            request=request,
            outcomes=outcomes,
            feedbacks=feedbacks,
            shift_record=shift_record,
        )
        outcome_summary = PerformanceMonitor.summarize_outcomes(outcomes)

        reassessment: ReassessmentEventRecord | None = None
        stage2_signal = None
        if alerts and request.auto_create_reassessment_on_alert:
            req_stages = sorted({s for a in alerts for s in a.recommended_upstream_stages} | {2, 12, 13, 14})
            reas_req = ReassessmentRequest(
                recommendation_id=rec.recommendation_id,
                trigger_reason="; ".join(a.message for a in alerts),
                alert_ids=[a.alert_id for a in alerts],
                required_upstream_stages=req_stages,
                emit_stage2_feedback=True,
            )
            reassessment = ReassessmentEngine.create_reassessment(
                reas_req,
                rec,
                extra_dataset_ids=[
                    d for d in [request.reference_dataset_id, request.evaluation_dataset_id] if d
                ],
            )
            reassessment = self.result_manager.save_reassessment(reassessment)
            stage2_signal = reassessment.stage2_feedback_signal

        summary = (
            f"Monitoring run on '{rec.recommendation_id}' emitted {len(alerts)} alert(s)"
            + (
                f" and created reassessment '{reassessment.reassessment_id}' (prior recommendation marked outdated, preserved immutable)."
                if reassessment
                else " with no reassessment required."
            )
        )
        event = MonitoringRunResultRecord(
            event_id=f"mev-{uuid.uuid4().hex[:8]}",
            event_type="monitoring_run",
            recommendation_id=rec.recommendation_id,
            decision_id=rec.decision_id,
            summary=summary,
            alerts_generated=alerts,
            distribution_shift_reliability_id=shift_record.reliability_id if shift_record else None,
            distribution_shift_summary=shift_summary,
            outcome_monitoring_summary=outcome_summary,
            reassessment_event=reassessment,
            stage2_feedback_signal=stage2_signal,
            provenance={
                "configuration_hash": MonitoringProvenanceBuilder.hash_payload(request.model_dump(mode="json")),
                "recommendation_id": rec.recommendation_id,
                "decision_id": rec.decision_id,
            },
        )
        persisted = self.result_manager.save_monitoring_event(event)
        logger.info("Stage 15 monitoring run completed", extra={"module_id": self.module_id})
        return persisted

    def trigger_reassessment(
        self,
        request: ReassessmentRequest,
        *,
        recommendation_service: RecommendationService,
    ) -> ReassessmentEventRecord:
        rec = recommendation_service.get_result(request.recommendation_id)
        reassessment = ReassessmentEngine.create_reassessment(request, rec)
        persisted = self.result_manager.save_reassessment(reassessment)

        ev = MonitoringRunResultRecord(
            event_id=f"mev-{uuid.uuid4().hex[:8]}",
            event_type="reassessment",
            recommendation_id=rec.recommendation_id,
            decision_id=rec.decision_id,
            summary=(
                f"Created reassessment '{persisted.reassessment_id}' marking recommendation "
                f"'{rec.recommendation_id}' potentially outdated (preserved immutable)."
            ),
            reassessment_event=persisted,
            stage2_feedback_signal=persisted.stage2_feedback_signal,
            provenance={"reassessment_id": persisted.reassessment_id},
        )
        self.result_manager.save_monitoring_event(ev)
        return persisted

    def get_decision_audit_trail(
        self,
        decision_id: str,
        *,
        decision_service: DecisionIntelligenceService,
        abstention_service: AbstentionService,
        recommendation_service: RecommendationService,
    ) -> DecisionAuditTrailRecord:
        decision = decision_service.get_result(decision_id)
        abstentions = abstention_service.list_by_decision(decision_id)
        recommendations = recommendation_service.list_by_decision(decision_id)
        return AuditTrailAssembler.build(
            decision=decision,
            abstentions=abstentions,
            recommendations=recommendations,
            outdated_rec_ids=self.result_manager.outdated_recommendation_ids(),
            feedbacks=self.result_manager.list_feedback(decision_id=decision_id),
            outcomes=self.result_manager.list_outcomes(decision_id=decision_id),
            alerts=self.result_manager.list_alerts(decision_id=decision_id),
            reassessments=self.result_manager.list_reassessments(decision_id=decision_id),
        )

    def get_feedback(self, feedback_id: str) -> HumanFeedbackRecord:
        return self.result_manager.get_feedback(feedback_id)

    def list_feedback(self) -> list[HumanFeedbackRecord]:
        return self.result_manager.list_feedback()

    def get_alert(self, alert_id: str) -> MonitoringAlertRecord:
        return self.result_manager.get_alert(alert_id)

    def list_alerts(self) -> list[MonitoringAlertRecord]:
        return self.result_manager.list_alerts()

    def list_events(self) -> list[MonitoringRunResultRecord]:
        return self.result_manager.list_events()

    def outdated_recommendation_ids(self) -> set[str]:
        return self.result_manager.outdated_recommendation_ids()
