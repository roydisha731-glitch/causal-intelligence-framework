"""Decision Audit Trail Assembler spanning Stages 12-15 (Section 8.2)."""

from __future__ import annotations

from cif.schemas.abstention import AbstentionResultRecord
from cif.schemas.decision_intelligence import DecisionResultRecord
from cif.schemas.monitoring import (
    DecisionAuditTrailRecord,
    HumanFeedbackRecord,
    MonitoringAlertRecord,
    ObservedOutcomeRecord,
    ReassessmentEventRecord,
    Stage2FeedbackSignal,
)
from cif.schemas.recommendations import RecommendationResultRecord


class AuditTrailAssembler:
    """Assembles an immutable, traceable audit record for any Stage 12 decision_id."""

    @staticmethod
    def build(
        *,
        decision: DecisionResultRecord,
        abstentions: list[AbstentionResultRecord],
        recommendations: list[RecommendationResultRecord],
        outdated_rec_ids: set[str],
        feedbacks: list[HumanFeedbackRecord],
        outcomes: list[ObservedOutcomeRecord],
        alerts: list[MonitoringAlertRecord],
        reassessments: list[ReassessmentEventRecord],
    ) -> DecisionAuditTrailRecord:
        signals: list[Stage2FeedbackSignal] = [
            r.stage2_feedback_signal for r in reassessments if r.stage2_feedback_signal is not None
        ]
        return DecisionAuditTrailRecord(
            decision_id=decision.decision_id,
            decision_summary={
                "decision_id": decision.decision_id,
                "name": decision.name,
                "domain_type": decision.domain_type.value,
                "preferred_option_id": decision.preferred_option_id,
                "feasible": decision.optimization.feasible,
                "evaluated_at": decision.evaluated_at.isoformat(),
                "storage_path": decision.storage_path,
            },
            abstention_records=[
                {
                    "abstention_id": a.abstention_id,
                    "status": a.status.value,
                    "recommendation_permitted": a.recommendation_permitted,
                    "blocking_reasons": a.blocking_reasons,
                    "evaluated_at": a.evaluated_at.isoformat(),
                }
                for a in abstentions
            ],
            recommendation_records=[
                {
                    "recommendation_id": r.recommendation_id,
                    "status": r.status.value,
                    "is_outdated": r.recommendation_id in outdated_rec_ids,
                    "selected_option_name": r.selected_option_name,
                    "estimated_causal_effect": r.estimated_causal_effect,
                    "expected_utility": r.expected_utility,
                    "generated_at": r.generated_at.isoformat(),
                    "storage_path": r.storage_path,
                }
                for r in recommendations
            ],
            outdated_recommendation_ids=sorted(
                r.recommendation_id for r in recommendations if r.recommendation_id in outdated_rec_ids
            ),
            human_feedback_records=feedbacks,
            observed_outcome_records=outcomes,
            alerts=alerts,
            reassessment_events=reassessments,
            stage2_feedback_signals=signals,
        )
