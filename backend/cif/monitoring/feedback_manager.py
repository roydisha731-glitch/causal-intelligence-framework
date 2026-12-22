"""Stage 15 Human Feedback Manager preserving original Stage 14 recommendations unchanged."""

from __future__ import annotations

import uuid

from cif.core.exceptions import MonitoringValidationError
from cif.schemas.monitoring import (
    HumanDecisionAction,
    HumanFeedbackRecord,
    HumanFeedbackRequest,
)
from cif.schemas.recommendations import RecommendationResultRecord


class FeedbackManager:
    """Validates and creates immutable HumanFeedbackRecord entries without mutating Stage 14 artifacts."""

    @staticmethod
    def build_feedback_record(
        request: HumanFeedbackRequest,
        recommendation: RecommendationResultRecord,
    ) -> HumanFeedbackRecord:
        if request.human_decision == HumanDecisionAction.MODIFIED and not (request.modified_action or "").strip():
            raise MonitoringValidationError(
                "modified_action is required when human_decision == 'modified'."
            )

        actual = request.actual_decision_made.strip()
        if not actual:
            if request.human_decision == HumanDecisionAction.ACCEPTED:
                actual = recommendation.selected_option_name
            elif request.human_decision == HumanDecisionAction.MODIFIED:
                actual = str(request.modified_action)
            else:
                actual = request.human_decision.value

        return HumanFeedbackRecord(
            feedback_id=f"fb-{uuid.uuid4().hex[:8]}",
            recommendation_id=recommendation.recommendation_id,
            decision_id=recommendation.decision_id,
            reviewer_id=request.reviewer_id,
            original_recommended_action=recommendation.selected_option_name,
            original_recommendation_preserved=True,
            human_decision=request.human_decision,
            modified_action=request.modified_action,
            actual_decision_made=actual,
            implementation_status=request.implementation_status,
            feedback_category=request.feedback_category,
            written_rationale=request.written_rationale,
            disagreement_reasons=request.disagreement_reasons,
            flags_data_quality_issue=request.flags_data_quality_issue,
            provenance={
                "recommendation_id": recommendation.recommendation_id,
                "decision_id": recommendation.decision_id,
                "abstention_id": recommendation.abstention_id,
            },
        )
