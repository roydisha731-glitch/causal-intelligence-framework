"""Stage 15 Observed Outcome Monitor tracking expected vs observed outcomes without conflating monitoring with causality."""

from __future__ import annotations

import uuid

from cif.schemas.monitoring import ObservedOutcomeRecord, ObservedOutcomeRequest
from cif.schemas.recommendations import RecommendationResultRecord


class OutcomeMonitor:
    """Creates immutable observed-outcome records and evaluates deviation magnitudes."""

    @staticmethod
    def build_outcome_record(
        request: ObservedOutcomeRequest,
        recommendation: RecommendationResultRecord,
    ) -> ObservedOutcomeRecord:
        expected = recommendation.expected_outcome
        deviation = (
            round(float(request.observed_outcome_mean - expected), 6)
            if expected is not None
            else None
        )
        return ObservedOutcomeRecord(
            outcome_record_id=f"out-{uuid.uuid4().hex[:8]}",
            recommendation_id=recommendation.recommendation_id,
            decision_id=recommendation.decision_id,
            expected_outcome=expected,
            observed_outcome_mean=round(float(request.observed_outcome_mean), 6),
            outcome_deviation=deviation,
            observed_sample_size=request.observed_sample_size,
            observed_outcome_std=request.observed_outcome_std,
            implementation_rate=request.implementation_rate,
            outcome_delay_days=request.outcome_delay_days,
            evaluation_dataset_id=request.evaluation_dataset_id,
            missingness_rate=request.missingness_rate,
            notes=request.notes,
        )
