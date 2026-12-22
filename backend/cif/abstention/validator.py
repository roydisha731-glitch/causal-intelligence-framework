"""Validator for Stage 13 Abstention evaluation requests."""

from __future__ import annotations

from cif.core.exceptions import DecisionValidationError
from cif.schemas.abstention import AbstentionEvaluationRequest


class AbstentionValidator:
    """Validates that a Stage 13 abstention evaluation references at least one upstream artifact."""

    @staticmethod
    def validate_request(request: AbstentionEvaluationRequest) -> None:
        if not any(
            [
                request.decision_id,
                request.identification_id,
                request.estimation_ids,
                request.reliability_id,
                request.evidence_id,
            ]
        ):
            raise DecisionValidationError(
                "Stage 13 abstention evaluation requires at least one artifact reference "
                "(decision_id, identification_id, estimation_ids, reliability_id, or evidence_id)."
            )
