"""Stage 14 Pre-Generation Eligibility Validator enforcing mandatory Stage 13 Gate Clearance."""

from __future__ import annotations

from cif.schemas.abstention import AbstentionResultRecord, AbstentionStatus
from cif.schemas.decision_intelligence import DecisionResultRecord
from cif.schemas.recommendations import RecommendationValidationReport


class RecommendationGateValidator:
    """Strictly verifies that Stage 12 and Stage 13 artifacts permit recommendation generation."""

    @staticmethod
    def validate(
        decision: DecisionResultRecord,
        abstention: AbstentionResultRecord,
    ) -> RecommendationValidationReport:
        blocking: list[str] = []
        warnings: list[str] = []

        if abstention.decision_id is not None and abstention.decision_id != decision.decision_id:
            blocking.append(
                f"Stage 13 abstention '{abstention.abstention_id}' evaluated decision '{abstention.decision_id}', "
                f"which does NOT match requested decision '{decision.decision_id}'."
            )

        if not abstention.recommendation_permitted or abstention.status not in (
            AbstentionStatus.RECOMMENDATION_PERMITTED,
            AbstentionStatus.RECOMMENDATION_PERMITTED_WITH_CAVEATS,
        ):
            blocking.append(
                f"Stage 13 abstention '{abstention.abstention_id}' BLOCKED recommendation generation "
                f"(status='{abstention.status.value}')."
            )
            blocking.extend(abstention.blocking_reasons)

        if not decision.optimization.feasible or decision.preferred_option_id is None:
            blocking.append(
                f"Stage 12 decision '{decision.decision_id}' has no feasible preferred option."
            )

        if len(decision.evaluated_options) < 2:
            blocking.append(
                "Meaningful alternatives could not be evaluated (< 2 candidate options)."
            )

        if abstention.status == AbstentionStatus.RECOMMENDATION_PERMITTED_WITH_CAVEATS:
            warnings.extend(abstention.caveats)

        permitted = len(blocking) == 0
        return RecommendationValidationReport(
            valid=permitted,
            permitted=permitted,
            abstention_status=abstention.status.value,
            blocking_reasons=blocking,
            warnings=warnings,
        )
