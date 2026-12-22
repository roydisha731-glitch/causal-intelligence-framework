"""Deterministic Worst-Case Precedence Abstention Engine (Stage 13, Sections 6.2-6.3).

Critical failures can NEVER be cancelled out by favorable downstream metrics.
Zero arbitrary weighted reliability scores.
"""

from __future__ import annotations

from cif.schemas.abstention import (
    AbstentionStatus,
    DecisionGateEvaluation,
)


class AbstentionEngine:
    """Applies strict deterministic precedence rules across all evaluated Stage 13 gates."""

    PRECEDENCE_RULE = (
        "Deterministic safety precedence (zero weighted score; critical failures cannot be cancelled): "
        "1. gate_identification_sufficiency blocked -> abstain_insufficient_identification; "
        "2. gate_reliability_critical_failure or gate_positivity_overlap_ess blocked -> abstain_reliability_failure; "
        "3. gate_evidence_contradiction or gate_evidence_sensitivity blocked -> abstain_evidence_failure; "
        "4. gate_decision_feasibility blocked -> abstain_infeasible_constraints; "
        "5. gate_decision_safety_harm_applicability blocked -> abstain_unsafe_decision; "
        "6. gate_missing_decision_information blocked -> abstain_missing_information; "
        "7. any non-blocking warning/not_evaluable gate -> recommendation_permitted_with_caveats; "
        "8. all gates cleanly passed -> recommendation_permitted."
    )

    @classmethod
    def resolve_status(
        cls,
        gates: list[DecisionGateEvaluation],
    ) -> tuple[AbstentionStatus, bool, list[str], list[str]]:
        """Return (status, recommendation_permitted, blocking_reasons, caveats)."""
        by_id = {g.gate_id: g for g in gates}
        blocking = [g for g in gates if g.blocks_recommendation]
        blocking_reasons = [f"[{g.gate_id}] {g.explanation}" for g in blocking]
        caveats = [
            f"[{g.gate_id}] {g.explanation}"
            for g in gates
            if not g.blocks_recommendation and g.evaluation_status in ("warning", "not_evaluable")
        ]

        if not gates:
            return (
                AbstentionStatus.ABSTAIN_MISSING_INFORMATION,
                False,
                ["No Stage 13 gates could be evaluated from the provided artifacts."],
                [],
            )

        if by_id.get("gate_identification_sufficiency") and by_id["gate_identification_sufficiency"].blocks_recommendation:
            return AbstentionStatus.ABSTAIN_INSUFFICIENT_IDENTIFICATION, False, blocking_reasons, caveats

        if (
            (by_id.get("gate_reliability_critical_failure") and by_id["gate_reliability_critical_failure"].blocks_recommendation)
            or (by_id.get("gate_positivity_overlap_ess") and by_id["gate_positivity_overlap_ess"].blocks_recommendation)
        ):
            return AbstentionStatus.ABSTAIN_RELIABILITY_FAILURE, False, blocking_reasons, caveats

        if (
            (by_id.get("gate_evidence_contradiction") and by_id["gate_evidence_contradiction"].blocks_recommendation)
            or (by_id.get("gate_evidence_sensitivity") and by_id["gate_evidence_sensitivity"].blocks_recommendation)
        ):
            return AbstentionStatus.ABSTAIN_EVIDENCE_FAILURE, False, blocking_reasons, caveats

        if by_id.get("gate_decision_feasibility") and by_id["gate_decision_feasibility"].blocks_recommendation:
            return AbstentionStatus.ABSTAIN_INFEASIBLE_CONSTRAINTS, False, blocking_reasons, caveats

        if (
            by_id.get("gate_decision_safety_harm_applicability")
            and by_id["gate_decision_safety_harm_applicability"].blocks_recommendation
        ):
            return AbstentionStatus.ABSTAIN_UNSAFE_DECISION, False, blocking_reasons, caveats

        if (
            by_id.get("gate_missing_decision_information")
            and by_id["gate_missing_decision_information"].blocks_recommendation
        ):
            return AbstentionStatus.ABSTAIN_MISSING_INFORMATION, False, blocking_reasons, caveats

        if blocking:
            return AbstentionStatus.ABSTAIN_MISSING_INFORMATION, False, blocking_reasons, caveats

        if caveats:
            return AbstentionStatus.RECOMMENDATION_PERMITTED_WITH_CAVEATS, True, [], caveats

        return AbstentionStatus.RECOMMENDATION_PERMITTED, True, [], []
