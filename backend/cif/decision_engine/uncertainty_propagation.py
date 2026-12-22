"""Uncertainty Propagation for Stage 12 Decision Comparisons (Section 13 safeguard #12)."""

from __future__ import annotations

from cif.schemas.decision_intelligence import OutcomeDirection, UtilitySpec


class UncertaintyPropagator:
    """Propagates Stage 7/8 effect confidence bounds into oriented benefit and utility intervals."""

    @staticmethod
    def orient_ci(
        ci_lower: float | None,
        ci_upper: float | None,
        direction: OutcomeDirection,
    ) -> tuple[float | None, float | None]:
        if ci_lower is None or ci_upper is None:
            return None, None
        if direction == OutcomeDirection.MAXIMIZE:
            return round(float(ci_lower), 6), round(float(ci_upper), 6)
        return round(-float(ci_upper), 6), round(-float(ci_lower), 6)

    @staticmethod
    def propagate_utility_ci(
        *,
        oriented_ci_lower: float | None,
        oriented_ci_upper: float | None,
        total_cost: float | None,
        expected_harm: float | None,
        utility: UtilitySpec,
    ) -> tuple[float | None, float | None]:
        if oriented_ci_lower is None or oriented_ci_upper is None:
            return None, None

        cost_term = total_cost if total_cost is not None else 0.0
        harm_term = expected_harm if expected_harm is not None else 0.0

        if utility.utility_type == "linear":
            return round(oriented_ci_lower, 6), round(oriented_ci_upper, 6)

        if utility.utility_type == "cost_benefit" and utility.monetary_value_per_outcome_unit is not None:
            v = utility.monetary_value_per_outcome_unit
            lo = oriented_ci_lower * v - cost_term - utility.harm_weight * harm_term
            hi = oriented_ci_upper * v - cost_term - utility.harm_weight * harm_term
            return round(lo, 6), round(hi, 6)

        lo = utility.benefit_weight * oriented_ci_lower - utility.cost_weight * cost_term - utility.harm_weight * harm_term
        hi = utility.benefit_weight * oriented_ci_upper - utility.cost_weight * cost_term - utility.harm_weight * harm_term
        return round(lo, 6), round(hi, 6)
