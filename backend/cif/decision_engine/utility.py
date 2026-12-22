"""Transparent Decision Utility Calculator (Stage 12, Section 5.3).

Strictly separates causal effect estimates from subjective stakeholder utility scores.
A higher utility score NEVER constitutes stronger causal evidence.
"""

from __future__ import annotations

from typing import Any

from cif.schemas.decision_intelligence import OutcomeDirection, UtilitySpec


class UtilityCalculator:
    """Computes linear, weighted, and risk-penalized expected utilities with full documentation."""

    @staticmethod
    def document_utility(utility: UtilitySpec, direction: OutcomeDirection) -> dict[str, Any]:
        return {
            "utility_type": utility.utility_type,
            "direction_of_preference": direction.value,
            "outcome_units": utility.outcome_units,
            "cost_units": utility.cost_units,
            "normalization_method": utility.normalization_method,
            "weights": {
                "benefit_weight": utility.benefit_weight,
                "cost_weight": utility.cost_weight,
                "harm_weight": utility.harm_weight,
                "risk_aversion_penalty": utility.risk_aversion_penalty,
                "monetary_value_per_outcome_unit": utility.monetary_value_per_outcome_unit,
                "mcda_weights": utility.mcda_weights,
            },
            "practical_effect_threshold": utility.practical_effect_threshold,
            "weight_justification": (
                utility.weight_justification
                or "Explicit numerical weights supplied by caller (not inferred or fabricated by CIF)."
            ),
            "interpretation_note": (
                "Utility scores encode explicit stakeholder trade-offs over causal benefit, cost, harm, "
                "and uncertainty. Utility is strictly distinct from statistical or causal validity."
            ),
        }

    @staticmethod
    def compute_utility(
        *,
        oriented_benefit: float | None,
        effect_se: float | None,
        total_cost: float | None,
        expected_harm: float | None,
        net_benefit: float | None,
        utility: UtilitySpec,
    ) -> tuple[float | None, float | None]:
        """Return (expected_utility, risk_adjusted_utility). Returns (None, None) if benefit unavailable."""
        if oriented_benefit is None:
            return None, None

        cost_term = total_cost if total_cost is not None else 0.0
        harm_term = expected_harm if expected_harm is not None else 0.0
        se_term = effect_se if effect_se is not None else 0.0

        if utility.utility_type == "linear":
            exp_u = oriented_benefit
        elif utility.utility_type == "cost_benefit":
            if net_benefit is not None:
                exp_u = net_benefit - utility.harm_weight * harm_term
            else:
                exp_u = (
                    utility.benefit_weight * oriented_benefit
                    - utility.cost_weight * cost_term
                    - utility.harm_weight * harm_term
                )
        else:
            # Weighted utility (also computed alongside MCDA for full transparency)
            exp_u = (
                utility.benefit_weight * oriented_benefit
                - utility.cost_weight * cost_term
                - utility.harm_weight * harm_term
            )

        risk_adj_u = exp_u - utility.risk_aversion_penalty * utility.benefit_weight * se_term
        return round(float(exp_u), 6), round(float(risk_adj_u), 6)
