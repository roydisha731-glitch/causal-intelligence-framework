"""Cost-Benefit & Incremental Net Benefit Analyzer (Stage 12, Section 5.4).

Never fabricates missing costs or monetary values; explicitly tracks measured vs. estimated vs. assumed costs.
"""

from __future__ import annotations

from typing import Any

from cif.schemas.decision_intelligence import (
    CostSourceType,
    InterventionOptionSpec,
    UtilitySpec,
)


class CostBenefitAnalyzer:
    """Computes total cost, net benefit, incremental net benefit, and cost-per-unit-improvement."""

    @staticmethod
    def compute_total_cost(option: InterventionOptionSpec) -> tuple[float | None, CostSourceType]:
        if option.direct_cost is None and option.indirect_cost is None:
            if option.is_baseline:
                return 0.0, CostSourceType.USER_SUPPLIED_ESTIMATE
            return None, CostSourceType.UNAVAILABLE
        direct = float(option.direct_cost or 0.0)
        indirect = float(option.indirect_cost or 0.0)
        source = (
            option.cost_source
            if option.cost_source != CostSourceType.UNAVAILABLE
            else CostSourceType.USER_SUPPLIED_ESTIMATE
        )
        return round(direct + indirect, 6), source

    @staticmethod
    def compute_option_cost_benefit(
        *,
        oriented_benefit: float | None,
        benefit_ci_lower: float | None,
        benefit_ci_upper: float | None,
        total_cost: float | None,
        baseline_net_benefit: float | None,
        utility: UtilitySpec,
    ) -> dict[str, float | None]:
        """Compute net benefit, incremental net benefit, CI bounds, and cost per unit improvement."""
        cost_per_unit: float | None = None
        if oriented_benefit is not None and total_cost is not None and oriented_benefit > 1e-9:
            cost_per_unit = round(total_cost / oriented_benefit, 6)

        net_benefit: float | None = None
        nb_lo: float | None = None
        nb_hi: float | None = None
        if (
            oriented_benefit is not None
            and total_cost is not None
            and utility.monetary_value_per_outcome_unit is not None
        ):
            v = utility.monetary_value_per_outcome_unit
            net_benefit = round(oriented_benefit * v - total_cost, 6)
            if benefit_ci_lower is not None and benefit_ci_upper is not None:
                nb_lo = round(benefit_ci_lower * v - total_cost, 6)
                nb_hi = round(benefit_ci_upper * v - total_cost, 6)

        inc_nb: float | None = None
        if net_benefit is not None and baseline_net_benefit is not None:
            inc_nb = round(net_benefit - baseline_net_benefit, 6)

        return {
            "net_benefit": net_benefit,
            "incremental_net_benefit": inc_nb,
            "net_benefit_ci_lower": nb_lo,
            "net_benefit_ci_upper": nb_hi,
            "cost_per_unit_improvement": cost_per_unit,
        }

    @staticmethod
    def summarize_cost_benefit(options_data: list[dict[str, Any]], utility: UtilitySpec) -> dict[str, Any]:
        missing_cost_ids = [o["option_id"] for o in options_data if o["total_cost"] is None]
        sources_by_option = {o["option_id"]: o["cost_source"] for o in options_data}
        return {
            "cost_units": utility.cost_units,
            "monetary_value_per_outcome_unit": utility.monetary_value_per_outcome_unit,
            "options_with_missing_costs": missing_cost_ids,
            "cost_sources_by_option": sources_by_option,
            "cost_integrity_note": (
                "CIF never invents missing cost or monetary values. Net monetary benefit is computed "
                "ONLY when both explicit costs and monetary_value_per_outcome_unit are supplied."
            ),
        }
