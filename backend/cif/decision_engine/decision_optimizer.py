"""Constrained Discrete Decision Optimizer (Stage 12, Section 5.6).

Supports mathematically specified constrained selection without reinforcement learning.
Explicitly reports infeasibility whenever no candidate option satisfies all active constraints.
"""

from __future__ import annotations

from cif.schemas.decision_intelligence import (
    DecisionProblemRequest,
    EvaluatedOptionResult,
    OptimizationObjective,
    OptimizationSummary,
)


class DecisionOptimizer:
    """Exact discrete constrained selector over evaluated candidate interventions."""

    @staticmethod
    def optimize(
        options: list[EvaluatedOptionResult],
        request: DecisionProblemRequest,
    ) -> OptimizationSummary:
        obj = request.optimization_objective
        feasible = [o for o in options if o.feasible]
        infeasible = [o for o in options if not o.feasible]

        active_constraints: list[str] = []
        c = request.constraints
        if c.max_budget is not None:
            active_constraints.append(f"budget <= {c.max_budget}")
        if c.max_capacity is not None:
            active_constraints.append(f"capacity <= {c.max_capacity}")
        if c.max_acceptable_harm is not None:
            active_constraints.append(f"expected_harm <= {c.max_acceptable_harm}")
        if c.min_practical_benefit is not None:
            active_constraints.append(f"oriented_benefit >= {c.min_practical_benefit}")
        if c.min_feasibility_score is not None:
            active_constraints.append(f"feasibility_score >= {c.min_feasibility_score}")
        if c.max_uncertainty_se is not None:
            active_constraints.append(f"effect_se <= {c.max_uncertainty_se}")

        if not feasible:
            return OptimizationSummary(
                objective=obj,
                feasible=False,
                feasible_option_ids=[],
                infeasible_option_ids=[o.option_id for o in infeasible],
                active_constraints=active_constraints,
                infeasibility_reason=(
                    "No candidate intervention satisfies all declared budget, capacity, harm, benefit, "
                    "feasibility, and domain constraints. CIF will NOT silently relax constraints."
                ),
            )

        selected: EvaluatedOptionResult | None = None
        val: float | None = None
        infeas_reason: str | None = None

        if obj == OptimizationObjective.MAXIMIZE_EXPECTED_UTILITY:
            scored = [o for o in feasible if o.risk_adjusted_utility is not None]
            if not scored:
                infeas_reason = "No feasible option has a computable expected utility (missing causal effect evidence)."
            else:
                selected = max(scored, key=lambda o: float(o.risk_adjusted_utility or float("-inf")))
                val = selected.risk_adjusted_utility

        elif obj == OptimizationObjective.MAXIMIZE_MCDA_SCORE:
            scored = [o for o in feasible if o.mcda_score is not None]
            if not scored:
                infeas_reason = "No feasible option has a computable MCDA score (explicit mcda_weights/criteria missing)."
            else:
                selected = max(scored, key=lambda o: float(o.mcda_score or float("-inf")))
                val = selected.mcda_score

        elif obj == OptimizationObjective.MINIMIZE_EXPECTED_COST_UNDER_BENEFIT_CONSTRAINT:
            min_ben = (
                c.min_practical_benefit
                if c.min_practical_benefit is not None
                else request.utility.practical_effect_threshold
            )
            eligible = [
                o
                for o in feasible
                if o.total_cost is not None
                and o.oriented_benefit is not None
                and o.oriented_benefit >= min_ben
            ]
            if not eligible:
                infeas_reason = (
                    f"No feasible option has explicit cost data AND meets minimum benefit >= {min_ben}."
                )
            else:
                selected = min(eligible, key=lambda o: float(o.total_cost or float("inf")))
                val = selected.total_cost

        elif obj == OptimizationObjective.MAXIMIZE_BENEFIT_UNDER_BUDGET_CONSTRAINT:
            eligible = [o for o in feasible if o.oriented_benefit is not None]
            if not eligible:
                infeas_reason = "No feasible option has computable causal benefit."
            else:
                selected = max(eligible, key=lambda o: float(o.oriented_benefit or float("-inf")))
                val = selected.oriented_benefit

        if selected is None:
            return OptimizationSummary(
                objective=obj,
                feasible=False,
                feasible_option_ids=[o.option_id for o in feasible],
                infeasible_option_ids=[o.option_id for o in infeasible],
                active_constraints=active_constraints,
                infeasibility_reason=infeas_reason or "Optimization problem is underdetermined.",
            )

        return OptimizationSummary(
            objective=obj,
            feasible=True,
            selected_option_id=selected.option_id,
            selected_option_name=selected.name,
            objective_value=round(float(val), 6) if val is not None else None,
            feasible_option_ids=[o.option_id for o in feasible],
            infeasible_option_ids=[o.option_id for o in infeasible],
            active_constraints=active_constraints,
        )
