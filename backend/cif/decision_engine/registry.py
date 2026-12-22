"""Registry of Stage 12 Decision Intelligence and Constrained Optimization methods."""

from __future__ import annotations

from cif.schemas.decision_intelligence import DecisionMethodDescriptor, DecisionMethodId


class DecisionMethodRegistry:
    """Authoritative catalog of mathematically specified Stage 12 decision methods (no RL)."""

    def __init__(self) -> None:
        self._methods: dict[DecisionMethodId, DecisionMethodDescriptor] = {
            DecisionMethodId.LINEAR_UTILITY: DecisionMethodDescriptor(
                method_id=DecisionMethodId.LINEAR_UTILITY,
                display_name="Linear Expected Utility",
                category="utility",
                assumptions=[
                    "Causal outcome effect is identified and applicable to the target decision population.",
                    "Stakeholder preferences are linear in oriented causal outcome benefit.",
                ],
                limitations=[
                    "Does not account for risk aversion, nonlinear diminishing returns, or unpriced harms.",
                    "A higher utility score NEVER constitutes stronger causal evidence.",
                ],
                required_inputs=["oriented_causal_benefit", "desired_direction"],
                outputs_summary=["expected_utility", "utility_ci"],
            ),
            DecisionMethodId.WEIGHTED_UTILITY: DecisionMethodDescriptor(
                method_id=DecisionMethodId.WEIGHTED_UTILITY,
                display_name="Weighted Risk-Penalized Utility",
                category="utility",
                assumptions=[
                    "Explicit user-supplied benefit, cost, harm, and uncertainty penalty weights reflect stakeholder preferences.",
                    "Input units are commensurable under the declared scaling weights.",
                ],
                limitations=[
                    "Rankings are conditional on explicit subjective weights; CIF never fabricates stakeholder values.",
                ],
                required_inputs=["oriented_causal_benefit", "benefit_weight", "cost_weight", "harm_weight"],
                outputs_summary=["expected_utility", "risk_adjusted_utility", "utility_ci"],
            ),
            DecisionMethodId.COST_BENEFIT_ANALYSIS: DecisionMethodDescriptor(
                method_id=DecisionMethodId.COST_BENEFIT_ANALYSIS,
                display_name="Cost-Benefit & Incremental Net Benefit Analysis",
                category="cost_benefit",
                assumptions=[
                    "Direct/indirect costs and monetary valuation per outcome unit are explicitly supplied.",
                    "Cost sources (measured vs. estimate vs. assumption) are accurately declared.",
                ],
                limitations=[
                    "Never invents missing costs or monetary valuations; unavailable costs remain null.",
                ],
                required_inputs=["oriented_causal_benefit", "direct_cost/indirect_cost", "monetary_value_per_outcome_unit"],
                outputs_summary=["net_benefit", "incremental_net_benefit", "cost_per_unit_improvement"],
            ),
            DecisionMethodId.MCDA_WEIGHTED_SUM: DecisionMethodDescriptor(
                method_id=DecisionMethodId.MCDA_WEIGHTED_SUM,
                display_name="Multi-Criteria Decision Analysis (Transparent Weighted Sum + Sensitivity)",
                category="mcda",
                assumptions=[
                    "Criteria (benefit, cost, safety, feasibility, equity, complexity, uncertainty) are additively separable.",
                    "Explicit weights represent documented stakeholder trade-offs.",
                ],
                limitations=[
                    "MCDA rankings reflect explicit value judgments, NOT objective or universally optimal choices.",
                    "Criteria without supplied ratings are excluded transparently rather than fabricated.",
                ],
                required_inputs=["mcda_weights", "option_criteria_values"],
                outputs_summary=["mcda_score", "mcda_criterion_contributions", "weight_sensitivity"],
            ),
            DecisionMethodId.CONSTRAINED_UTILITY_OPTIMIZATION: DecisionMethodDescriptor(
                method_id=DecisionMethodId.CONSTRAINED_UTILITY_OPTIMIZATION,
                display_name="Constrained Expected Utility Maximization",
                category="optimization",
                assumptions=[
                    "Feasible set is well-defined over discrete candidate interventions under budget/capacity/harm constraints.",
                ],
                limitations=[
                    "Reports explicit infeasibility if no option satisfies all constraints; never relaxes constraints silently.",
                    "Discrete candidate selection only (no autonomous reinforcement learning).",
                ],
                required_inputs=["evaluated_options", "constraints"],
                outputs_summary=["selected_option_id", "feasible_option_ids", "active_constraints"],
            ),
            DecisionMethodId.CONSTRAINED_COST_MINIMIZATION: DecisionMethodDescriptor(
                method_id=DecisionMethodId.CONSTRAINED_COST_MINIMIZATION,
                display_name="Constrained Cost Minimization under Minimum Benefit",
                category="optimization",
                assumptions=[
                    "Explicit costs are available for feasible options meeting the minimum practical benefit constraint.",
                ],
                limitations=[
                    "Refuses or marks infeasible when cost data are missing or no option meets the benefit threshold.",
                ],
                required_inputs=["total_cost", "oriented_causal_benefit", "min_practical_benefit"],
                outputs_summary=["selected_option_id", "objective_value", "infeasibility_reason"],
            ),
            DecisionMethodId.CONSTRAINED_BENEFIT_MAXIMIZATION: DecisionMethodDescriptor(
                method_id=DecisionMethodId.CONSTRAINED_BENEFIT_MAXIMIZATION,
                display_name="Constrained Causal Benefit Maximization under Budget/Capacity Limits",
                category="optimization",
                assumptions=[
                    "Budget and capacity requirements are accurately declared for each candidate intervention.",
                ],
                limitations=[
                    "Maximizes point causal benefit subject to feasibility; uncertainty and Stage 13 gates still govern recommendations.",
                ],
                required_inputs=["oriented_causal_benefit", "budget_required/max_budget"],
                outputs_summary=["selected_option_id", "objective_value", "active_constraints"],
            ),
        }

    def list_methods(self) -> list[DecisionMethodDescriptor]:
        return list(self._methods.values())

    def get_method(self, method_id: DecisionMethodId) -> DecisionMethodDescriptor:
        return self._methods[method_id]
