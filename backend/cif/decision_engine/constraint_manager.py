"""Operational, Budget, Capacity, Harm, Feasibility, and Domain Constraint Manager (Stage 12)."""

from __future__ import annotations

from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.decision_intelligence import (
    DecisionConstraintsSpec,
    DecisionProblemRequest,
    InterventionOptionSpec,
)


class ConstraintManager:
    """Evaluates hard feasibility constraints without silently relaxing violated limits."""

    @staticmethod
    def evaluate_option_constraints(
        option: InterventionOptionSpec,
        *,
        oriented_benefit: float | None,
        total_cost: float | None,
        effect_se: float | None,
        request: DecisionProblemRequest,
        domain_registry: DomainAdapterRegistry,
    ) -> tuple[bool, list[str]]:
        constraints: DecisionConstraintsSpec = request.constraints
        violations: list[str] = []

        adapter = domain_registry.get(request.domain_type)
        prohibited = {p.lower() for p in adapter.get_prohibited_interventions()}
        prohibited |= {p.lower() for p in constraints.custom_prohibited_interventions}

        if option.intervention_variable and option.intervention_variable.lower() in prohibited:
            violations.append(
                f"Prohibited intervention variable '{option.intervention_variable}' "
                f"under domain '{request.domain_type.value}'."
            )

        if constraints.max_budget is not None:
            budget_used = option.budget_required if option.budget_required is not None else total_cost
            if budget_used is not None and budget_used > constraints.max_budget:
                violations.append(
                    f"Required budget/cost ({budget_used:.4f}) exceeds max_budget ({constraints.max_budget:.4f})."
                )

        if constraints.max_capacity is not None and option.capacity_required is not None:
            if option.capacity_required > constraints.max_capacity:
                violations.append(
                    f"Required capacity ({option.capacity_required:.4f}) exceeds max_capacity ({constraints.max_capacity:.4f})."
                )

        if constraints.max_acceptable_harm is not None and option.expected_harm is not None:
            if option.expected_harm > constraints.max_acceptable_harm:
                violations.append(
                    f"Expected harm ({option.expected_harm:.4f}) exceeds max_acceptable_harm ({constraints.max_acceptable_harm:.4f})."
                )

        if constraints.min_practical_benefit is not None:
            if oriented_benefit is None:
                violations.append("Missing causal benefit prevents verifying min_practical_benefit constraint.")
            elif oriented_benefit < constraints.min_practical_benefit:
                violations.append(
                    f"Oriented benefit ({oriented_benefit:.4f}) is below min_practical_benefit ({constraints.min_practical_benefit:.4f})."
                )

        if constraints.min_feasibility_score is not None and option.feasibility_score is not None:
            if option.feasibility_score < constraints.min_feasibility_score:
                violations.append(
                    f"Feasibility score ({option.feasibility_score:.3f}) is below min_feasibility_score ({constraints.min_feasibility_score:.3f})."
                )

        if constraints.max_uncertainty_se is not None and effect_se is not None:
            if effect_se > constraints.max_uncertainty_se:
                violations.append(
                    f"Effect SE ({effect_se:.4f}) exceeds max_uncertainty_se ({constraints.max_uncertainty_se:.4f})."
                )

        return len(violations) == 0, violations
