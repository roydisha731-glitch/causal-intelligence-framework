"""Intervention Option Comparator with Pareto Dominance Identification (Stage 12, Section 5.2)."""

from __future__ import annotations

from cif.schemas.decision_intelligence import EvaluatedOptionResult


class InterventionComparator:
    """Computes dominance relations and ranks feasible options by primary decision metric."""

    @staticmethod
    def annotate_dominance(options: list[EvaluatedOptionResult]) -> None:
        """Mark option A as dominated by B when B is feasible, has >= benefit, <= cost, and <= harm (with >=1 strict)."""
        feasible = [o for o in options if o.feasible]
        for a in options:
            dom_by: list[str] = []
            for b in feasible:
                if a.option_id == b.option_id:
                    continue
                if a.oriented_benefit is None or b.oriented_benefit is None:
                    continue
                better_or_eq_ben = b.oriented_benefit >= a.oriented_benefit - 1e-9
                strict_ben = b.oriented_benefit > a.oriented_benefit + 1e-9

                cost_ok = True
                strict_cost = False
                if a.total_cost is not None and b.total_cost is not None:
                    cost_ok = b.total_cost <= a.total_cost + 1e-9
                    strict_cost = b.total_cost < a.total_cost - 1e-9
                elif a.total_cost is not None or b.total_cost is not None:
                    cost_ok = False

                harm_ok = True
                strict_harm = False
                if a.expected_harm is not None and b.expected_harm is not None:
                    harm_ok = b.expected_harm <= a.expected_harm + 1e-9
                    strict_harm = b.expected_harm < a.expected_harm - 1e-9

                if better_or_eq_ben and cost_ok and harm_ok and (strict_ben or strict_cost or strict_harm):
                    dom_by.append(b.option_id)
            a.dominated_by = dom_by

    @staticmethod
    def rank_options(
        options: list[EvaluatedOptionResult],
        *,
        use_mcda: bool = False,
    ) -> tuple[str | None, str | None]:
        """Assign deterministic rank (1 = best) across feasible options; returns (preferred_id, second_best_id)."""
        def _score(o: EvaluatedOptionResult) -> float:
            if use_mcda and o.mcda_score is not None:
                return o.mcda_score
            if o.risk_adjusted_utility is not None:
                return o.risk_adjusted_utility
            if o.expected_utility is not None:
                return o.expected_utility
            return float("-inf")

        feasible_scored = [
            o for o in options if o.feasible and _score(o) != float("-inf")
        ]
        feasible_scored.sort(key=_score, reverse=True)
        for idx, opt in enumerate(feasible_scored, start=1):
            opt.rank = idx

        preferred = feasible_scored[0].option_id if len(feasible_scored) >= 1 else None
        second_best = feasible_scored[1].option_id if len(feasible_scored) >= 2 else None
        return preferred, second_best
