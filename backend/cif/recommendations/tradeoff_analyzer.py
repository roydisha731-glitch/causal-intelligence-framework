"""Trade-Off & Alternative Ranking Analyzer for Stage 14 Recommendations (Section 7.3)."""

from __future__ import annotations

from typing import Any

from cif.schemas.decision_intelligence import DecisionResultRecord, EvaluatedOptionResult
from cif.schemas.recommendations import RankedAlternativeEntry


class TradeoffAnalyzer:
    """Classifies preferred, second-best, baseline, dominated, and infeasible options and quantifies trade-offs."""

    @staticmethod
    def build_alternatives_and_tradeoffs(
        decision: DecisionResultRecord,
        selected: EvaluatedOptionResult,
    ) -> tuple[list[RankedAlternativeEntry], list[dict[str, Any]]]:
        alternatives: list[RankedAlternativeEntry] = []
        tradeoffs: list[dict[str, Any]] = []

        for opt in decision.evaluated_options:
            if opt.option_id == selected.option_id:
                cls_label = "preferred"
                rationale = (
                    f"Ranked highest feasible option under '{decision.optimization.objective.value}' "
                    f"(effect={opt.estimated_effect}, risk_adjusted_utility={opt.risk_adjusted_utility}, "
                    f"mcda={opt.mcda_score})."
                )
            elif not opt.feasible:
                cls_label = "infeasible"
                rationale = "Excluded due to constraint violation(s): " + "; ".join(opt.constraint_violations)
            elif opt.dominated_by:
                cls_label = "dominated"
                rationale = f"Pareto-dominated by feasible option(s): {', '.join(opt.dominated_by)}."
            elif opt.option_id == decision.second_best_option_id:
                cls_label = "second_best"
                rationale = (
                    f"Second-best feasible alternative (effect={opt.estimated_effect}, "
                    f"utility={opt.risk_adjusted_utility}, cost={opt.total_cost})."
                )
            elif opt.is_baseline:
                cls_label = "baseline"
                rationale = "Baseline / no-intervention reference option."
            else:
                cls_label = "feasible_alternative"
                rationale = (
                    f"Feasible lower-ranked option (rank={opt.rank}, effect={opt.estimated_effect}, "
                    f"utility={opt.risk_adjusted_utility})."
                )

            alternatives.append(
                RankedAlternativeEntry(
                    option_id=opt.option_id,
                    name=opt.name,
                    classification=cls_label,  # type: ignore[arg-type]
                    rank=opt.rank,
                    estimated_effect=opt.estimated_effect,
                    expected_utility=opt.risk_adjusted_utility,
                    total_cost=opt.total_cost,
                    rationale=rationale,
                )
            )

            if opt.option_id != selected.option_id and opt.feasible:
                delta_eff = (
                    round(selected.oriented_benefit - opt.oriented_benefit, 6)
                    if selected.oriented_benefit is not None and opt.oriented_benefit is not None
                    else None
                )
                delta_cost = (
                    round(selected.total_cost - opt.total_cost, 6)
                    if selected.total_cost is not None and opt.total_cost is not None
                    else None
                )
                delta_u = (
                    round(selected.risk_adjusted_utility - opt.risk_adjusted_utility, 6)
                    if selected.risk_adjusted_utility is not None and opt.risk_adjusted_utility is not None
                    else None
                )
                tradeoffs.append(
                    {
                        "compared_option_id": opt.option_id,
                        "compared_option_name": opt.name,
                        "delta_oriented_benefit": delta_eff,
                        "delta_total_cost": delta_cost,
                        "delta_risk_adjusted_utility": delta_u,
                        "summary": (
                            f"Compared to '{opt.name}': selected option changes oriented benefit by {delta_eff}, "
                            f"cost by {delta_cost}, and risk-adjusted utility by {delta_u}."
                        ),
                    }
                )

        return alternatives, tradeoffs
