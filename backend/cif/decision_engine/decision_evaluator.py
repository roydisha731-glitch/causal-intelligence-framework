"""Stage 12 Decision Evaluator orchestrating causal extraction, cost-benefit, utility, MCDA, constraints, and optimization."""

from __future__ import annotations

from typing import Any

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.decision_engine.constraint_manager import ConstraintManager
from cif.decision_engine.cost_benefit import CostBenefitAnalyzer
from cif.decision_engine.decision_models import extract_option_causal_evidence
from cif.decision_engine.decision_optimizer import DecisionOptimizer
from cif.decision_engine.intervention_comparator import InterventionComparator
from cif.decision_engine.multi_criteria import MCDAAnalyzer
from cif.decision_engine.risk_assessment import RiskAssessor
from cif.decision_engine.uncertainty_propagation import UncertaintyPropagator
from cif.decision_engine.utility import UtilityCalculator
from cif.domain_adapters import DomainAdapterRegistry
from cif.evidence_check.service import EvidenceCheckService
from cif.reliability.service import ReliabilityService
from cif.schemas.decision_intelligence import (
    DecisionMethodId,
    DecisionProblemRequest,
    EvaluatedOptionResult,
    OptimizationObjective,
    OptimizationSummary,
    WeightSensitivityEntry,
)


class DecisionEvaluator:
    """Evaluates all candidate decision options without bypassing upstream uncertainty or constraints."""

    def __init__(self) -> None:
        self.mcda_analyzer = MCDAAnalyzer()

    def evaluate_options(
        self,
        request: DecisionProblemRequest,
        *,
        domain_registry: DomainAdapterRegistry,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
    ) -> dict[str, Any]:
        evaluated: list[EvaluatedOptionResult] = []
        methods_used: list[DecisionMethodId] = []
        warnings: list[str] = []
        upstream_warnings: list[str] = []
        assumptions: list[str] = []

        # Collect upstream warnings (Stages 6, 10, 11) so they propagate transparently into Stage 12
        if request.identification_id:
            ident = identification_service.get_result(request.identification_id)
            if not ident.is_identifiable:
                upstream_warnings.append(
                    f"Stage 6 identification '{ident.identification_id}' is NOT identifiable ({ident.status.value})."
                )
            assumptions.extend([a.description for a in ident.identification_assumptions[:4]])

        if request.reliability_id:
            rel = reliability_service.get_result(request.reliability_id)
            if rel.overall_status.value in ("unreliable", "insufficient_evidence"):
                upstream_warnings.append(
                    f"Stage 10 reliability '{rel.reliability_id}' flagged status='{rel.overall_status.value}'."
                )
            upstream_warnings.extend(rel.warnings[:3])

        if request.evidence_id:
            ev = evidence_service.get_result(request.evidence_id)
            if ev.overall_status.value in ("contradictory_evidence", "sensitive_to_assumptions", "insufficient_evidence"):
                upstream_warnings.append(
                    f"Stage 11 evidence '{ev.evidence_id}' flagged status='{ev.overall_status.value}'."
                )
            upstream_warnings.extend(ev.warnings[:3])

        # Determine baseline net benefit first if a baseline option exists
        baseline_opt = next((o for o in request.options if o.is_baseline), None)
        baseline_net_benefit: float | None = None
        if baseline_opt is not None:
            b_cost, _ = CostBenefitAnalyzer.compute_total_cost(baseline_opt)
            if b_cost is not None and request.utility.monetary_value_per_outcome_unit is not None:
                baseline_net_benefit = round(-b_cost, 6)

        # Evaluate each candidate option
        cb_rows: list[dict[str, Any]] = []
        for opt in request.options:
            causal = extract_option_causal_evidence(
                opt,
                desired_direction=request.desired_direction,
                estimation_service=estimation_service,
                counterfactual_service=counterfactual_service,
            )
            total_cost, cost_source = CostBenefitAnalyzer.compute_total_cost(opt)
            ori_ci_lo, ori_ci_hi = UncertaintyPropagator.orient_ci(
                causal.ci_lower,
                causal.ci_upper,
                request.desired_direction,
            )
            cb = CostBenefitAnalyzer.compute_option_cost_benefit(
                oriented_benefit=causal.oriented_benefit,
                benefit_ci_lower=ori_ci_lo,
                benefit_ci_upper=ori_ci_hi,
                total_cost=total_cost,
                baseline_net_benefit=baseline_net_benefit,
                utility=request.utility,
            )
            exp_u, risk_adj_u = UtilityCalculator.compute_utility(
                oriented_benefit=causal.oriented_benefit,
                effect_se=causal.effect_se,
                total_cost=total_cost,
                expected_harm=opt.expected_harm,
                net_benefit=cb["net_benefit"],
                utility=request.utility,
            )
            u_ci_lo, u_ci_hi = UncertaintyPropagator.propagate_utility_ci(
                oriented_ci_lower=ori_ci_lo,
                oriented_ci_upper=ori_ci_hi,
                total_cost=total_cost,
                expected_harm=opt.expected_harm,
                utility=request.utility,
            )
            feasible, violations = ConstraintManager.evaluate_option_constraints(
                opt,
                oriented_benefit=causal.oriented_benefit,
                total_cost=total_cost,
                effect_se=causal.effect_se,
                request=request,
                domain_registry=domain_registry,
            )

            cb_rows.append({"option_id": opt.option_id, "total_cost": total_cost, "cost_source": cost_source.value})
            evaluated.append(
                EvaluatedOptionResult(
                    option_id=opt.option_id,
                    name=opt.name,
                    is_baseline=opt.is_baseline,
                    intervention_variable=opt.intervention_variable,
                    intervention_value=opt.intervention_value,
                    expected_outcome=causal.expected_outcome,
                    baseline_outcome=causal.baseline_outcome,
                    estimated_effect=causal.estimated_effect,
                    oriented_benefit=causal.oriented_benefit,
                    effect_estimand=causal.effect_estimand,
                    effect_standard_error=causal.effect_se,
                    effect_ci_lower=causal.ci_lower,
                    effect_ci_upper=causal.ci_upper,
                    direct_cost=opt.direct_cost,
                    indirect_cost=opt.indirect_cost,
                    total_cost=total_cost,
                    cost_source=cost_source,
                    expected_harm=opt.expected_harm,
                    harm_source=opt.harm_source,
                    net_benefit=cb["net_benefit"],
                    incremental_net_benefit=cb["incremental_net_benefit"],
                    net_benefit_ci_lower=cb["net_benefit_ci_lower"],
                    net_benefit_ci_upper=cb["net_benefit_ci_upper"],
                    cost_per_unit_improvement=cb["cost_per_unit_improvement"],
                    expected_utility=exp_u,
                    risk_adjusted_utility=risk_adj_u,
                    utility_ci_lower=u_ci_lo,
                    utility_ci_upper=u_ci_hi,
                    feasible=feasible,
                    constraint_violations=violations,
                    population_applicable=opt.population_matches_source_study,
                    extrapolation_detected=causal.extrapolation_detected,
                    support_warnings=causal.support_warnings,
                    source_artifact_ids=causal.source_artifact_ids,
                    assumptions=causal.assumptions,
                )
            )
            warnings.extend(causal.support_warnings)
            assumptions.extend(causal.assumptions)

        # Record utility / CB methods used
        if request.utility.utility_type == "linear":
            methods_used.append(DecisionMethodId.LINEAR_UTILITY)
        elif request.utility.utility_type == "cost_benefit":
            methods_used.append(DecisionMethodId.COST_BENEFIT_ANALYSIS)
        else:
            methods_used.append(DecisionMethodId.WEIGHTED_UTILITY)

        if any(r["total_cost"] is not None for r in cb_rows) and DecisionMethodId.COST_BENEFIT_ANALYSIS not in methods_used:
            methods_used.append(DecisionMethodId.COST_BENEFIT_ANALYSIS)

        # MCDA & weight sensitivity
        mcda_scores, mcda_contribs, weight_sens, mcda_summary = self.mcda_analyzer.evaluate_mcda(
            request.options, evaluated, request.utility
        )
        if mcda_summary.get("mcda_executed"):
            methods_used.append(DecisionMethodId.MCDA_WEIGHTED_SUM)
            for ev_opt in evaluated:
                ev_opt.mcda_score = mcda_scores.get(ev_opt.option_id)
                ev_opt.mcda_criterion_contributions = mcda_contribs.get(ev_opt.option_id, {})

        # Dominance & Ranking
        InterventionComparator.annotate_dominance(evaluated)
        use_mcda_rank = (
            request.utility.utility_type == "mcda"
            or request.optimization_objective == OptimizationObjective.MAXIMIZE_MCDA_SCORE
        ) and bool(mcda_summary.get("mcda_executed"))
        preferred_id, second_best_id = InterventionComparator.rank_options(evaluated, use_mcda=use_mcda_rank)

        # Constrained Optimization
        opt_summary: OptimizationSummary = DecisionOptimizer.optimize(evaluated, request)
        if request.optimization_objective == OptimizationObjective.MINIMIZE_EXPECTED_COST_UNDER_BENEFIT_CONSTRAINT:
            methods_used.append(DecisionMethodId.CONSTRAINED_COST_MINIMIZATION)
        elif request.optimization_objective == OptimizationObjective.MAXIMIZE_BENEFIT_UNDER_BUDGET_CONSTRAINT:
            methods_used.append(DecisionMethodId.CONSTRAINED_BENEFIT_MAXIMIZATION)
        else:
            methods_used.append(DecisionMethodId.CONSTRAINED_UTILITY_OPTIMIZATION)

        if opt_summary.feasible and opt_summary.selected_option_id:
            preferred_id = opt_summary.selected_option_id
        elif not opt_summary.feasible:
            preferred_id = None
            if opt_summary.infeasibility_reason:
                warnings.append(opt_summary.infeasibility_reason)

        risk_summary = RiskAssessor.assess(evaluated, request)
        cost_benefit_summary = CostBenefitAnalyzer.summarize_cost_benefit(cb_rows, request.utility)
        utility_doc = UtilityCalculator.document_utility(request.utility, request.desired_direction)

        # Deduplicate assumptions & warnings cleanly
        dedup_assumptions = list(dict.fromkeys(assumptions))
        dedup_warnings = list(dict.fromkeys([*upstream_warnings, *warnings]))

        return {
            "evaluated_options": evaluated,
            "methods_used": list(dict.fromkeys(methods_used)),
            "preferred_option_id": preferred_id,
            "second_best_option_id": second_best_id,
            "baseline_option_id": baseline_opt.option_id if baseline_opt else None,
            "utility_documentation": utility_doc,
            "cost_benefit_summary": cost_benefit_summary,
            "mcda_summary": mcda_summary,
            "weight_sensitivity": weight_sens,
            "optimization": opt_summary,
            "risk_summary": risk_summary,
            "assumptions": dedup_assumptions,
            "warnings": dedup_warnings,
            "upstream_warnings": upstream_warnings,
        }
