"""Stage 14 Recommendation Generator assembling evidence-linked, trade-off-explained recommendations."""

from __future__ import annotations

import time
import uuid

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.evidence_check.service import EvidenceCheckService
from cif.explainability.service import ExplainabilityService
from cif.recommendations.evidence_linker import EvidenceLinker
from cif.recommendations.explanation_builder import RecommendationExplanationBuilder
from cif.recommendations.provenance import RecommendationProvenanceBuilder
from cif.recommendations.recommendation_validator import RecommendationOutputValidator
from cif.recommendations.tradeoff_analyzer import TradeoffAnalyzer
from cif.reliability.service import ReliabilityService
from cif.schemas.abstention import AbstentionResultRecord, AbstentionStatus
from cif.schemas.decision_intelligence import DecisionResultRecord
from cif.schemas.recommendations import (
    RecommendationGenerateRequest,
    RecommendationResultRecord,
    RecommendationStatus,
)


class RecommendationGenerator:
    """Assembles a complete, auditable Stage 14 recommendation after Stage 13 clearance."""

    @staticmethod
    def generate(
        request: RecommendationGenerateRequest,
        *,
        decision: DecisionResultRecord,
        abstention: AbstentionResultRecord,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        explainability_service: ExplainabilityService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
        started_at: float,
    ) -> RecommendationResultRecord:
        selected = next(
            o for o in decision.evaluated_options if o.option_id == decision.preferred_option_id
        )
        links, refs = EvidenceLinker.link(
            decision=decision,
            abstention=abstention,
            explainability_id=request.explainability_id,
            identification_service=identification_service,
            estimation_service=estimation_service,
            counterfactual_service=counterfactual_service,
            explainability_service=explainability_service,
            reliability_service=reliability_service,
            evidence_service=evidence_service,
        )
        alternatives, tradeoffs = TradeoffAnalyzer.build_alternatives_and_tradeoffs(decision, selected)
        explanation = RecommendationExplanationBuilder.build(
            decision=decision,
            abstention=abstention,
            selected=selected,
            alternatives=alternatives,
            tradeoffs=tradeoffs,
            evidence_links=links,
        )

        rec_status = (
            RecommendationStatus.RECOMMENDED_WITH_CAVEATS
            if abstention.status == AbstentionStatus.RECOMMENDATION_PERMITTED_WITH_CAVEATS
            or abstention.caveats
            else RecommendationStatus.RECOMMENDED
        )
        effect_ci = (
            [selected.effect_ci_lower, selected.effect_ci_upper]
            if selected.effect_ci_lower is not None and selected.effect_ci_upper is not None
            else None
        )

        record = RecommendationResultRecord(
            recommendation_id=f"rec-{uuid.uuid4().hex[:8]}",
            decision_id=decision.decision_id,
            decision_problem_id=decision.decision_problem_id,
            abstention_id=abstention.abstention_id,
            domain_type=decision.domain_type,
            status=rec_status,
            epistemic_status=abstention.epistemic_status,
            selected_option_id=selected.option_id,
            selected_option_name=selected.name,
            selected_intervention_variable=selected.intervention_variable,
            selected_intervention_value=selected.intervention_value,
            is_baseline_selected=selected.is_baseline,
            expected_outcome=selected.expected_outcome,
            baseline_outcome=selected.baseline_outcome,
            estimated_causal_effect=selected.estimated_effect,
            effect_ci=effect_ci,
            expected_utility=selected.risk_adjusted_utility,
            cost_benefit_summary={
                "direct_cost": selected.direct_cost,
                "indirect_cost": selected.indirect_cost,
                "total_cost": selected.total_cost,
                "cost_source": selected.cost_source.value,
                "net_benefit": selected.net_benefit,
                "incremental_net_benefit": selected.incremental_net_benefit,
                "cost_per_unit_improvement": selected.cost_per_unit_improvement,
            },
            uncertainty_summary={
                "effect_standard_error": selected.effect_standard_error,
                "effect_ci": effect_ci,
                "utility_ci": (
                    [selected.utility_ci_lower, selected.utility_ci_upper]
                    if selected.utility_ci_lower is not None and selected.utility_ci_upper is not None
                    else None
                ),
            },
            risk_assessment=decision.risk_summary,
            evidence_quality_summary={
                "abstention_status": abstention.status.value,
                "gates_passed": abstention.diagnostics.passed_gates_count,
                "gates_warning": abstention.diagnostics.warning_gates_count,
                "missing_upstream_artifacts": abstention.diagnostics.missing_upstream_artifacts,
            },
            alternatives=alternatives,
            tradeoffs=tradeoffs,
            explanation=explanation,
            assumptions=list(decision.assumptions),
            applicability=(
                f"Target population: {decision.target_population}. "
                f"Population matches source study: {selected.population_applicable}. "
                f"Decision horizon: {decision.decision_horizon}."
            ),
            limitations=list(
                dict.fromkeys(
                    [
                        *decision.limitations,
                        "Recommendation is conditioned on declared causal assumptions and explicit stakeholder utility weights.",
                        "Not professional, medical, legal, or financial advice; requires human sign-off.",
                    ]
                )
            ),
            caveats=list(abstention.caveats),
            human_review_required=True,
            source_artifact_references=refs,
            provenance=RecommendationProvenanceBuilder.build(request, refs),
            library_versions=RecommendationProvenanceBuilder.library_versions(),
            execution_duration_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
        )
        RecommendationOutputValidator.assert_valid_output(record)
        return record
