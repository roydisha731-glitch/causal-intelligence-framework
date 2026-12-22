"""10-Point Scientifically Precise Explanation Builder for Stage 14 Recommendations (Sections 7.2 & 7.4)."""

from __future__ import annotations

from cif.schemas.abstention import AbstentionResultRecord
from cif.schemas.decision_intelligence import DecisionResultRecord, EvaluatedOptionResult
from cif.schemas.recommendations import (
    EvidenceLinkEntry,
    RankedAlternativeEntry,
    RecommendationExplanation,
)


class RecommendationExplanationBuilder:
    """Constructs transparent 10-point explanations strictly separating causal evidence from utility/preference."""

    @staticmethod
    def build(
        *,
        decision: DecisionResultRecord,
        abstention: AbstentionResultRecord,
        selected: EvaluatedOptionResult,
        alternatives: list[RankedAlternativeEntry],
        tradeoffs: list[dict[str, object]],
        evidence_links: list[EvidenceLinkEntry],
    ) -> RecommendationExplanation:
        alt_names = ", ".join(f"{a.name} [{a.classification}]" for a in alternatives)
        ci_text = (
            f"[{selected.effect_ci_lower}, {selected.effect_ci_upper}]"
            if selected.effect_ci_lower is not None and selected.effect_ci_upper is not None
            else "unavailable"
        )
        u_ci_text = (
            f"[{selected.utility_ci_lower}, {selected.utility_ci_upper}]"
            if selected.utility_ci_lower is not None and selected.utility_ci_upper is not None
            else "unavailable"
        )

        # Extract Stage 10/11 summaries from actual links
        rel_links = [l.summary_contribution for l in evidence_links if l.stage_number == 10]
        ev_links = [l.summary_contribution for l in evidence_links if l.stage_number == 11]
        causal_links = [l.summary_contribution for l in evidence_links if l.stage_number in (6, 7, 8)]

        mcda_note = ""
        if selected.mcda_criterion_contributions:
            top_contribs = sorted(
                selected.mcda_criterion_contributions.items(), key=lambda x: x[1], reverse=True
            )
            mcda_note = " MCDA criterion contributions: " + ", ".join(
                f"{k}={v:.3f}" for k, v in top_contribs
            ) + "."

        change_triggers: list[str] = []
        if decision.diagnostics.ranking_sensitive_to_weights:
            change_triggers.append(
                "Changing explicit MCDA/stakeholder utility weights alters the top-ranked option."
            )
        if selected.utility_ci_lower is not None and selected.utility_ci_lower <= 0.0:
            change_triggers.append(
                "Statistical uncertainty interval for utility crosses zero; narrower intervals or new data could flip preference."
            )
        if decision.diagnostics.missing_cost_options:
            change_triggers.append(
                f"Supplying measured costs for options {decision.diagnostics.missing_cost_options} could change cost-benefit ranking."
            )
        change_triggers.append(
            "Violation of unmeasured-confounding, graph-orientation, or population-transportability assumptions would invalidate this ranking."
        )
        change_triggers.append(
            "Stage 15 monitoring detecting distribution shift or major outcome deviation triggers formal reassessment."
        )

        epistemic_sep = {
            "predictive_evidence": (
                "Associational predictive performance is NOT used as causal justification for this recommendation."
            ),
            "causal_evidence": " | ".join(causal_links) or "No Stage 6-8 causal links supplied.",
            "counterfactual_evidence": (
                "; ".join(l.summary_contribution for l in evidence_links if l.stage_number == 8)
                or "No Stage 8 counterfactual/intervention artifact linked."
            ),
            "robustness_evidence": " | ".join(ev_links) or "No Stage 11 evidence check artifact linked (missing != passing).",
            "decision_utility": (
                f"Expected utility={selected.expected_utility}, risk-adjusted utility={selected.risk_adjusted_utility}, "
                f"MCDA={selected.mcda_score}. Utility reflects explicit weights, NOT causal certainty."
            ),
            "human_preference": str(
                decision.utility_documentation.get("weight_justification", "Explicit caller-supplied weights.")
            ),
        }

        what_rec = (
            f"Within the declared decision problem '{decision.name}', CIF recommends '{selected.name}' "
            f"(option_id='{selected.option_id}', target_outcome='{decision.target_outcome}', "
            f"direction='{decision.desired_direction.value}') subject to mandatory human review."
        )
        why_highest = (
            f"Selected as the top feasible option under '{decision.optimization.objective.value}' "
            f"(objective_value={decision.optimization.objective_value}, oriented_benefit={selected.oriented_benefit}, "
            f"total_cost={selected.total_cost}, risk_adjusted_utility={selected.risk_adjusted_utility}).{mcda_note}"
        )

        audience = {
            "researcher": (
                f"Estimand: {selected.effect_estimand or 'N/A'} = {selected.estimated_effect} (SE={selected.effect_standard_error}, "
                f"CI={ci_text}). Stage 13 status='{abstention.status.value}'. Linked artifacts: "
                f"{[l.artifact_id for l in evidence_links]}."
            ),
            "domain_expert": (
                f"Candidate action '{selected.name}' shows estimated effect {selected.estimated_effect} on "
                f"'{decision.target_outcome}' for '{decision.target_population}', conditioned on "
                f"{len(decision.assumptions)} declared assumption(s) and {len(abstention.caveats)} caveat(s). "
                "Verify clinical/domain applicability before any action."
            ),
            "decision_maker": (
                f"Recommended option: '{selected.name}' (net_benefit={selected.net_benefit}, "
                f"total_cost={selected.total_cost}, utility={selected.risk_adjusted_utility}). "
                "Human approval is required; this is decision-support analysis, not automated advice."
            ),
        }

        return RecommendationExplanation(
            what_is_recommended=what_rec,
            alternatives_evaluated=f"Evaluated {len(alternatives)} option(s): {alt_names}.",
            why_selected_ranked_highest=why_highest,
            supporting_causal_findings=" | ".join(causal_links) or "No Stage 6-8 causal artifacts linked.",
            affecting_uncertainty_estimates=(
                f"Effect SE={selected.effect_standard_error}, Effect CI={ci_text}, Utility CI={u_ci_text}. "
                + ("Stage 10 reliability: " + " | ".join(rel_links) if rel_links else "Stage 10 reliability not linked.")
            ),
            supporting_or_weakening_robustness=(
                " | ".join(ev_links) if ev_links else "Stage 11 robustness check was not linked (unverified)."
            ),
            constraints_affecting_result=(
                "Active constraints: " + (", ".join(decision.optimization.active_constraints) or "none declared")
                + f". Feasible={len(decision.optimization.feasible_option_ids)}, Infeasible={len(decision.optimization.infeasible_option_ids)}."
            ),
            tradeoffs_considered=(
                " | ".join(str(t["summary"]) for t in tradeoffs)
                if tradeoffs
                else "No additional feasible alternatives available for pairwise trade-off comparison."
            ),
            unverified_assumptions=list(decision.assumptions) or [
                "Unmeasured confounding, structural graph correctness, and population transportability remain untestable from observational data alone."
            ],
            what_would_change_recommendation=change_triggers,
            epistemic_separation=epistemic_sep,
            evidence_links=evidence_links,
            audience_summaries=audience,
        )
