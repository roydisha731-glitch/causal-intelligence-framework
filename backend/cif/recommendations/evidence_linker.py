"""Upstream Evidence Linker connecting Stage 14 recommendations to exact Stage 4-13 artifacts."""

from __future__ import annotations

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.counterfactual_engine.service import CounterfactualInterventionService
from cif.evidence_check.service import EvidenceCheckService
from cif.explainability.service import ExplainabilityService
from cif.reliability.service import ReliabilityService
from cif.schemas.abstention import AbstentionResultRecord
from cif.schemas.decision_intelligence import DecisionResultRecord
from cif.schemas.recommendations import EvidenceLinkEntry


class EvidenceLinker:
    """Resolves exact persisted upstream artifact links without inventing unsupported claims."""

    @staticmethod
    def link(
        *,
        decision: DecisionResultRecord,
        abstention: AbstentionResultRecord,
        explainability_id: str | None,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        counterfactual_service: CounterfactualInterventionService,
        explainability_service: ExplainabilityService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
    ) -> tuple[list[EvidenceLinkEntry], dict[str, object]]:
        links: list[EvidenceLinkEntry] = []
        refs: dict[str, object] = {
            "dataset_id": decision.dataset_id,
            "graph_id": decision.graph_id,
            "scm_id": decision.scm_id,
            "identification_id": decision.identification_id,
            "estimation_ids": list(decision.estimation_ids),
            "counterfactual_run_ids": list(decision.counterfactual_run_ids),
            "explainability_id": explainability_id or decision.explainability_id,
            "reliability_id": decision.reliability_id or abstention.reliability_id,
            "evidence_id": decision.evidence_id or abstention.evidence_id,
            "decision_id": decision.decision_id,
            "abstention_id": abstention.abstention_id,
        }

        if decision.graph_id:
            links.append(
                EvidenceLinkEntry(
                    stage_number=4,
                    stage_name="Causal Knowledge & Discovery / Candidate Graph",
                    artifact_id=decision.graph_id,
                    evidence_category="causal_graph_structural",
                    summary_contribution="Supplies candidate causal graph structure (candidate, not experimentally validated).",
                )
            )

        if decision.identification_id:
            ident = identification_service.get_result(decision.identification_id)
            links.append(
                EvidenceLinkEntry(
                    stage_number=6,
                    stage_name="Causal Identification",
                    artifact_id=ident.identification_id,
                    evidence_category="causal_identification",
                    summary_contribution=(
                        f"Status='{ident.status.value}', method='{ident.method.value}', "
                        f"recommended_adjustment_set={ident.recommended_adjustment_set}."
                    ),
                )
            )

        for eid in decision.estimation_ids:
            est = estimation_service.get_result(eid)
            links.append(
                EvidenceLinkEntry(
                    stage_number=7,
                    stage_name="Causal Effect Estimation",
                    artifact_id=est.estimation_id,
                    evidence_category="causal_effect_estimation",
                    summary_contribution=(
                        f"Estimator='{est.estimator.value}', ATE={est.ate.estimate}, "
                        f"SE={est.ate.standard_error}, CI=[{est.ate.ci_lower}, {est.ate.ci_upper}]."
                    ),
                )
            )

        for cf_id in decision.counterfactual_run_ids:
            run = counterfactual_service.get_run(cf_id)
            links.append(
                EvidenceLinkEntry(
                    stage_number=8,
                    stage_name="Counterfactual & Intervention Engine",
                    artifact_id=run.run_id,
                    evidence_category="counterfactual_intervention",
                    summary_contribution=f"Run type='{run.run_type}', interventions={run.interventions}.",
                )
            )

        exp_id = explainability_id or decision.explainability_id
        if exp_id:
            exp = explainability_service.get_result(exp_id)
            links.append(
                EvidenceLinkEntry(
                    stage_number=9,
                    stage_name="Explainability Engine",
                    artifact_id=exp.explanation_id,
                    evidence_category="explainability",
                    summary_contribution=f"Explanation type='{exp.explanation_type.value}': {exp.summary}",
                )
            )

        rel_id = decision.reliability_id or abstention.reliability_id
        if rel_id:
            rel = reliability_service.get_result(rel_id)
            links.append(
                EvidenceLinkEntry(
                    stage_number=10,
                    stage_name="Reliability & Uncertainty Evaluation",
                    artifact_id=rel.reliability_id,
                    evidence_category="reliability_uncertainty",
                    summary_contribution=f"Overall status='{rel.overall_status.value}': {rel.summary}",
                )
            )

        ev_id = decision.evidence_id or abstention.evidence_id
        if ev_id:
            ev = evidence_service.get_result(ev_id)
            links.append(
                EvidenceLinkEntry(
                    stage_number=11,
                    stage_name="Evidence & Robustness Check",
                    artifact_id=ev.evidence_id,
                    evidence_category="evidence_robustness",
                    summary_contribution=f"Overall status='{ev.overall_status.value}': {ev.summary}",
                )
            )

        links.append(
            EvidenceLinkEntry(
                stage_number=12,
                stage_name="Decision Intelligence Engine",
                artifact_id=decision.decision_id,
                evidence_category="decision_utility",
                summary_contribution=decision.summary,
            )
        )
        links.append(
            EvidenceLinkEntry(
                stage_number=13,
                stage_name="Abstain / Request More Evidence",
                artifact_id=abstention.abstention_id,
                evidence_category="abstention_gate",
                summary_contribution=f"Gate status='{abstention.status.value}': {abstention.summary}",
            )
        )
        return links, refs
