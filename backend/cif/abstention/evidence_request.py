"""Structured Evidence Request Generator for Stage 13 Abstention (Section 6.4)."""

from __future__ import annotations

import uuid

from cif.schemas.abstention import (
    DecisionGateEvaluation,
    EvidenceRequestItem,
)


class EvidenceRequestGenerator:
    """Produces actionable, prioritized evidence requests mapped to specific CIF stages."""

    @staticmethod
    def generate(gates: list[DecisionGateEvaluation]) -> list[EvidenceRequestItem]:
        requests: list[EvidenceRequestItem] = []

        for g in gates:
            if g.evaluation_status == "passed":
                continue

            req_id = f"evreq-{uuid.uuid4().hex[:8]}"
            is_blocking = g.blocks_recommendation
            priority = "high" if is_blocking else "medium"

            if g.gate_id == "gate_identification_sufficiency":
                requests.append(
                    EvidenceRequestItem(
                        request_id=req_id,
                        missing_evidence="Validated causal graph orientation or valid identification strategy (backdoor/frontdoor/IV).",
                        why_it_matters="Unidentified causal queries cannot separate causal intervention effects from confounding bias.",
                        affected_gate_or_assumption=g.gate_id,
                        required_data_or_validation=(
                            "Validate candidate graph edges with domain experts, supply temporal/domain constraints "
                            "in Stage 4, or collect data for an identified frontdoor/IV design."
                        ),
                        target_cif_stage=6,
                        could_change_decision=True,
                        non_guarantee_note=(
                            "Collecting more observational rows alone will NOT make a structurally non-identifiable "
                            "causal query identifiable without valid structural knowledge or experimental assignment."
                        ),
                        priority=priority,
                    )
                )
            elif g.gate_id in ("gate_reliability_critical_failure", "gate_positivity_overlap_ess"):
                requests.append(
                    EvidenceRequestItem(
                        request_id=req_id,
                        missing_evidence="Improved covariate overlap, higher effective sample size, or updated non-shifted cohort data.",
                        why_it_matters="Positivity violations and low ESS cause extreme variance and model extrapolation.",
                        affected_gate_or_assumption=g.gate_id,
                        required_data_or_validation=(
                            "Obtain additional treated and control observations in poorly supported covariate regions, "
                            "re-verify data quality in Stage 2, and re-run Stage 7 & Stage 10 diagnostics."
                        ),
                        target_cif_stage=10 if g.gate_id == "gate_reliability_critical_failure" else 7,
                        could_change_decision=True,
                        priority=priority,
                    )
                )
            elif g.gate_id in ("gate_evidence_contradiction", "gate_evidence_sensitivity"):
                requests.append(
                    EvidenceRequestItem(
                        request_id=req_id,
                        missing_evidence="Resolution of refutation/negative-control failure or stronger confounding sensitivity evidence.",
                        why_it_matters="Contradictory refutation or sign flips indicate likely residual confounding or misspecification.",
                        affected_gate_or_assumption=g.gate_id,
                        required_data_or_validation=(
                            "Collect validated negative-control outcomes, measure additional confounders, and re-run "
                            "Stage 11 refutation and sensitivity checks."
                        ),
                        target_cif_stage=11,
                        could_change_decision=True,
                        priority=priority,
                    )
                )
            elif g.gate_id == "gate_decision_feasibility":
                requests.append(
                    EvidenceRequestItem(
                        request_id=req_id,
                        missing_evidence="Feasible candidate interventions or stakeholder review of budget/capacity/domain constraints.",
                        why_it_matters="No evaluated intervention satisfies all declared operational and safety constraints.",
                        affected_gate_or_assumption=g.gate_id,
                        required_data_or_validation=(
                            "Identify lower-cost or lower-harm intervention alternatives, or explicitly review "
                            "operational constraints with decision stakeholders in Stage 12."
                        ),
                        target_cif_stage=12,
                        could_change_decision=True,
                        priority="high",
                    )
                )
            elif g.gate_id == "gate_missing_decision_information":
                requests.append(
                    EvidenceRequestItem(
                        request_id=req_id,
                        missing_evidence="Missing causal effect estimates or required explicit intervention costs.",
                        why_it_matters="Incomplete benefit or cost data prevents valid cross-option comparison without fabrication.",
                        affected_gate_or_assumption=g.gate_id,
                        required_data_or_validation=(
                            "Run Stage 7/8 causal estimation for all candidate options and supply measured or "
                            "explicitly tagged cost estimates in Stage 12."
                        ),
                        target_cif_stage=12,
                        could_change_decision=True,
                        priority=priority,
                    )
                )
            elif g.gate_id == "gate_decision_safety_harm_applicability":
                requests.append(
                    EvidenceRequestItem(
                        request_id=req_id,
                        missing_evidence="Population-specific safety, harm, or external-validity transportability evidence.",
                        why_it_matters="Effects estimated on a mismatched population or with excessive harm/uncertainty are unsafe to recommend.",
                        affected_gate_or_assumption=g.gate_id,
                        required_data_or_validation=(
                            "Collect representative target-population observations, tighten effect uncertainty, "
                            "or verify harm bounds before re-evaluating Stage 12 & Stage 13."
                        ),
                        target_cif_stage=1,
                        could_change_decision=True,
                        priority=priority,
                    )
                )

        return requests
