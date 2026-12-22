"""Stage 13 Identification and Evidence Sufficiency Gate Evaluators."""

from __future__ import annotations

from cif.schemas.abstention import (
    AbstentionThresholdsConfig,
    DecisionGateEvaluation,
    GateCategory,
)
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.evidence import EvidenceResultRecord, EvidenceStatus


class EvidenceSufficiencyEvaluator:
    """Evaluates Stage 6 identification sufficiency and Stage 11 evidence/robustness gates."""

    @staticmethod
    def evaluate_identification_gate(
        identification: IdentificationResultRecord | None,
        thresholds: AbstentionThresholdsConfig,
    ) -> DecisionGateEvaluation:
        if identification is None:
            blocks = thresholds.require_identification_artifact
            return DecisionGateEvaluation(
                gate_id="gate_identification_sufficiency",
                gate_category=GateCategory.IDENTIFICATION,
                trigger_condition="Stage 6 identification artifact must be present and identifiable",
                threshold="is_identifiable == True",
                observed_value="missing_identification_artifact",
                severity="critical" if blocks else "warning",
                evaluation_status="failed" if blocks else "not_evaluable",
                blocks_recommendation=blocks,
                explanation=(
                    "No Stage 6 causal identification artifact was linked; CIF cannot verify graphical "
                    "identifiability or adjustment-set validity."
                ),
                provenance=[],
            )

        if not identification.is_identifiable:
            return DecisionGateEvaluation(
                gate_id="gate_identification_sufficiency",
                gate_category=GateCategory.IDENTIFICATION,
                trigger_condition="Stage 6 causal query must be identifiable under declared assumptions",
                threshold="is_identifiable == True",
                observed_value=f"status={identification.status.value}",
                severity="critical",
                evaluation_status="failed",
                blocks_recommendation=True,
                explanation=(
                    f"Causal query ({identification.treatment} -> {identification.outcome}) is NOT identified "
                    f"(status='{identification.status.value}'); Stage 13 refuses to permit causal recommendations."
                ),
                provenance=[identification.identification_id],
            )

        caveat_note = (
            " Identifiable under stated assumptions on an unvalidated candidate graph."
            if not identification.graph_is_validated_causal_model
            else " Graph independently marked validated."
        )
        return DecisionGateEvaluation(
            gate_id="gate_identification_sufficiency",
            gate_category=GateCategory.IDENTIFICATION,
            trigger_condition="Stage 6 causal query must be identifiable under declared assumptions",
            threshold="is_identifiable == True",
            observed_value=f"identifiable (method={identification.method.value}, adj={identification.recommended_adjustment_set})",
            severity="info" if identification.graph_is_validated_causal_model else "warning",
            evaluation_status="passed" if identification.graph_is_validated_causal_model else "warning",
            blocks_recommendation=False,
            explanation=f"Causal effect is graphically identified via {identification.method.value}.{caveat_note}",
            provenance=[identification.identification_id],
        )

    @staticmethod
    def evaluate_evidence_gates(
        evidence: EvidenceResultRecord | None,
        thresholds: AbstentionThresholdsConfig,
    ) -> list[DecisionGateEvaluation]:
        if evidence is None:
            blocks = thresholds.require_evidence_artifact
            return [
                DecisionGateEvaluation(
                    gate_id="gate_evidence_contradiction",
                    gate_category=GateCategory.EVIDENCE,
                    trigger_condition="Stage 11 evidence and robustness check must not show contradictory evidence",
                    threshold="overall_status != 'contradictory_evidence'",
                    observed_value="missing_evidence_artifact",
                    severity="critical" if blocks else "warning",
                    evaluation_status="failed" if blocks else "not_evaluable",
                    blocks_recommendation=blocks,
                    explanation=(
                        "Stage 11 evidence & robustness check artifact was not supplied; missing evidence "
                        "is NEVER treated as positive robustness evidence."
                    ),
                    provenance=[],
                )
            ]

        gates: list[DecisionGateEvaluation] = []
        st = evidence.overall_status
        if st == EvidenceStatus.CONTRADICTORY_EVIDENCE:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_evidence_contradiction",
                    gate_category=GateCategory.EVIDENCE,
                    trigger_condition="No contradictory refutation, negative-control, sign-flip, or propagated reliability failure",
                    threshold="overall_status != 'contradictory_evidence'",
                    observed_value=st.value,
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation=(
                        f"Stage 11 evidence '{evidence.evidence_id}' reported CONTRADICTORY_EVIDENCE: "
                        f"{evidence.summary}"
                    ),
                    provenance=[evidence.evidence_id],
                )
            )
        else:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_evidence_contradiction",
                    gate_category=GateCategory.EVIDENCE,
                    trigger_condition="No contradictory refutation or sign-flip evidence",
                    threshold="overall_status != 'contradictory_evidence'",
                    observed_value=st.value,
                    severity="info",
                    evaluation_status="passed",
                    blocks_recommendation=False,
                    explanation=f"Stage 11 evidence '{evidence.evidence_id}' did not detect contradictory evidence.",
                    provenance=[evidence.evidence_id],
                )
            )

        if st in (EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS, EvidenceStatus.INSUFFICIENT_EVIDENCE, EvidenceStatus.NOT_EVALUABLE):
            blocks_sens = thresholds.block_on_sensitive_evidence or st == EvidenceStatus.NOT_EVALUABLE
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_evidence_sensitivity",
                    gate_category=GateCategory.EVIDENCE,
                    trigger_condition="Robustness across tested assumptions and specifications",
                    threshold="overall_status in ('supports_robustness_within_scope', 'supports_with_caveats')",
                    observed_value=st.value,
                    severity="critical" if blocks_sens else "warning",
                    evaluation_status="failed" if blocks_sens else "warning",
                    blocks_recommendation=blocks_sens,
                    explanation=(
                        f"Stage 11 evidence '{evidence.evidence_id}' reported '{st.value}': {evidence.summary}"
                    ),
                    provenance=[evidence.evidence_id],
                )
            )
        else:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_evidence_sensitivity",
                    gate_category=GateCategory.EVIDENCE,
                    trigger_condition="Robustness across tested assumptions and specifications",
                    threshold="overall_status in ('supports_robustness_within_scope', 'supports_with_caveats')",
                    observed_value=st.value,
                    severity="info" if st == EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE else "warning",
                    evaluation_status="passed" if st == EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE else "warning",
                    blocks_recommendation=False,
                    explanation=(
                        f"Stage 11 robustness check status='{st.value}' "
                        f"(missing dimensions: {evidence.diagnostics.dimensions_missing or 'none'})."
                    ),
                    provenance=[evidence.evidence_id],
                )
            )
        return gates
