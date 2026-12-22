"""Registry of Configurable Stage 13 Safety & Abstention Gates."""

from __future__ import annotations

from cif.schemas.abstention import DecisionGateDescriptor, GateCategory


class AbstentionGateRegistry:
    """Catalog of deterministic, auditable Stage 13 abstention gates across all four safety domains."""

    def __init__(self) -> None:
        self._gates: list[DecisionGateDescriptor] = [
            DecisionGateDescriptor(
                gate_id="gate_identification_sufficiency",
                category=GateCategory.IDENTIFICATION,
                display_name="Causal Identification Sufficiency Gate",
                trigger_condition="Stage 6 identification missing (when required), non-identifiable, or invalid adjustment set",
                default_threshold="is_identifiable == True",
                blocks_by_default=True,
                target_cif_stage=6,
            ),
            DecisionGateDescriptor(
                gate_id="gate_reliability_critical_failure",
                category=GateCategory.RELIABILITY,
                display_name="Stage 10 Reliability & Uncertainty Gate",
                trigger_condition="Stage 10 overall_status == 'unreliable' or critical reliability failure (positivity/ESS/shift)",
                default_threshold="overall_status != 'unreliable'",
                blocks_by_default=True,
                target_cif_stage=10,
            ),
            DecisionGateDescriptor(
                gate_id="gate_positivity_overlap_ess",
                category=GateCategory.RELIABILITY,
                display_name="Positivity, Overlap & Effective Sample Size Gate",
                trigger_condition="Stage 7 positivity violation or insufficient overlap/support across options",
                default_threshold="positivity_violation_detected == False",
                blocks_by_default=True,
                target_cif_stage=7,
            ),
            DecisionGateDescriptor(
                gate_id="gate_evidence_contradiction",
                category=GateCategory.EVIDENCE,
                display_name="Stage 11 Contradictory Evidence & Refutation Gate",
                trigger_condition="Stage 11 overall_status == 'contradictory_evidence' (failed placebo/negative-control or sign flip)",
                default_threshold="overall_status != 'contradictory_evidence'",
                blocks_by_default=True,
                target_cif_stage=11,
            ),
            DecisionGateDescriptor(
                gate_id="gate_evidence_sensitivity",
                category=GateCategory.EVIDENCE,
                display_name="Stage 11 Assumption Sensitivity Gate",
                trigger_condition="Stage 11 overall_status == 'sensitive_to_assumptions' or 'insufficient_evidence'",
                default_threshold="Caveat by default; blocks when block_on_sensitive_evidence=True",
                blocks_by_default=False,
                target_cif_stage=11,
            ),
            DecisionGateDescriptor(
                gate_id="gate_decision_feasibility",
                category=GateCategory.DECISION,
                display_name="Decision Constraint Feasibility Gate",
                trigger_condition="Stage 12 optimization has zero feasible options under budget/capacity/domain constraints",
                default_threshold="optimization.feasible == True",
                blocks_by_default=True,
                target_cif_stage=12,
            ),
            DecisionGateDescriptor(
                gate_id="gate_missing_decision_information",
                category=GateCategory.DECISION,
                display_name="Decision Completeness & Cost/Effect Availability Gate",
                trigger_condition="Missing causal effect estimates for candidate options or missing required cost/utility definition",
                default_threshold="All non-baseline options have causal estimates (and costs if required)",
                blocks_by_default=True,
                target_cif_stage=12,
            ),
            DecisionGateDescriptor(
                gate_id="gate_decision_safety_harm_applicability",
                category=GateCategory.DECISION,
                display_name="Safety, Harm, Population Applicability & Excessive Uncertainty Gate",
                trigger_condition="Unacceptable expected harm, domain prohibition, population mismatch, or excessive uncertainty",
                default_threshold="harm <= max_acceptable_harm & population_applicable == True",
                blocks_by_default=True,
                target_cif_stage=12,
            ),
        ]

    def list_gates(self) -> list[DecisionGateDescriptor]:
        return list(self._gates)
