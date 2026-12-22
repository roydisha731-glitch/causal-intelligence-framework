"""Stage 13 Decision Feasibility, Missing Information, Harm, Applicability & Uncertainty Risk Gates."""

from __future__ import annotations

from cif.schemas.abstention import (
    AbstentionThresholdsConfig,
    DecisionGateEvaluation,
    GateCategory,
)
from cif.schemas.decision_intelligence import DecisionResultRecord


class RiskGateEvaluator:
    """Evaluates Stage 12 decision feasibility, completeness, harm, applicability, and uncertainty."""

    @staticmethod
    def evaluate(
        decision: DecisionResultRecord | None,
        thresholds: AbstentionThresholdsConfig,
    ) -> list[DecisionGateEvaluation]:
        if decision is None:
            return []

        gates: list[DecisionGateEvaluation] = []

        # 1. Decision constraint feasibility gate
        if not decision.optimization.feasible or decision.preferred_option_id is None:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_decision_feasibility",
                    gate_category=GateCategory.DECISION,
                    trigger_condition="At least one candidate option must satisfy all active constraints",
                    threshold="optimization.feasible == True",
                    observed_value=f"feasible_options={decision.diagnostics.feasible_options_count}",
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation=(
                        decision.optimization.infeasibility_reason
                        or "Decision problem has zero feasible options under declared constraints."
                    ),
                    provenance=[decision.decision_id],
                )
            )
        else:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_decision_feasibility",
                    gate_category=GateCategory.DECISION,
                    trigger_condition="At least one candidate option must satisfy all active constraints",
                    threshold="optimization.feasible == True",
                    observed_value=f"feasible_options={decision.diagnostics.feasible_options_count}, top={decision.preferred_option_id}",
                    severity="info",
                    evaluation_status="passed",
                    blocks_recommendation=False,
                    explanation=f"Decision optimization found feasible top option '{decision.preferred_option_id}'.",
                    provenance=[decision.decision_id],
                )
            )

        # 2. Missing decision information (missing causal effects or required missing costs)
        missing_causal = decision.diagnostics.missing_causal_evidence_options
        missing_costs = decision.diagnostics.missing_cost_options
        cfg = decision.configuration or {}
        util_cfg = cfg.get("utility", {}) if isinstance(cfg, dict) else {}
        costs_required = bool(
            thresholds.block_on_missing_costs
            or util_cfg.get("require_explicit_costs")
            or util_cfg.get("utility_type") == "cost_benefit"
        )
        missing_blocks = bool(missing_causal) or (costs_required and bool(missing_costs))
        if missing_blocks:
            reasons: list[str] = []
            if missing_causal:
                reasons.append(f"missing causal effect estimates for {missing_causal}")
            if costs_required and missing_costs:
                reasons.append(f"missing required explicit costs for {missing_costs}")
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_missing_decision_information",
                    gate_category=GateCategory.DECISION,
                    trigger_condition="All candidate interventions must have causal evidence and required costs",
                    threshold="No missing causal estimates or required costs",
                    observed_value="; ".join(reasons),
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation="Abstaining due to missing essential decision information: " + "; ".join(reasons) + ".",
                    provenance=[decision.decision_id],
                )
            )
        else:
            has_cost_warn = bool(missing_costs)
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_missing_decision_information",
                    gate_category=GateCategory.DECISION,
                    trigger_condition="All candidate interventions must have causal evidence and required costs",
                    threshold="No missing causal estimates or required costs",
                    observed_value=f"missing_causal=0, missing_optional_costs={len(missing_costs)}",
                    severity="warning" if has_cost_warn else "info",
                    evaluation_status="warning" if has_cost_warn else "passed",
                    blocks_recommendation=False,
                    explanation=(
                        "All non-baseline options have causal effect estimates."
                        + (f" Optional costs unavailable for {missing_costs}." if has_cost_warn else "")
                    ),
                    provenance=[decision.decision_id],
                )
            )

        # 3. Safety, harm, population applicability, extrapolation, and excessive uncertainty gate
        selected = next(
            (o for o in decision.evaluated_options if o.option_id == decision.preferred_option_id),
            None,
        )
        safety_blocks: list[str] = []
        safety_warnings: list[str] = []

        if selected is not None:
            if (
                thresholds.max_acceptable_harm is not None
                and selected.expected_harm is not None
                and selected.expected_harm > thresholds.max_acceptable_harm
            ):
                safety_blocks.append(
                    f"Selected option '{selected.option_id}' expected harm ({selected.expected_harm}) "
                    f"exceeds Stage 13 max_acceptable_harm ({thresholds.max_acceptable_harm})."
                )
            if not selected.population_applicable:
                msg = (
                    f"Selected option '{selected.option_id}' flagged population mismatch "
                    "(source study cohort does not match target decision population)."
                )
                if thresholds.block_on_population_mismatch:
                    safety_blocks.append(msg)
                else:
                    safety_warnings.append(msg)
            if selected.extrapolation_detected:
                msg = f"Selected option '{selected.option_id}' relies on extrapolated support."
                if thresholds.block_on_extrapolation:
                    safety_blocks.append(msg)
                else:
                    safety_warnings.append(msg)
            if (
                thresholds.max_uncertainty_to_effect_ratio is not None
                and not selected.is_baseline
                and selected.effect_standard_error is not None
                and selected.estimated_effect is not None
            ):
                ratio = selected.effect_standard_error / max(abs(selected.estimated_effect), 1e-6)
                if ratio > thresholds.max_uncertainty_to_effect_ratio:
                    safety_blocks.append(
                        f"Selected option '{selected.option_id}' has excessive uncertainty "
                        f"(SE/|effect|={ratio:.2f} > threshold {thresholds.max_uncertainty_to_effect_ratio:.2f})."
                    )

        if safety_blocks:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_decision_safety_harm_applicability",
                    gate_category=GateCategory.DECISION,
                    trigger_condition="Selected option must satisfy harm, applicability, support, and uncertainty bounds",
                    threshold="No unsafe harm, population mismatch, or excessive uncertainty violations",
                    observed_value="; ".join(safety_blocks),
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation="Unsafe or inapplicable decision blocked: " + " ".join(safety_blocks),
                    provenance=[decision.decision_id],
                )
            )
        else:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_decision_safety_harm_applicability",
                    gate_category=GateCategory.DECISION,
                    trigger_condition="Selected option must satisfy harm, applicability, support, and uncertainty bounds",
                    threshold="No unsafe harm, population mismatch, or excessive uncertainty violations",
                    observed_value="passed" if not safety_warnings else "; ".join(safety_warnings),
                    severity="warning" if safety_warnings else "info",
                    evaluation_status="warning" if safety_warnings else "passed",
                    blocks_recommendation=False,
                    explanation=(
                        "No critical harm or applicability blocks triggered."
                        + (" Caveats: " + " ".join(safety_warnings) if safety_warnings else "")
                    ),
                    provenance=[decision.decision_id],
                )
            )

        return gates
