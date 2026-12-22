"""Stage 13 Reliability, Positivity, Overlap, ESS, and Distribution-Shift Gates."""

from __future__ import annotations

from cif.schemas.abstention import (
    AbstentionThresholdsConfig,
    DecisionGateEvaluation,
    GateCategory,
)
from cif.schemas.causal_estimation import EstimationResultRecord, EstimationStatus
from cif.schemas.reliability import ReliabilityGateStatus, ReliabilityResultRecord


class ReliabilityGateEvaluator:
    """Consumes Stage 7 & Stage 10 artifacts without allowing favorable metrics to mask critical failures."""

    @staticmethod
    def evaluate(
        reliability: ReliabilityResultRecord | None,
        estimations: list[EstimationResultRecord],
        thresholds: AbstentionThresholdsConfig,
    ) -> list[DecisionGateEvaluation]:
        gates: list[DecisionGateEvaluation] = []

        # 1. Stage 10 Reliability gate
        if reliability is None:
            blocks = thresholds.require_reliability_artifact
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_reliability_critical_failure",
                    gate_category=GateCategory.RELIABILITY,
                    trigger_condition="Stage 10 reliability evaluation must not report critical failure ('unreliable')",
                    threshold="overall_status != 'unreliable'",
                    observed_value="missing_reliability_artifact",
                    severity="critical" if blocks else "warning",
                    evaluation_status="failed" if blocks else "not_evaluable",
                    blocks_recommendation=blocks,
                    explanation=(
                        "Stage 10 reliability artifact was not supplied; reliability remains unverified "
                        "(missing reliability never counts as passing)."
                    ),
                    provenance=[],
                )
            )
        elif reliability.overall_status == ReliabilityGateStatus.UNRELIABLE:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_reliability_critical_failure",
                    gate_category=GateCategory.RELIABILITY,
                    trigger_condition="Stage 10 reliability evaluation must not report 'unreliable'",
                    threshold="overall_status != 'unreliable'",
                    observed_value=f"unreliable (critical_failures={reliability.diagnostics.critical_failure_count})",
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation=(
                        f"Critical Stage 10 reliability failure in '{reliability.reliability_id}': "
                        f"{reliability.summary}. Recommendations are strictly blocked."
                    ),
                    provenance=[reliability.reliability_id],
                )
            )
        elif reliability.overall_status in (
            ReliabilityGateStatus.INSUFFICIENT_EVIDENCE,
            ReliabilityGateStatus.NOT_EVALUABLE,
        ):
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_reliability_critical_failure",
                    gate_category=GateCategory.RELIABILITY,
                    trigger_condition="Stage 10 reliability evaluation sufficiency",
                    threshold="overall_status in ('reliable_within_evaluated_scope', 'reliable_with_caveats')",
                    observed_value=reliability.overall_status.value,
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation=(
                        f"Stage 10 reliability '{reliability.reliability_id}' returned '{reliability.overall_status.value}'; "
                        "insufficient reliability evidence to permit recommendation."
                    ),
                    provenance=[reliability.reliability_id],
                )
            )
        else:
            is_caveat = reliability.overall_status == ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_reliability_critical_failure",
                    gate_category=GateCategory.RELIABILITY,
                    trigger_condition="Stage 10 reliability evaluation must not report critical failure",
                    threshold="overall_status != 'unreliable'",
                    observed_value=reliability.overall_status.value,
                    severity="warning" if is_caveat else "info",
                    evaluation_status="warning" if is_caveat else "passed",
                    blocks_recommendation=False,
                    explanation=f"Stage 10 reliability '{reliability.reliability_id}' passed with status='{reliability.overall_status.value}'.",
                    provenance=[reliability.reliability_id],
                )
            )

        # 2. Direct Stage 7 positivity, overlap & estimation completion check
        failed_ests: list[str] = []
        positivity_ests: list[str] = []
        est_ids = [e.estimation_id for e in estimations]
        for est in estimations:
            if est.status != EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS:
                failed_ests.append(est.estimation_id)
            if est.diagnostics.propensity_overlap.positivity_adequate is False:
                positivity_ests.append(est.estimation_id)

        if failed_ests or positivity_ests:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_positivity_overlap_ess",
                    gate_category=GateCategory.RELIABILITY,
                    trigger_condition="All linked Stage 7 estimators must succeed without severe positivity violation",
                    threshold="positivity_violation_detected == False & estimation completed",
                    observed_value=f"failed={failed_ests}, positivity_violations={positivity_ests}",
                    severity="critical",
                    evaluation_status="failed",
                    blocks_recommendation=True,
                    explanation=(
                        "Linked Stage 7 causal estimation reported estimation failure or severe positivity/overlap violation."
                    ),
                    provenance=est_ids,
                )
            )
        elif estimations:
            gates.append(
                DecisionGateEvaluation(
                    gate_id="gate_positivity_overlap_ess",
                    gate_category=GateCategory.RELIABILITY,
                    trigger_condition="Stage 7 positivity & estimation completion",
                    threshold="positivity_violation_detected == False",
                    observed_value=f"{len(estimations)} estimation(s) completed without severe positivity violation",
                    severity="info",
                    evaluation_status="passed",
                    blocks_recommendation=False,
                    explanation="All linked Stage 7 causal estimations completed without severe positivity violation.",
                    provenance=est_ids,
                )
            )

        return gates
