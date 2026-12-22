"""Counterfactual and Intervention Reliability Evaluator (Stage 10, Section 9).

Audits Stage 8 InterventionResultRecord (Rung 2) and CounterfactualResultRecord (Rung 3):
- Factual reconstruction error (for individual counterfactuals)
- Intervention support & out-of-range extrapolation
- Abduction identifiability & residual invariance assumptions
- Uncertainty availability
- Strict 4-way distinction:
  1. Observed factual outcomes
  2. Model-generated counterfactual outcomes
  3. Population-level intervention estimates
  4. Individual-level counterfactual estimates
"""

from __future__ import annotations

from typing import Any

from cif.schemas.counterfactual import (
    CounterfactualExecutionStatus,
    CounterfactualResultRecord,
    InterventionResultRecord,
    SCMModelRecord,
)
from cif.schemas.reliability import (
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class CounterfactualReliabilityEvaluator:
    """Evaluates reliability, support, extrapolation, and structural caveats of Stage 8 runs."""

    @staticmethod
    def evaluate(
        run: InterventionResultRecord | CounterfactualResultRecord,
        scm: SCMModelRecord,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], list[ReliabilityFinding], list[str]]:
        findings: list[ReliabilityFinding] = []
        warnings: list[str] = list(run.warnings)

        # 1. Execution status & SCM compatibility
        if run.status != CounterfactualExecutionStatus.COMPLETED_UNDER_ASSUMPTIONS:
            findings.append(
                ReliabilityFinding(
                    dimension="counterfactual_execution_status",
                    status=ReliabilityGateStatus.UNRELIABLE,
                    evidence={"run_id": run.run_id, "status": run.status.value},
                    threshold_or_criterion="Stage 8 run must complete under valid SCM assumptions",
                    reason=f"Stage 8 run '{run.run_id}' has status '{run.status.value}' and cannot be considered reliable.",
                    severity="critical",
                )
            )

        # 2. Intervention Support & Extrapolation
        extrap = run.diagnostics.extrapolation_detected
        out_of_range = [c.variable for c in run.diagnostics.support_checks if c.out_of_observed_range]
        out_of_core = [c.variable for c in run.diagnostics.support_checks if c.out_of_core_support and not c.out_of_observed_range]

        if out_of_range:
            sup_status = ReliabilityGateStatus.UNRELIABLE
            sup_sev = "critical"
            sup_reason = (
                f"Requested intervention extrapolates OUTSIDE observed dataset range for variable(s): "
                f"{', '.join(out_of_range)}. Linear SCM extrapolation beyond observed support is unreliable."
            )
            warnings.extend(run.diagnostics.extrapolation_warnings)
        elif out_of_core or extrap:
            sup_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            sup_sev = "warning"
            sup_reason = (
                f"Intervention falls in sparse tail support (outside [p05, p95]) for: "
                f"{', '.join(out_of_core) or 'intervened variable(s)'}."
            )
            warnings.extend(run.diagnostics.extrapolation_warnings)
        else:
            sup_status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
            sup_sev = "info"
            sup_reason = "Requested intervention value(s) lie within observed core support [p05, p95]."

        findings.append(
            ReliabilityFinding(
                dimension="counterfactual_intervention_support",
                status=sup_status,
                evidence={
                    "interventions": run.interventions,
                    "extrapolation_detected": extrap,
                    "out_of_observed_range_variables": out_of_range,
                    "out_of_core_support_variables": out_of_core,
                },
                threshold_or_criterion="Intervention values within observed [min, max] (mandatory) and [p05, p95] (core support)",
                reason=sup_reason,
                severity=sup_sev,
                recommended_additional_evidence=(
                    ["Restrict intervention queries to observed covariate/treatment support or collect data covering target regime."]
                    if sup_status != ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                    else []
                ),
            )
        )

        # 3. Individual Counterfactual Abduction & Factual Reconstruction Check (Rung 3)
        is_individual_cf = isinstance(run, CounterfactualResultRecord)
        factual_err: float | None = None
        if is_individual_cf:
            factual_err = run.abduction.max_factual_reconstruction_error
            if not run.abduction.exogenous_identifiable:
                cf_status = ReliabilityGateStatus.UNRELIABLE
                cf_sev = "critical"
                cf_reason = "Exogenous noise terms were NOT identifiable via abduction; individual counterfactual is unreliable."
            elif factual_err > thresholds.max_factual_reconstruction_error:
                cf_status = ReliabilityGateStatus.UNRELIABLE
                cf_sev = "critical"
                cf_reason = (
                    f"Factual reconstruction error ({factual_err:.2e}) exceeded tolerance "
                    f"({thresholds.max_factual_reconstruction_error:.2e})."
                )
            else:
                cf_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                cf_sev = "warning"
                cf_reason = (
                    f"Factual reconstruction error ({factual_err:.2e}) within numerical tolerance, "
                    "BUT individual counterfactuals rely on untestable additive-noise abduction, residual invariance, "
                    "and structural equation correctness. Model-generated counterfactuals are NEVER observed facts."
                )

            findings.append(
                ReliabilityFinding(
                    dimension="counterfactual_reliability",
                    status=cf_status,
                    evidence={
                        "run_type": "individual_counterfactual",
                        "exogenous_identifiable": run.abduction.exogenous_identifiable,
                        "abduction_method": run.abduction.abduction_method,
                        "max_factual_reconstruction_error": factual_err,
                        "factual_observed_outcome": run.factual_observed_outcome,
                        "model_generated_counterfactual_outcome": run.counterfactual_outcome,
                        "counterfactual_was_observed": False,
                        "uncertainty_available": run.uncertainty.uncertainty_available,
                    },
                    threshold_or_criterion=f"exogenous_identifiable=True and max_factual_reconstruction_error <= {thresholds.max_factual_reconstruction_error}",
                    reason=cf_reason,
                    severity=cf_sev,
                    limitations=[
                        "Zero factual reconstruction error is an algebraic identity of ANM abduction and does NOT prove counterfactual truth.",
                        "Individual counterfactuals depend on stronger assumptions (noise invariance & exact functional form) than population interventions.",
                    ],
                )
            )
        else:
            # Population-level do-operator intervention (Rung 2)
            findings.append(
                ReliabilityFinding(
                    dimension="counterfactual_reliability",
                    status=(
                        ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                        if run.research_mode_unverified or not run.uncertainty.uncertainty_available
                        else ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                    ),
                    evidence={
                        "run_type": "population_intervention",
                        "baseline_outcome_mean": run.baseline_outcome_mean,
                        "intervened_outcome_mean": run.intervened_outcome_mean,
                        "outcome_difference": run.outcome_difference,
                        "uncertainty_available": run.uncertainty.uncertainty_available,
                        "research_mode_unverified": run.research_mode_unverified,
                    },
                    threshold_or_criterion="Population do-operator propagation with quantified bootstrap uncertainty and validated SCM",
                    reason=(
                        "Population do-operator intervention completed on unverified research-mode linear ANM; "
                        "population average shifts do NOT establish individual-level counterfactual outcomes."
                    ),
                    severity="warning" if run.research_mode_unverified else "info",
                    limitations=[
                        "Population intervention estimates depend on graph correctness, causal sufficiency, and linear additive-noise equations.",
                    ],
                )
            )

        payload: dict[str, Any] = {
            "run_id": run.run_id,
            "run_type": run.run_type,
            "scm_id": scm.scm_id,
            "target_outcome": run.target_outcome,
            "interventions": run.interventions,
            "extrapolation_detected": extrap,
            "out_of_observed_range_variables": out_of_range,
            "uncertainty": run.uncertainty.model_dump(mode="json"),
            "factual_reconstruction_error": factual_err,
            "four_way_distinction": {
                "1_observed_factual_outcome": (
                    run.factual_observed_outcome if is_individual_cf else "Population observational baseline mean"
                ),
                "2_model_generated_counterfactual_outcome": (
                    run.counterfactual_outcome if is_individual_cf else "Not applicable (Rung 2 population run)"
                ),
                "3_population_intervention_estimate": (
                    "Not applicable (Rung 3 individual run)"
                    if is_individual_cf
                    else f"E[{run.target_outcome} | do(...)] = {run.intervened_outcome_mean:.4f} (delta={run.outcome_difference:+.4f})"
                ),
                "4_individual_counterfactual_estimate": (
                    f"{run.target_outcome}_cf = {run.counterfactual_outcome:.4f} (diff={run.individual_difference:+.4f}, NEVER observed)"
                    if is_individual_cf
                    else "Not applicable (Rung 2 population run)"
                ),
            },
        }
        return payload, findings, warnings
