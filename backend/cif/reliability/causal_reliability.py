"""Causal Effect & Identification Reliability Evaluator (Stage 10, Section 7).

Evaluates persisted Stage 6 IdentificationResultRecord and Stage 7 EstimationResultRecord
artifacts across strictly separated dimensions:
- Identification validity & graph epistemic status
- Positivity / propensity overlap
- Sample support, ESS & extreme weights
- Post-adjustment covariate balance
- Statistical precision, convergence & unmeasured-confounding caveats

Never silently replaces failed estimators, never calls an unidentified effect reliable,
and never treats observational estimates or narrow CIs as experimental proof.
"""

from __future__ import annotations

from typing import Any

from cif.reliability.overlap_diagnostics import OverlapDiagnosticsAuditor
from cif.schemas.causal_estimation import EstimationResultRecord, EstimationStatus
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.reliability import (
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class CausalReliabilityEvaluator:
    """Audits Stage 6 identification and Stage 7 causal effect estimation artifacts."""

    def __init__(self, overlap_auditor: OverlapDiagnosticsAuditor | None = None) -> None:
        self._overlap = overlap_auditor or OverlapDiagnosticsAuditor()

    def evaluate(
        self,
        *,
        identification: IdentificationResultRecord | None,
        estimation: EstimationResultRecord | None,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], list[ReliabilityFinding], list[str]]:
        findings: list[ReliabilityFinding] = []
        warnings: list[str] = []

        # 1. Identification & Graph Epistemic Status Finding
        if identification is None and estimation is not None:
            # Missing linked identification provenance
            findings.append(
                ReliabilityFinding(
                    dimension="causal_identification",
                    status=ReliabilityGateStatus.INSUFFICIENT_EVIDENCE,
                    evidence={"identification_id": estimation.identification_id, "identification_record_found": False},
                    threshold_or_criterion="Linked Stage 6 IdentificationResultRecord must be available and identifiable",
                    reason="Stage 6 identification provenance record was not provided; causal identifiability cannot be verified.",
                    severity="warning",
                    recommended_additional_evidence=["Supply valid Stage 6 identification_id linked to this estimation."],
                )
            )
            warnings.append("Missing Stage 6 identification provenance record.")
        elif identification is not None:
            if not identification.is_identifiable:
                findings.append(
                    ReliabilityFinding(
                        dimension="causal_identification",
                        status=ReliabilityGateStatus.UNRELIABLE,
                        evidence={
                            "identification_id": identification.identification_id,
                            "is_identifiable": False,
                            "status": identification.status.value,
                            "graph_structure_type": identification.graph_structure_type.value,
                        },
                        threshold_or_criterion="Causal effect must be graphically identifiable under declared assumptions",
                        reason=(
                            f"Causal query '{identification.treatment} -> {identification.outcome}' is NOT identifiable "
                            f"({identification.status.value}); an unidentified effect is NEVER reliable."
                        ),
                        severity="critical",
                        limitations=list(identification.failure_explanations),
                        recommended_additional_evidence=[
                            "Measure omitted confounders, identify a valid frontdoor/IV design, or run a randomized study."
                        ],
                    )
                )
            else:
                # Identifiable under candidate graph assumptions — observational/unvalidated graphs always carry caveats
                caveat_reasons: list[str] = []
                if not identification.graph_is_validated_causal_model:
                    caveat_reasons.append("candidate graph is NOT an independently validated causal model")
                if not identification.graph_is_fully_directed:
                    caveat_reasons.append("graph is partially directed (CPDAG orientation ambiguity)")
                if identification.unmeasured_confounding_possible:
                    caveat_reasons.append("unmeasured confounding remains possible in observational study design")

                findings.append(
                    ReliabilityFinding(
                        dimension="causal_identification",
                        status=(
                            ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                            if caveat_reasons
                            else ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                        ),
                        evidence={
                            "identification_id": identification.identification_id,
                            "method": identification.method.value,
                            "is_identifiable": True,
                            "recommended_adjustment_set": identification.recommended_adjustment_set,
                            "study_design": identification.study_design.value,
                            "graph_is_fully_directed": identification.graph_is_fully_directed,
                            "graph_is_validated_causal_model": identification.graph_is_validated_causal_model,
                            "unmeasured_confounding_possible": identification.unmeasured_confounding_possible,
                        },
                        threshold_or_criterion="Graphically identifiable under Stage 6 criterion with explicit assumption disclosure",
                        reason=(
                            f"Query identifiable via {identification.method.value}, with mandatory epistemic caveats: "
                            + "; ".join(caveat_reasons)
                            + "."
                            if caveat_reasons
                            else f"Query identifiable via {identification.method.value} within evaluated experimental scope."
                        ),
                        severity="warning" if caveat_reasons else "info",
                        limitations=[
                            "Observational identification cannot be empirically proven without experimental validation.",
                            "Graph discovery stability is NOT a causal probability.",
                        ],
                        recommended_additional_evidence=(
                            ["Conduct Stage 11 sensitivity / refutation tests and domain-expert DAG validation."]
                            if caveat_reasons
                            else []
                        ),
                    )
                )
            warnings.extend(identification.warnings)

        # 2. Estimation-Level Reliability (Overlap, ESS/Weights, Balance, Convergence, Precision)
        est_summary: dict[str, Any] | None = None
        if estimation is not None:
            if estimation.status != EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS:
                findings.append(
                    ReliabilityFinding(
                        dimension="causal_estimation_execution",
                        status=ReliabilityGateStatus.UNRELIABLE,
                        evidence={
                            "estimation_id": estimation.estimation_id,
                            "status": estimation.status.value,
                            "refusal_reason": estimation.refusal_reason,
                        },
                        threshold_or_criterion="Stage 7 estimator must complete without refusal or convergence failure",
                        reason=(
                            f"Stage 7 estimation '{estimation.estimation_id}' did not complete reliably "
                            f"(status={estimation.status.value}): {estimation.refusal_reason or 'refused/failed'}. "
                            "CIF will NOT silently substitute another estimator."
                        ),
                        severity="critical",
                    )
                )
            else:
                ov_findings, ov_warnings = self._overlap.audit(estimation, thresholds)
                findings.extend(ov_findings)
                warnings.extend(ov_warnings)

                # Statistical precision & convergence finding
                ate = estimation.ate
                converged = estimation.diagnostics.model_converged
                ci_missing = ate.ci_lower is None or ate.ci_upper is None or ate.standard_error is None
                if not converged:
                    stat_status = ReliabilityGateStatus.UNRELIABLE
                    stat_sev = "critical"
                    stat_reason = "Nuisance or outcome estimation model failed to converge."
                elif ci_missing:
                    stat_status = ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
                    stat_sev = "warning"
                    stat_reason = "Statistical standard error or confidence interval unavailable for ATE."
                else:
                    stat_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                    stat_sev = "info"
                    stat_reason = (
                        f"Statistical estimation converged: ATE={ate.estimate:.4f}, SE={ate.standard_error:.4f}, "
                        f"CI=[{ate.ci_lower:.4f}, {ate.ci_upper:.4f}]. Narrow CI measures sampling variance ONLY "
                        "and does NOT rule out unmeasured confounding."
                    )

                findings.append(
                    ReliabilityFinding(
                        dimension="causal_statistical_precision",
                        status=stat_status,
                        evidence={
                            "estimator": estimation.estimator.value,
                            "model_converged": converged,
                            "ate": ate.estimate,
                            "standard_error": ate.standard_error,
                            "ci_lower": ate.ci_lower,
                            "ci_upper": ate.ci_upper,
                            "ci_method": ate.ci_method,
                        },
                        threshold_or_criterion="Converged estimator with quantified statistical standard error and confidence interval",
                        reason=stat_reason,
                        severity=stat_sev,
                        limitations=[
                            "Narrow statistical confidence intervals NEVER prove causal identification or eliminate unmeasured confounding.",
                            "Agreement across estimators does NOT prove causality.",
                        ],
                    )
                )

            warnings.extend(estimation.warnings)
            est_summary = {
                "estimation_id": estimation.estimation_id,
                "estimator": estimation.estimator.value,
                "status": estimation.status.value,
                "treatment": estimation.treatment,
                "outcome": estimation.outcome,
                "adjustment_set": estimation.adjustment_set,
                "ate": estimation.ate.model_dump(mode="json"),
                "att": estimation.att.model_dump(mode="json"),
                "study_design": estimation.study_design.value,
                "unmeasured_confounding_possible": estimation.unmeasured_confounding_possible,
                "sample_size": estimation.diagnostics.sample_size,
                "effective_sample_size": estimation.diagnostics.effective_sample_size,
                "max_abs_smd_after": estimation.diagnostics.max_abs_smd_after,
                "positivity_adequate": estimation.diagnostics.propensity_overlap.positivity_adequate,
                "weights_stable": estimation.diagnostics.weight_diagnostics.weights_stable,
            }

        payload = {
            "identification_summary": (
                {
                    "identification_id": identification.identification_id,
                    "graph_id": identification.graph_id,
                    "graph_structure_type": identification.graph_structure_type.value,
                    "graph_is_validated_causal_model": identification.graph_is_validated_causal_model,
                    "is_identifiable": identification.is_identifiable,
                    "method": identification.method.value,
                    "recommended_adjustment_set": identification.recommended_adjustment_set,
                    "study_design": identification.study_design.value,
                }
                if identification is not None
                else None
            ),
            "estimation_summary": est_summary,
            "scientific_restrictions": [
                "Observational causal effects are NEVER experimentally proven.",
                "Estimator agreement does NOT prove causal correctness.",
                "Narrow confidence intervals do NOT rule out unmeasured confounding.",
            ],
        }
        return payload, findings, warnings
