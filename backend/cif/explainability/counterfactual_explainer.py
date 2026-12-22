"""Stage 8 Individual Counterfactual Explainer (Stage 9).

Explains Pearl's 3-step Abduction-Action-Prediction workflow for an individual unit:
- Factual observations
- Abduction method & inferred exogenous noise (with privacy-safe redaction option)
- Action (intervened equations)
- Prediction (descendant propagation, factual vs. counterfactual outcome, individual difference)
- Mandatory caveats: counterfactual outcome was NOT observed; zero factual reconstruction error != certainty
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from cif.explainability.metadata_manager import ExplainabilityMetadataManager
from cif.explainability.provenance import ExplainabilityProvenanceBuilder
from cif.explainability.registry import ExplainabilityMethodRegistry
from cif.explainability.uncertainty import ExplainabilityUncertaintyBuilder
from cif.schemas.counterfactual import CounterfactualResultRecord, SCMModelRecord
from cif.schemas.explainability import (
    CounterfactualExplanationRequest,
    ExplainabilityMethodId,
    ExplanationDiagnosticsReport,
    ExplanationResultRecord,
    ExplanationStatus,
    ExplanationType,
)


class CounterfactualExplainer:
    """Produces transparent, privacy-aware explanations for Stage 8 individual counterfactuals."""

    def __init__(
        self,
        registry: ExplainabilityMethodRegistry,
        uncertainty: ExplainabilityUncertaintyBuilder,
        provenance: ExplainabilityProvenanceBuilder,
        metadata: ExplainabilityMetadataManager,
    ) -> None:
        self._registry = registry
        self._uncertainty = uncertainty
        self._provenance = provenance
        self._metadata = metadata

    def explain(
        self,
        request: CounterfactualExplanationRequest,
        run: CounterfactualResultRecord,
        scm: SCMModelRecord,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        descriptor = self._registry.get_method(ExplainabilityMethodId.COUNTERFACTUAL_ABDUCTION_EXPLANATION)
        assert descriptor is not None

        eq_map = {eq.variable: eq for eq in scm.equations}
        raw_u = run.abduction.inferred_exogenous_noise
        if request.redact_raw_exogenous_values:
            abs_vals = [abs(v) for v in raw_u.values()]
            exogenous_summary: dict[str, Any] = {
                "redacted": True,
                "variable_count": len(raw_u),
                "max_abs_exogenous_magnitude": round(max(abs_vals), 6) if abs_vals else 0.0,
                "note": (
                    "Raw unit-level exogenous residuals redacted per privacy configuration "
                    "(redact_raw_exogenous_values=True)."
                ),
            }
        else:
            exogenous_summary = {
                "redacted": False,
                "inferred_exogenous_noise": {k: round(float(v), 6) for k, v in raw_u.items()},
                "note": (
                    "Raw unit exogenous residuals inferred under the additive-noise assumption U_i = X_i - f_i(PA_i)."
                ),
            }

        propagated_changes: list[dict[str, Any]] = []
        affected_set = set(run.affected_descendants)
        for var in scm.topological_order:
            if var not in affected_set:
                continue
            eq = eq_map.get(var)
            f_val = run.factual_inputs.get(var)
            cf_val = run.counterfactual_values.get(var)
            delta = (cf_val - f_val) if (f_val is not None and cf_val is not None) else None
            propagated_changes.append(
                {
                    "variable": var,
                    "equation_display": eq.formula_display if eq else None,
                    "factual_value": round(f_val, 6) if f_val is not None else None,
                    "counterfactual_value": round(cf_val, 6) if cf_val is not None else None,
                    "individual_shift": round(delta, 6) if delta is not None else None,
                }
            )

        action_details = [
            {
                "variable": var,
                "factual_value": run.factual_inputs.get(var),
                "counterfactual_intervention": val,
                "severed_parents": list(eq_map[var].parents) if var in eq_map else [],
            }
            for var, val in run.interventions.items()
        ]

        do_clause = ", ".join(f"{k}={v}" for k, v in run.interventions.items())
        summary = (
            f"Individual counterfactual explanation ({run.run_id}) for unit with observed "
            f"{run.target_outcome}={run.factual_observed_outcome:.4f}: under alternative do({do_clause}), "
            f"abduction-action-prediction yields counterfactual {run.target_outcome}={run.counterfactual_outcome:.4f} "
            f"(individual difference = {run.individual_difference:+.4f}). "
            "Counterfactual outcome was NEVER observed; result is strictly assumption-dependent."
        )

        zero_err_caveat = (
            f"Factual reconstruction error is {run.abduction.max_factual_reconstruction_error:.2e}, which is an "
            "algebraic identity of additive-noise abduction (U_i = X_i - f_i(PA_i)) and MUST NOT be interpreted as "
            "certainty that the unobserved counterfactual outcome is accurate."
        )
        warnings = list(run.warnings) + list(run.diagnostics.extrapolation_warnings) + [zero_err_caveat]

        assumption_gaps = [zero_err_caveat]
        if run.research_mode_unverified:
            assumption_gaps.append("Source SCM is an unverified research-mode model.")
        if run.diagnostics.extrapolation_detected:
            assumption_gaps.extend(run.diagnostics.extrapolation_warnings)

        diag = ExplanationDiagnosticsReport(
            assumption_gaps=assumption_gaps,
            quality_notes=[
                f"Explained Stage 8 individual counterfactual '{run.run_id}' via {run.abduction.abduction_method}.",
                f"Affected descendants: {run.affected_descendants or ['(none)']}.",
            ],
        )

        u = run.uncertainty
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note=f"{u.statistical_uncertainty_note} {u.narrow_ci_caveat}",
            model_note=u.model_uncertainty_note,
            identification_note=(
                f"{u.identification_uncertainty_note} Individual counterfactuals require stronger structural "
                "identifiability (Rung 3) than population interventions (Rung 2)."
            ),
            structural_note=zero_err_caveat,
            data_limitations=list(u.data_limitations),
        )

        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.COUNTERFACTUAL,
            method=ExplainabilityMethodId.COUNTERFACTUAL_ABDUCTION_EXPLANATION,
            method_display_name=descriptor.display_name,
            status=ExplanationStatus.QUALIFIED_WITH_WARNINGS,
            dataset_id=run.dataset_id,
            dataset_schema_hash=run.schema_hash,
            graph_id=run.graph_id,
            graph_structure_type=run.graph_structure_type,
            identification_id=run.identification_id,
            scm_id=run.scm_id,
            counterfactual_run_id=run.run_id,
            is_causal_claim=True,
            epistemic_status=run.epistemic_status,
            epistemic_disclaimer=self._provenance.causal_disclaimer(
                f"Stage 8 individual counterfactual '{run.run_id}'", validated=run.graph_independently_validated
            ),
            summary=summary,
            structured_breakdown={
                "run_id": run.run_id,
                "target_outcome": run.target_outcome,
                "factual_inputs": run.factual_inputs,
                "factual_observed_outcome": run.factual_observed_outcome,
                "counterfactual_outcome": run.counterfactual_outcome,
                "individual_difference": run.individual_difference,
                "counterfactual_was_observed": False,
                "step_a_abduction": {
                    "abduction_method": run.abduction.abduction_method,
                    "exogenous_identifiable_under_anm": run.abduction.exogenous_identifiable,
                    "max_factual_reconstruction_error": run.abduction.max_factual_reconstruction_error,
                    "zero_reconstruction_error_caveat": zero_err_caveat,
                    "exogenous_context": exogenous_summary,
                },
                "step_b_action": {
                    "interventions": run.interventions,
                    "modified_equations": action_details,
                },
                "step_c_prediction": {
                    "affected_descendants": run.affected_descendants,
                    "unchanged_variables": run.diagnostics.unaffected_variables,
                    "propagated_changes": propagated_changes,
                },
            },
            assumptions=list(run.assumptions),
            warnings=warnings,
            limitations=list(run.limitations) + list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.COUNTERFACTUAL.value,
                method=ExplainabilityMethodId.COUNTERFACTUAL_ABDUCTION_EXPLANATION.value,
                dataset_id=run.dataset_id,
                dataset_schema_hash=run.schema_hash,
                graph_id=run.graph_id,
                identification_id=run.identification_id,
                scm_id=run.scm_id,
                counterfactual_run_id=run.run_id,
                extra={"redact_raw_exogenous_values": request.redact_raw_exogenous_values},
            ),
            random_seed=run.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
