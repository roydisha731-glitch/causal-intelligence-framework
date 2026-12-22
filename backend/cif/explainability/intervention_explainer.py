"""Stage 8 Do-Operator Intervention Explainer (Stage 9).

Explains:
- Intervened variable(s) and active do-values
- Incoming parent relationships severed by graph surgery
- Affected descendants vs. unchanged variables
- Target outcome change and per-variable mean shifts
- Contributing structural equations along downstream paths
- Clear distinction between observational conditioning, population intervention, and individual counterfactuals
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from cif.explainability.metadata_manager import ExplainabilityMetadataManager
from cif.explainability.provenance import ExplainabilityProvenanceBuilder
from cif.explainability.registry import ExplainabilityMethodRegistry
from cif.explainability.uncertainty import ExplainabilityUncertaintyBuilder
from cif.schemas.counterfactual import InterventionResultRecord, SCMModelRecord
from cif.schemas.explainability import (
    ExplainabilityMethodId,
    ExplanationDiagnosticsReport,
    ExplanationResultRecord,
    ExplanationStatus,
    ExplanationType,
    InterventionExplanationRequest,
)


class InterventionExplainer:
    """Produces inspectable mechanism explanations for Stage 8 population intervention runs."""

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
        request: InterventionExplanationRequest,
        run: InterventionResultRecord,
        scm: SCMModelRecord,
    ) -> ExplanationResultRecord:
        started = time.perf_counter()
        descriptor = self._registry.get_method(ExplainabilityMethodId.INTERVENTION_MECHANISM_EXPLANATION)
        assert descriptor is not None

        eq_map = {eq.variable: eq for eq in scm.equations}
        severed_edges: list[dict[str, Any]] = []
        for var, val in run.interventions.items():
            eq = eq_map.get(var)
            parents = list(eq.parents) if eq else []
            severed_edges.append(
                {
                    "intervened_variable": var,
                    "set_to_value": val,
                    "severed_parent_edges": [f"{p} -> {var}" for p in parents],
                    "replaced_equation": eq.formula_display if eq else None,
                    "new_structural_assignment": f"{var} := {val}",
                }
            )

        affected_set = set(run.affected_descendants)
        contributing_equations: list[dict[str, Any]] = []
        for var in scm.topological_order:
            if var not in affected_set:
                continue
            eq = eq_map.get(var)
            if not eq:
                continue
            base_m = run.all_variable_means_baseline.get(var)
            int_m = run.all_variable_means_intervened.get(var)
            delta = (int_m - base_m) if (base_m is not None and int_m is not None) else None

            parent_deltas: dict[str, float] = {}
            for p, coef in eq.coefficients.items():
                pb = run.all_variable_means_baseline.get(p)
                pi = run.all_variable_means_intervened.get(p)
                if pb is not None and pi is not None:
                    parent_deltas[p] = round(float(coef) * (pi - pb), 6)

            contributing_equations.append(
                {
                    "variable": var,
                    "equation_display": eq.formula_display,
                    "baseline_mean": round(base_m, 6) if base_m is not None else None,
                    "intervened_mean": round(int_m, 6) if int_m is not None else None,
                    "mean_shift": round(delta, 6) if delta is not None else None,
                    "parent_shift_contributions": parent_deltas,
                    "equation_r_squared": eq.r_squared,
                }
            )

        do_clause = ", ".join(f"{k}={v}" for k, v in run.interventions.items())
        severed_count = sum(len(item["severed_parent_edges"]) for item in severed_edges)
        summary = (
            f"Population do-operator intervention do({do_clause}) on SCM '{scm.scm_id}' severed "
            f"{severed_count} incoming parent edge(s), propagated through {len(run.affected_descendants)} "
            f"descendant(s), left {len(run.diagnostics.unaffected_variables)} variable(s) unchanged, and "
            f"shifted target '{run.target_outcome}' mean from {run.baseline_outcome_mean:.4f} to "
            f"{run.intervened_outcome_mean:.4f} (delta = {run.outcome_difference:+.4f})."
        )

        assumption_gaps: list[str] = []
        if run.research_mode_unverified:
            assumption_gaps.append("Source SCM is an unverified research-mode model.")
        if run.diagnostics.extrapolation_detected:
            assumption_gaps.extend(run.diagnostics.extrapolation_warnings)

        diag = ExplanationDiagnosticsReport(
            assumption_gaps=assumption_gaps,
            quality_notes=[
                f"Explained Stage 8 intervention run '{run.run_id}' across n={run.diagnostics.n_samples_propagated} propagated samples."
            ],
        )

        u = run.uncertainty
        unc = self._uncertainty.for_causal(
            descriptor,
            statistical_note=f"{u.statistical_uncertainty_note} {u.narrow_ci_caveat}",
            model_note=u.model_uncertainty_note,
            identification_note=u.identification_uncertainty_note,
            structural_note=run.diagnostics.sensitivity_note,
            data_limitations=list(u.data_limitations),
        )

        warnings = list(run.warnings) + list(run.diagnostics.extrapolation_warnings)
        return ExplanationResultRecord(
            explanation_id=f"exp-{uuid.uuid4().hex[:8]}",
            explanation_type=ExplanationType.INTERVENTION,
            method=ExplainabilityMethodId.INTERVENTION_MECHANISM_EXPLANATION,
            method_display_name=descriptor.display_name,
            status=(
                ExplanationStatus.QUALIFIED_WITH_WARNINGS
                if warnings
                else ExplanationStatus.COMPLETED_UNDER_ASSUMPTIONS
            ),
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
                f"Stage 8 do-operator intervention '{run.run_id}'", validated=run.graph_independently_validated
            ),
            summary=summary,
            structured_breakdown={
                "run_id": run.run_id,
                "scenario_name": run.scenario_name,
                "interventions": run.interventions,
                "reference_interventions": run.reference_interventions,
                "target_outcome": run.target_outcome,
                "baseline_outcome_mean": run.baseline_outcome_mean,
                "intervened_outcome_mean": run.intervened_outcome_mean,
                "outcome_difference": run.outcome_difference,
                "severed_incoming_relationships": severed_edges,
                "affected_descendants": run.affected_descendants,
                "unchanged_variables": run.diagnostics.unaffected_variables,
                "contributing_equations": contributing_equations,
                "extrapolation_detected": run.diagnostics.extrapolation_detected,
                "rung_distinction": {
                    "observational_conditioning": "P(Y | X = x) filters units who naturally had X = x and reflects confounding backdoor paths.",
                    "population_intervention": "P(Y | do(X = x)) severs incoming parents of X and propagates the active intervention across the population (this explanation).",
                    "individual_counterfactual": "Y_{x'}(u) infers a single observed unit's exogenous noise U via abduction before intervening.",
                },
            },
            assumptions=list(run.assumptions),
            warnings=warnings,
            limitations=list(run.limitations) + list(descriptor.limitations),
            diagnostics=diag,
            uncertainty=unc,
            provenance=self._provenance.build_lineage(
                explanation_type=ExplanationType.INTERVENTION.value,
                method=ExplainabilityMethodId.INTERVENTION_MECHANISM_EXPLANATION.value,
                dataset_id=run.dataset_id,
                dataset_schema_hash=run.schema_hash,
                graph_id=run.graph_id,
                identification_id=run.identification_id,
                scm_id=run.scm_id,
                counterfactual_run_id=run.run_id,
            ),
            random_seed=run.random_seed,
            library_versions=self._metadata.get_library_versions(),
            execution_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
