"""Assumptions, Scientific Disclaimers, and Execution Lineage Builder for Stage 8."""

from __future__ import annotations

from typing import Any

from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.causal_identification import IdentificationResultRecord, StudyDesignType
from cif.schemas.common import AssumptionStatus, CausalAssumption
from cif.schemas.counterfactual import SCMConfig, SCMMethodDescriptor, SCMMethodId, SCMModelRecord


class CounterfactualProvenanceBuilder:
    """Constructs explicit causal assumptions, epistemic disclaimers, and execution lineage."""

    @staticmethod
    def build_scm_assumptions(
        config: SCMConfig,
        graph: CandidateCausalGraph,
        descriptor: SCMMethodDescriptor,
    ) -> list[CausalAssumption]:
        assumptions: list[CausalAssumption] = [
            CausalAssumption(
                assumption_id="scm-graph-specification",
                name="Causal Graph Specification & Validation Status",
                description=(
                    f"SCM constructed from graph '{graph.graph_id}' "
                    f"(graph_independently_validated={config.graph_independently_validated}). "
                    "A candidate discovered graph is NOT automatically a validated causal model."
                ),
                status=(
                    AssumptionStatus.PARTIALLY_TESTED
                    if config.graph_independently_validated
                    else AssumptionStatus.DECLARED_UNTESTED
                ),
                testable=False,
            ),
            CausalAssumption(
                assumption_id="scm-modularity-autonomy",
                name="Structural Modularity / Autonomy (do-operator)",
                description=(
                    "Assumes intervening do(X = x) modifies ONLY the structural equation for X "
                    "while leaving all other structural mechanisms f_i (i != X) unchanged."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
            CausalAssumption(
                assumption_id="scm-causal-sufficiency",
                name="Causal Sufficiency & Independent Exogenous Noise",
                description=(
                    "Assumes no unmeasured common causes exist between endogenous nodes and that "
                    "exogenous error terms U_i are mutually independent."
                ),
                status=AssumptionStatus.DECLARED_UNTESTED,
                testable=False,
            ),
        ]
        for idx, text in enumerate(descriptor.statistical_assumptions):
            assumptions.append(
                CausalAssumption(
                    assumption_id=f"scm-{descriptor.method_id.value}-{idx + 1}",
                    name=f"SCM Structural Assumption {idx + 1}",
                    description=text,
                    status=AssumptionStatus.DECLARED_UNTESTED,
                    testable=False,
                )
            )
        return assumptions

    @staticmethod
    def build_scm_disclaimer(config: SCMConfig, graph: CandidateCausalGraph) -> str:
        mode = (
            "independently validated DAG"
            if config.graph_independently_validated
            else "unvalidated candidate graph (RESEARCH MODE — assumption-dependent and unverified)"
        )
        family_label = (
            "Mixed Linear-Gaussian & Logistic SCM"
            if config.method == SCMMethodId.MIXED_LINEAR_LOGISTIC
            else "Linear Additive-Noise SCM"
        )
        return (
            f"Fitted {family_label} on '{graph.graph_id}' ({mode}, study_design='{config.study_design.value}'). "
            "In-sample statistical fit (R-squared / pseudo-R-squared) does NOT prove causal structure or validate individual counterfactuals."
        )

    @staticmethod
    def build_intervention_disclaimer(scm: SCMModelRecord) -> str:
        design_note = (
            "Declared experimental study design (still relies on linearity and structural modularity)."
            if scm.study_design == StudyDesignType.EXPERIMENTAL_RCT
            else "Observational dataset: interventional do-predictions are assumption-dependent and NOT experimentally proven."
        )
        return (
            f"Population do-operator simulation under SCM '{scm.scm_id}' "
            f"(graph='{scm.graph_id}', independently_validated={scm.graph_independently_validated}). {design_note}"
        )

    @staticmethod
    def build_counterfactual_disclaimer(scm: SCMModelRecord) -> str:
        return (
            f"Individual counterfactual computed via Pearl's Abduction-Action-Prediction under SCM '{scm.scm_id}' "
            f"(graph='{scm.graph_id}', independently_validated={scm.graph_independently_validated}). "
            "Individual counterfactuals rely on untestable additive-noise invertibility, causal sufficiency, "
            "and cross-world invariance; NEVER present as an experimentally established individual fact."
        )

    @staticmethod
    def build_run_provenance(
        scm: SCMModelRecord,
        *,
        run_type: str,
        target_outcome: str,
        interventions: dict[str, float],
        identification: IdentificationResultRecord | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lineage: dict[str, Any] = {
            "run_type": run_type,
            "scm_id": scm.scm_id,
            "scm_config_hash": scm.config_hash,
            "dataset_id": scm.dataset_id,
            "dataset_version": scm.dataset_version,
            "dataset_schema_hash": scm.schema_hash,
            "graph_id": scm.graph_id,
            "graph_structure_type": scm.graph_structure_type.value,
            "graph_independently_validated": scm.graph_independently_validated,
            "identification_id": scm.identification_id,
            "identification_status": identification.status.value if identification else None,
            "study_design": scm.study_design.value,
            "research_mode_unverified": scm.research_mode_unverified,
            "target_outcome": target_outcome,
            "interventions": interventions,
        }
        if extra:
            lineage.update(extra)
        return lineage
