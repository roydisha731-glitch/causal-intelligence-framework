"""Explanation Eligibility and Validation Engine (Stage 9)."""

from __future__ import annotations

from cif.explainability.registry import ExplainabilityMethodRegistry
from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType, StandardEdgeType
from cif.schemas.counterfactual import SCMModelRecord
from cif.schemas.explainability import (
    ExplainabilityMethodId,
    ExplanationType,
    ExplanationValidationReport,
)
from cif.schemas.predictive import TrainedModelMetadata


class ExplainabilityValidator:
    """Enforces model-method compatibility, graph eligibility, and scientific refusal guards."""

    GLOBAL_PREDICTIVE_METHODS = {
        ExplainabilityMethodId.PERMUTATION_IMPORTANCE,
        ExplainabilityMethodId.MODEL_COEFFICIENTS,
        ExplainabilityMethodId.TREE_FEATURE_IMPORTANCE,
        ExplainabilityMethodId.SHAP_LINEAR_EXACT,
        ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING,
    }
    LOCAL_PREDICTIVE_METHODS = {
        ExplainabilityMethodId.SHAP_LINEAR_EXACT,
        ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING,
        ExplainabilityMethodId.LOCAL_LINEAR_DECOMPOSITION,
    }

    def __init__(self, registry: ExplainabilityMethodRegistry | None = None) -> None:
        self._registry = registry or ExplainabilityMethodRegistry()

    def validate_predictive(
        self,
        explanation_type: ExplanationType,
        method: ExplainabilityMethodId,
        model_meta: TrainedModelMetadata,
    ) -> ExplanationValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        if explanation_type == ExplanationType.PREDICTIVE_GLOBAL and method not in self.GLOBAL_PREDICTIVE_METHODS:
            refusal = f"Method '{method.value}' is not a valid global predictive explanation method."
            errors.append(refusal)
        elif explanation_type == ExplanationType.PREDICTIVE_LOCAL and method not in self.LOCAL_PREDICTIVE_METHODS:
            refusal = f"Method '{method.value}' is not a valid local predictive explanation method."
            errors.append(refusal)

        if not errors and not self._registry.supports_predictive_model(method, model_meta.algorithm):
            refusal = (
                f"Explanation method '{method.value}' is NOT supported for predictive algorithm "
                f"'{model_meta.algorithm.value}' (model '{model_meta.model_id}'). "
                "CIF refuses invalid model-method combinations."
            )
            errors.append(refusal)

        if model_meta.class_labels and len(model_meta.class_labels) > 2 and method in (
            ExplainabilityMethodId.MODEL_COEFFICIENTS,
            ExplainabilityMethodId.SHAP_LINEAR_EXACT,
            ExplainabilityMethodId.LOCAL_LINEAR_DECOMPOSITION,
        ):
            warnings.append(
                f"Multiclass model ({len(model_meta.class_labels)} classes): linear attribution summarizes "
                "the positive/top class decision function."
            )

        return ExplanationValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            explanation_type=explanation_type,
            method=method,
            errors=errors,
            warnings=warnings,
        )

    def validate_graph_explanation(
        self,
        graph: CandidateCausalGraph,
        treatment: str | None,
        outcome: str | None,
    ) -> ExplanationValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None
        nodes = {n.node_id for n in graph.nodes}

        if treatment and treatment not in nodes:
            refusal = f"Treatment '{treatment}' is not a node in graph '{graph.graph_id}'."
            errors.append(refusal)
        if outcome and outcome not in nodes:
            refusal = f"Outcome '{outcome}' is not a node in graph '{graph.graph_id}'."
            errors.append(refusal)
        if treatment and outcome and treatment == outcome:
            refusal = f"Treatment and outcome must be distinct (both '{treatment}')."
            errors.append(refusal)

        if graph.structure_type == GraphStructureType.CYCLIC_INVALID:
            refusal = f"Graph '{graph.graph_id}' is cyclic_invalid and cannot be explained as a causal DAG."
            errors.append(refusal)

        unresolved = [e for e in graph.edges if e.edge_type != StandardEdgeType.DIRECTED]
        if unresolved:
            warnings.append(
                f"Graph '{graph.graph_id}' is partially directed / undirected ({len(unresolved)} unresolved edge(s)). "
                "CIF will NOT silently orient unresolved edges into directed causal pathways."
            )
        if not graph.is_validated_causal_model:
            warnings.append(
                "Candidate causal graph only — pathways represent candidate hypotheses, not a proven SCM."
            )

        return ExplanationValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            explanation_type=ExplanationType.CAUSAL_GRAPH,
            method=ExplainabilityMethodId.CAUSAL_GRAPH_STRUCTURE,
            errors=errors,
            warnings=warnings,
        )

    def validate_scm_pathway_or_mediation(
        self,
        explanation_type: ExplanationType,
        method: ExplainabilityMethodId,
        scm: SCMModelRecord,
        treatment: str,
        outcome: str,
        mediators: list[str] | None = None,
    ) -> ExplanationValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal: str | None = None

        vars_set = set(scm.topological_order)
        if treatment not in vars_set:
            refusal = f"Treatment '{treatment}' is not in SCM '{scm.scm_id}'."
            errors.append(refusal)
        if outcome not in vars_set:
            refusal = f"Outcome '{outcome}' is not in SCM '{scm.scm_id}'."
            errors.append(refusal)
        if treatment == outcome:
            refusal = "Treatment and outcome must be distinct."
            errors.append(refusal)

        if mediators:
            for m in mediators:
                if m not in vars_set:
                    refusal = f"Declared mediator '{m}' is not in SCM '{scm.scm_id}'."
                    errors.append(refusal)
                elif m in (treatment, outcome):
                    refusal = f"Mediator '{m}' cannot be identical to treatment or outcome."
                    errors.append(refusal)

        if scm.research_mode_unverified:
            warnings.append(
                f"SCM '{scm.scm_id}' is an unverified research-mode model; pathway contributions are assumption-dependent."
            )

        return ExplanationValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0,
            refusal_reason=refusal,
            explanation_type=explanation_type,
            method=method,
            errors=errors,
            warnings=warnings,
        )
