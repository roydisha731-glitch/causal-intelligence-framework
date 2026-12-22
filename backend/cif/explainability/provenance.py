"""Explanation Lineage & Epistemic Disclaimer Builder for Stage 9."""

from __future__ import annotations

from typing import Any


class ExplainabilityProvenanceBuilder:
    """Constructs structured lineage records and honest epistemic disclaimers."""

    @staticmethod
    def build_lineage(
        *,
        explanation_type: str,
        method: str,
        dataset_id: str | None = None,
        dataset_schema_hash: str | None = None,
        model_id: str | None = None,
        prediction_id: str | None = None,
        graph_id: str | None = None,
        identification_id: str | None = None,
        estimation_id: str | None = None,
        scm_id: str | None = None,
        counterfactual_run_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lineage: dict[str, Any] = {
            "explanation_type": explanation_type,
            "method": method,
            "dataset_id": dataset_id,
            "dataset_schema_hash": dataset_schema_hash,
            "model_id": model_id,
            "prediction_id": prediction_id,
            "graph_id": graph_id,
            "identification_id": identification_id,
            "estimation_id": estimation_id,
            "scm_id": scm_id,
            "counterfactual_run_id": counterfactual_run_id,
        }
        if extra:
            lineage.update(extra)
        return lineage

    @staticmethod
    def predictive_disclaimer(method_name: str, model_id: str) -> str:
        return (
            f"Associational predictive explanation ({method_name}) for model '{model_id}'. "
            "Large feature attribution or SHAP magnitude reflects model-output reliance on statistical "
            "associations ONLY and MUST NOT be interpreted as causal influence or interventional effect."
        )

    @staticmethod
    def causal_disclaimer(context: str, *, validated: bool = False) -> str:
        state = "independently validated causal model" if validated else "candidate/unverified causal structure"
        return (
            f"Assumption-dependent causal explanation for {context} ({state}). "
            "Explanation accuracy or algebraic consistency does NOT validate the underlying causal graph, "
            "ruling out unmeasured confounding, or establish real-world experimental proof."
        )
