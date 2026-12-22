"""Explicit 6-Way Uncertainty & Limitations Builder for Stage 9 Explanations.

Explicitly notes that the full Stage 10 Reliability and Uncertainty Engine (Phase 8)
remains unimplemented; Phase 7 surfaces upstream uncertainty and method limitations only.
"""

from __future__ import annotations

from cif.schemas.explainability import (
    ExplainabilityMethodDescriptor,
    ExplanationUncertaintyInfo,
)


class ExplainabilityUncertaintyBuilder:
    """Constructs separated statistical, model, identification, structural, data, and method uncertainties."""

    @staticmethod
    def for_predictive(
        descriptor: ExplainabilityMethodDescriptor,
        *,
        sample_size: int,
        correlated_warning: bool,
        model_algorithm: str,
    ) -> ExplanationUncertaintyInfo:
        data_limits: list[str] = []
        if sample_size < 100:
            data_limits.append(f"Small reference/evaluation sample (n={sample_size}); attribution estimates may have high variance.")
        if correlated_warning:
            data_limits.append("High inter-feature correlation detected; attributions are unstable across correlated predictors.")
        if not data_limits:
            data_limits.append("Reference dataset drawn from observed data; out-of-distribution feature combinations remain possible.")

        return ExplanationUncertaintyInfo(
            statistical_uncertainty_note=(
                "Finite-sample variability in reference/evaluation data affects permutation and sampled Shapley attributions "
                "(standard errors reported where applicable)."
            ),
            model_uncertainty_note=(
                f"Explains ONLY the fitted '{model_algorithm}' predictive artifact — different models with similar accuracy "
                "can yield different feature attributions (Rashomon effect)."
            ),
            identification_uncertainty_note=(
                "Not applicable for causal identification: predictive attribution provides ZERO causal identification."
            ),
            structural_uncertainty_note=(
                "Not applicable for structural causal equations: predictive pipelines do not encode do-operator mechanisms."
            ),
            data_limitations=data_limits,
            method_limitations=list(descriptor.limitations),
        )

    @staticmethod
    def for_causal(
        descriptor: ExplainabilityMethodDescriptor,
        *,
        statistical_note: str,
        model_note: str,
        identification_note: str,
        structural_note: str,
        data_limitations: list[str] | None = None,
    ) -> ExplanationUncertaintyInfo:
        return ExplanationUncertaintyInfo(
            statistical_uncertainty_note=statistical_note,
            model_uncertainty_note=model_note,
            identification_uncertainty_note=identification_note,
            structural_uncertainty_note=structural_note,
            data_limitations=list(data_limitations or ["Unobserved confounding and selection bias cannot be ruled out from observational data alone."]),
            method_limitations=list(descriptor.limitations),
        )
