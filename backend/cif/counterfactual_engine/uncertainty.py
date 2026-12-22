"""Uncertainty Estimation for Stage 8 Interventions and Individual Counterfactuals.

Quantifies parametric structural-equation uncertainty via HC3-covariance Monte Carlo draws
(reproducible with fixed random_seed) while clearly separating:
1. Statistical uncertainty (finite-sample estimation variance of equation coefficients)
2. Structural / model uncertainty (linearity & additive-noise functional-form assumptions)
3. Identification uncertainty (graph correctness & causal sufficiency)
4. Data limitations (extrapolation, missingness, sample size)
"""

from __future__ import annotations

import numpy as np

from cif.counterfactual_engine.counterfactual_engine import StructuralCounterfactualEngine
from cif.counterfactual_engine.intervention_engine import InterventionEngine
from cif.counterfactual_engine.scm_builder import FittedSCM
from cif.schemas.counterfactual import (
    CounterfactualUncertaintyInfo,
    InterventionDiagnosticsReport,
    SCMMethodId,
)


class CounterfactualUncertaintyEstimator:
    """Computes parametric uncertainty intervals and 4-way uncertainty breakdown for Stage 8."""

    def __init__(self, n_param_draws: int = 200) -> None:
        self.n_param_draws = n_param_draws

    def _build_notes(
        self,
        fitted_scm: FittedSCM,
        diagnostics: InterventionDiagnosticsReport,
        *,
        is_counterfactual: bool,
    ) -> tuple[str, str, list[str]]:
        if fitted_scm.record.method == SCMMethodId.MIXED_LINEAR_LOGISTIC:
            model_note = (
                "Assumes linear additive-noise structural equations for continuous nodes and logistic Bernoulli "
                "structural equations P(X_i=1|PA_i)=sigmoid(eta_i) (with monotonic logistic threshold noise) for "
                "binary nodes. Statistical fit does NOT establish causal validity."
            )
        else:
            model_note = (
                "Assumes linear additive-noise structural equations X_i = beta_0 + sum(beta_p * PA_p) + U_i "
                "with no unmodeled nonlinearities, thresholds, or parent-parent interactions. "
                "Statistical fit does NOT establish causal validity."
            )
        ident_note = (
            f"Conditional on SCM '{fitted_scm.record.scm_id}' built from graph '{fitted_scm.record.graph_id}' "
            f"(independently_validated={fitted_scm.record.graph_independently_validated}). "
            + (
                "Individual counterfactuals additionally require exogenous noise invertibility and cross-world "
                "invariance (untestable from observational data alone)."
                if is_counterfactual
                else "Interventional do-predictions assume modularity/autonomy and absence of unmeasured confounders."
            )
        )
        data_limits: list[str] = []
        if fitted_scm.record.diagnostics.sample_size < 100:
            data_limits.append(
                f"Small SCM fitting sample (n={fitted_scm.record.diagnostics.sample_size}); coefficient estimates may be imprecise."
            )
        if fitted_scm.record.diagnostics.rows_dropped_for_missing > 0:
            data_limits.append(
                f"{fitted_scm.record.diagnostics.rows_dropped_for_missing} row(s) excluded under explicit missing-data policy."
            )
        if diagnostics.extrapolation_detected:
            data_limits.extend(diagnostics.extrapolation_warnings)
        if not data_limits:
            data_limits.append(
                "Intervened values lie within observed support; unobserved confounding cannot be ruled out from data."
            )
        return model_note, ident_note, data_limits

    def estimate_intervention_uncertainty(
        self,
        fitted_scm: FittedSCM,
        interventions: dict[str, float],
        target_outcome: str,
        *,
        reference_interventions: dict[str, float] | None,
        confidence_level: float,
        random_seed: int,
        diagnostics: InterventionDiagnosticsReport,
    ) -> CounterfactualUncertaintyInfo:
        """Propagate HC3 coefficient covariance uncertainty across the interventional difference."""
        rng = np.random.default_rng(random_seed)
        n = len(fitted_scm.fitted_df)
        diffs: list[float] = []

        for _ in range(self.n_param_draws):
            perturbed = {
                v: eq.sample_perturbed_copy(rng)
                for v, eq in fitted_scm.equations.items()
            }
            base_sim = InterventionEngine.propagate_do(
                fitted_scm.topological_order, perturbed, reference_interventions, n
            )
            int_sim = InterventionEngine.propagate_do(
                fitted_scm.topological_order, perturbed, interventions, n
            )
            d = float(np.mean(int_sim[target_outcome]) - np.mean(base_sim[target_outcome]))
            if np.isfinite(d):
                diffs.append(d)

        model_note, ident_note, data_limits = self._build_notes(
            fitted_scm, diagnostics, is_counterfactual=False
        )
        alpha = 1.0 - confidence_level

        if len(diffs) < 20:
            return CounterfactualUncertaintyInfo(
                standard_error=None,
                ci_lower=None,
                ci_upper=None,
                confidence_level=confidence_level,
                uncertainty_method="unavailable",
                uncertainty_available=False,
                statistical_uncertainty_note="Parametric uncertainty could not be defensibly quantified.",
                model_uncertainty_note=model_note,
                identification_uncertainty_note=ident_note,
                data_limitations=data_limits,
            )

        arr = np.asarray(diffs, dtype=float)
        se = float(np.std(arr, ddof=1))
        lo = float(np.quantile(arr, alpha / 2.0))
        hi = float(np.quantile(arr, 1.0 - alpha / 2.0))

        return CounterfactualUncertaintyInfo(
            standard_error=round(se, 6),
            ci_lower=round(lo, 6),
            ci_upper=round(hi, 6),
            confidence_level=confidence_level,
            uncertainty_method=f"hc3_parametric_monte_carlo_difference (M={len(diffs)})",
            uncertainty_available=True,
            statistical_uncertainty_note=(
                f"{int(confidence_level * 100)}% parametric interval for interventional outcome difference "
                f"propagated from HC3 structural equation covariance matrices (M={len(diffs)} draws)."
            ),
            model_uncertainty_note=model_note,
            identification_uncertainty_note=ident_note,
            data_limitations=data_limits,
        )

    def estimate_counterfactual_uncertainty(
        self,
        fitted_scm: FittedSCM,
        factual_obs: dict[str, float],
        interventions: dict[str, float],
        target_outcome: str,
        *,
        confidence_level: float,
        random_seed: int,
        diagnostics: InterventionDiagnosticsReport,
    ) -> CounterfactualUncertaintyInfo:
        """Propagate HC3 coefficient uncertainty through Abduction-Action-Prediction for one unit."""
        rng = np.random.default_rng(random_seed)
        cf_outcomes: list[float] = []

        for _ in range(self.n_param_draws):
            perturbed = {
                v: eq.sample_perturbed_copy(rng)
                for v, eq in fitted_scm.equations.items()
            }
            inferred_u, _, _ = StructuralCounterfactualEngine.abduct(
                fitted_scm.topological_order, perturbed, factual_obs
            )
            cf_vals = StructuralCounterfactualEngine.action_and_predict(
                fitted_scm.topological_order,
                perturbed,
                inferred_u,
                interventions,
                factual_obs=factual_obs,
            )
            val = float(cf_vals[target_outcome])
            if np.isfinite(val):
                cf_outcomes.append(val)

        model_note, ident_note, data_limits = self._build_notes(
            fitted_scm, diagnostics, is_counterfactual=True
        )
        alpha = 1.0 - confidence_level

        if len(cf_outcomes) < 20:
            return CounterfactualUncertaintyInfo(
                standard_error=None,
                ci_lower=None,
                ci_upper=None,
                confidence_level=confidence_level,
                uncertainty_method="unavailable",
                uncertainty_available=False,
                statistical_uncertainty_note="Individual counterfactual uncertainty could not be defensibly quantified.",
                model_uncertainty_note=model_note,
                identification_uncertainty_note=ident_note,
                data_limitations=data_limits,
            )

        arr = np.asarray(cf_outcomes, dtype=float)
        se = float(np.std(arr, ddof=1))
        lo = float(np.quantile(arr, alpha / 2.0))
        hi = float(np.quantile(arr, 1.0 - alpha / 2.0))

        return CounterfactualUncertaintyInfo(
            standard_error=round(se, 6),
            ci_lower=round(lo, 6),
            ci_upper=round(hi, 6),
            confidence_level=confidence_level,
            uncertainty_method=f"hc3_parametric_abduction_propagation (M={len(cf_outcomes)})",
            uncertainty_available=True,
            statistical_uncertainty_note=(
                f"{int(confidence_level * 100)}% parametric interval for the individual counterfactual outcome "
                f"propagated through Abduction-Action-Prediction from HC3 equation covariance matrices (M={len(cf_outcomes)} draws). "
                "Captures structural coefficient estimation variance ONLY — not unobserved cross-world noise uncertainty."
            ),
            model_uncertainty_note=model_note,
            identification_uncertainty_note=ident_note,
            data_limitations=data_limits,
        )
