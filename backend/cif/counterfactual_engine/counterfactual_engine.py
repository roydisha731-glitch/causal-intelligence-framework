"""Individual Structural Counterfactual Engine (Abduction -> Action -> Prediction).

Implements Pearl's exact 3-step individual counterfactual inference for a specific observed unit:
A. Abduction:  Infer unit-specific exogenous noise U_i = x_i - f_i(pa_i) for all observed nodes.
B. Action:     Replace structural equation(s) of intervened variable(s) with do(X = x').
C. Prediction: Propagate forward in topological order holding all non-intervened U_i fixed.

Strictly separate from population ATE/ATT estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

from cif.counterfactual_engine.scm_builder import FittedSCM
from cif.counterfactual_engine.structural_equations import (
    LogisticBinaryStructuralEquation,
    StructuralEquationModel,
)
from cif.schemas.counterfactual import AbductionSummary


@dataclass
class CounterfactualPropagationOutput:
    """Numerical output of Pearl's Abduction-Action-Prediction for one individual."""

    abduction: AbductionSummary
    factual_observed_outcome: float
    counterfactual_values: dict[str, float]
    counterfactual_outcome: float
    individual_difference: float


class StructuralCounterfactualEngine:
    """Executes Pearl's 3-step Abduction-Action-Prediction workflow on a fitted SCM."""

    @staticmethod
    def abduct(
        topological_order: list[str],
        equations: dict[str, StructuralEquationModel],
        factual_obs: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, float], float]:
        """Step A (Abduction): infer exogenous noise U_i (exact for continuous ANM; residual for logistic binary)."""
        inferred_noise: dict[str, float] = {}
        reconstructed: dict[str, float] = {}

        for var in topological_order:
            eq = equations[var]
            parent_vals = {p: float(factual_obs[p]) for p in eq.parents}
            u_val = eq.abduct_noise(float(factual_obs[var]), parent_vals)
            inferred_noise[var] = float(u_val)

        # Verify factual consistency: for continuous ANM, reconstruction is exact; for binary logistic,
        # factual observation is preserved while reporting factual conditional probability.
        max_err = 0.0
        for var in topological_order:
            eq = equations[var]
            if isinstance(eq, LogisticBinaryStructuralEquation):
                reconstructed[var] = float(factual_obs[var])
                continue
            parent_vals = {p: reconstructed[p] for p in eq.parents}
            recon_val = eq.evaluate(parent_vals, inferred_noise[var])
            reconstructed[var] = float(recon_val)
            err = abs(recon_val - float(factual_obs[var]))
            if err > max_err:
                max_err = err

        return inferred_noise, reconstructed, max_err

    @staticmethod
    def action_and_predict(
        topological_order: list[str],
        equations: dict[str, StructuralEquationModel],
        inferred_noise: dict[str, float],
        interventions: dict[str, float],
        factual_obs: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Steps B & C (Action + Prediction): apply do(interventions) and propagate with preserved U_i."""
        cf_values: dict[str, float] = {}
        for var in topological_order:
            if var in interventions:
                # Action: replace structural equation with constant intervention value
                cf_values[var] = float(interventions[var])
            else:
                eq = equations[var]
                parent_vals = {p: cf_values[p] for p in eq.parents}
                if isinstance(eq, LogisticBinaryStructuralEquation) and factual_obs is not None:
                    factual_parents = {p: float(factual_obs[p]) for p in eq.parents}
                    cf_values[var] = float(
                        eq.counterfactual_probability(
                            factual_value=float(factual_obs[var]),
                            factual_parents=factual_parents,
                            counterfactual_parents=parent_vals,
                        )
                    )
                else:
                    cf_values[var] = float(eq.evaluate(parent_vals, inferred_noise[var]))
        return cf_values

    def execute(
        self,
        fitted_scm: FittedSCM,
        factual_obs: dict[str, float],
        interventions: dict[str, float],
        target_outcome: str,
    ) -> CounterfactualPropagationOutput:
        inferred_noise, reconstructed, max_err = self.abduct(
            fitted_scm.topological_order,
            fitted_scm.equations,
            factual_obs,
        )
        cf_values = self.action_and_predict(
            fitted_scm.topological_order,
            fitted_scm.equations,
            inferred_noise,
            interventions,
            factual_obs=factual_obs,
        )

        factual_y = float(factual_obs[target_outcome])
        cf_y = float(cf_values[target_outcome])
        diff = cf_y - factual_y

        has_logistic = any(
            isinstance(eq, LogisticBinaryStructuralEquation)
            for eq in fitted_scm.equations.values()
        )
        if has_logistic:
            abduction_method = "mixed_additive_noise_and_monotonic_logit_abduction"
            exog_identifiable = False
            abduction_explanation = (
                "Continuous nodes use exact additive-noise inversion U_i = x_i - f_i(pa_i) "
                f"(max continuous reconstruction error={max_err:.2e}). Binary (0/1) nodes use exact "
                "conditional monotonic-logit counterfactual probabilities in [0, 1]; latent logistic noise "
                "is set-identified rather than point-identified."
            )
        else:
            abduction_method = "exact_additive_noise_inversion"
            exog_identifiable = True
            abduction_explanation = (
                "Inferred individual exogenous noise terms U_i = x_i - f_i(pa_i) for all observed nodes "
                f"(max factual reconstruction error={max_err:.2e}) under additive-noise invertibility."
            )

        abduction_summary = AbductionSummary(
            abduction_method=abduction_method,
            exogenous_identifiable=exog_identifiable,
            inferred_exogenous_noise={k: round(v, 6) for k, v in inferred_noise.items()},
            reconstructed_factual_values={k: round(v, 6) for k, v in reconstructed.items()},
            max_factual_reconstruction_error=round(max_err, 10),
            explanation=abduction_explanation,
        )

        return CounterfactualPropagationOutput(
            abduction=abduction_summary,
            factual_observed_outcome=round(factual_y, 6),
            counterfactual_values={k: round(v, 6) for k, v in cf_values.items()},
            counterfactual_outcome=round(cf_y, 6),
            individual_difference=round(diff, 6),
        )
