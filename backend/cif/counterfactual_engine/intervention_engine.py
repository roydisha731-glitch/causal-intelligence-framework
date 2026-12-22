"""Do-Operator Intervention Engine (Stage 8).

Implements true active interventions do(X = x):
- Replaces the structural equation of each intervened variable with constant assignment x
- Severs all incoming edges from ordinary parents into the intervened variable(s)
- Propagates changes strictly in topological order through downstream descendants
- Preserves unaffected empirical exogenous noise terms U_i across all non-intervened variables
- Never confuses observational conditioning P(Y | X = x) with intervention P(Y | do(X = x))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cif.counterfactual_engine.scm_builder import FittedSCM
from cif.counterfactual_engine.structural_equations import StructuralEquationModel


@dataclass
class InterventionPropagationOutput:
    """Numerical summary of baseline vs. do-intervened outcome distributions."""

    baseline_outcome_mean: float
    baseline_outcome_std: float
    intervened_outcome_mean: float
    intervened_outcome_std: float
    outcome_difference: float
    all_variable_means_baseline: dict[str, float]
    all_variable_means_intervened: dict[str, float]
    n_samples: int


class InterventionEngine:
    """Executes do(X = x) structural interventions over a fitted SCM."""

    @staticmethod
    def propagate_do(
        topological_order: list[str],
        equations: dict[str, StructuralEquationModel],
        interventions: dict[str, float] | None,
        n_samples: int,
    ) -> dict[str, np.ndarray]:
        """Propagate do(interventions) through equations preserving each node's empirical residuals U_i.

        When interventions is None or empty, reconstructs the natural observational baseline exactly.
        """
        active_do = interventions or {}
        simulated: dict[str, np.ndarray] = {}

        for var in topological_order:
            if var in active_do:
                # do-operator: sever parent influence & replace structural equation with constant value
                simulated[var] = np.full(n_samples, float(active_do[var]), dtype=float)
            else:
                eq = equations[var]
                parent_frame = {p: simulated[p] for p in eq.parents}
                # Preserve the empirical exogenous noise U_i of non-intervened variables
                simulated[var] = eq.evaluate_batch(parent_frame, eq.residuals)

        return simulated

    def execute(
        self,
        fitted_scm: FittedSCM,
        interventions: dict[str, float],
        target_outcome: str,
        *,
        reference_interventions: dict[str, float] | None = None,
    ) -> InterventionPropagationOutput:
        n = len(fitted_scm.fitted_df)

        # Baseline: either natural observational distribution (when reference_interventions is None)
        # or explicit reference intervention do(X = x_ref)
        baseline_sim = self.propagate_do(
            fitted_scm.topological_order,
            fitted_scm.equations,
            reference_interventions,
            n,
        )
        intervened_sim = self.propagate_do(
            fitted_scm.topological_order,
            fitted_scm.equations,
            interventions,
            n,
        )

        y_base = baseline_sim[target_outcome]
        y_int = intervened_sim[target_outcome]

        base_mean = float(np.mean(y_base))
        base_std = float(np.std(y_base, ddof=1)) if n > 1 else 0.0
        int_mean = float(np.mean(y_int))
        int_std = float(np.std(y_int, ddof=1)) if n > 1 else 0.0
        diff = int_mean - base_mean

        return InterventionPropagationOutput(
            baseline_outcome_mean=round(base_mean, 6),
            baseline_outcome_std=round(base_std, 6),
            intervened_outcome_mean=round(int_mean, 6),
            intervened_outcome_std=round(int_std, 6),
            outcome_difference=round(diff, 6),
            all_variable_means_baseline={
                v: round(float(np.mean(arr)), 6) for v, arr in baseline_sim.items()
            },
            all_variable_means_intervened={
                v: round(float(np.mean(arr)), 6) for v, arr in intervened_sim.items()
            },
            n_samples=n,
        )
