"""Registry of supported Phase 6 Structural Causal Model (SCM) families."""

from __future__ import annotations

from cif.schemas.counterfactual import SCMMethodDescriptor, SCMMethodId


class SCMMethodRegistry:
    """Extensible registry documenting supported SCM structural equation families and assumptions."""

    def __init__(self) -> None:
        self._methods: dict[SCMMethodId, SCMMethodDescriptor] = {
            SCMMethodId.LINEAR_ADDITIVE_NOISE: SCMMethodDescriptor(
                method_id=SCMMethodId.LINEAR_ADDITIVE_NOISE,
                display_name="Linear Additive-Noise Structural Causal Model (Linear ANM)",
                equation_form="X_i = beta_0 + sum_{p in PA_i} beta_p * X_p + U_i",
                supported_variable_types=[
                    "continuous numeric",
                    "binary 0/1 numeric roots only (binary endogenous children are NOT valid probabilities under Linear ANM; use mixed_linear_logistic)",
                ],
                statistical_assumptions=[
                    "Causal Sufficiency (no unmeasured confounders between any variables in the DAG; exogenous terms U_i are mutually independent).",
                    "Correct Directed Acyclic Graph (DAG): every directed edge and omitted edge accurately reflects true causal mechanisms.",
                    "Linearity of every structural assignment f_i(PA_i) with respect to direct causal parents.",
                    "Additive exogenous noise U_i (invertible abduction: U_i = X_i - f_i(PA_i)).",
                    "Invariance / Autonomy (modularity): intervening do(X_j = x) replaces ONLY f_j without altering other structural equations f_i (i != j).",
                ],
                known_limitations=[
                    "Cannot capture nonlinear mechanisms, thresholds, or parent-parent interactions.",
                    "Cannot identify individual exogenous noise if unobserved confounders correlate U_i across nodes.",
                    "Unsuitable for binary (0/1) endogenous outcomes: unconstrained linear predictions can fall outside [0, 1] and are NOT valid probabilities.",
                    "Out-of-support interventions extrapolate linearly beyond observed data and carry high structural risk.",
                ],
                supports_do_operator=True,
                supports_abduction=True,
                library_stack=["statsmodels", "numpy", "scipy", "networkx"],
            ),
            SCMMethodId.MIXED_LINEAR_LOGISTIC: SCMMethodDescriptor(
                method_id=SCMMethodId.MIXED_LINEAR_LOGISTIC,
                display_name="Mixed Linear-Gaussian & Logistic Structural Causal Model",
                equation_form=(
                    "Continuous: X_i = beta_0 + sum(beta_p * PA_p) + U_i; "
                    "Binary (0/1): P(X_i = 1 | PA_i) = sigmoid(beta_0 + sum(beta_p * PA_p))"
                ),
                supported_variable_types=[
                    "continuous numeric (linear additive-noise equation)",
                    "binary 0/1 numeric (logistic Bernoulli structural equation with [0, 1]-bounded probabilities)",
                ],
                statistical_assumptions=[
                    "Causal Sufficiency (no unmeasured confounders between any variables in the DAG; exogenous terms U_i are mutually independent).",
                    "Correct Directed Acyclic Graph (DAG): every directed edge and omitted edge accurately reflects true causal mechanisms.",
                    "Linearity and additive noise for continuous endogenous variables.",
                    "Logistic link and latent logistic-threshold monotonicity for binary (0/1) endogenous variables (P(X_i=1|PA_i) = sigmoid(eta_i)).",
                    "Invariance / Autonomy (modularity): intervening do(X_j = x) replaces ONLY f_j without altering other structural equations f_i (i != j).",
                ],
                known_limitations=[
                    "Cannot capture nonlinear continuous mechanisms or parent-parent interactions.",
                    "For binary endogenous variables, individual exogenous noise U_i is set-identified (NOT point-identified); individual counterfactuals report exact conditional probabilities in [0, 1] under latent logistic monotonicity.",
                    "Downstream propagation from binary mediators into continuous descendants uses expected probabilities under mean-field linear propagation.",
                    "Statistical fit (R-squared or McFadden pseudo-R-squared) does NOT establish causal validity.",
                ],
                supports_do_operator=True,
                supports_abduction=True,
                library_stack=["statsmodels", "scikit-learn", "numpy", "scipy", "networkx"],
            ),
        }

    def list_methods(self) -> list[SCMMethodDescriptor]:
        return list(self._methods.values())

    def get_method(self, method_id: SCMMethodId) -> SCMMethodDescriptor | None:
        return self._methods.get(method_id)

    def count(self) -> int:
        return len(self._methods)
