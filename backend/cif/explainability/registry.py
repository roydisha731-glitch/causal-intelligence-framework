"""Registry of supported Phase 7 predictive and causal explainability methods."""

from __future__ import annotations

from cif.schemas.explainability import (
    ExplainabilityMethodDescriptor,
    ExplainabilityMethodId,
)
from cif.schemas.predictive import PredictiveAlgorithmId

LINEAR_MODELS = {
    PredictiveAlgorithmId.LINEAR_REGRESSION,
    PredictiveAlgorithmId.LOGISTIC_REGRESSION,
}
TREE_MODELS = {
    PredictiveAlgorithmId.DECISION_TREE_CLASSIFIER,
    PredictiveAlgorithmId.RANDOM_FOREST_CLASSIFIER,
    PredictiveAlgorithmId.GRADIENT_BOOSTING_CLASSIFIER,
    PredictiveAlgorithmId.DECISION_TREE_REGRESSOR,
    PredictiveAlgorithmId.RANDOM_FOREST_REGRESSOR,
    PredictiveAlgorithmId.GRADIENT_BOOSTING_REGRESSOR,
}
ALL_PREDICTIVE_MODELS = LINEAR_MODELS | TREE_MODELS


class ExplainabilityMethodRegistry:
    """Authoritative catalog of supported Stage 9 explanation methods and strict eligibility rules."""

    def __init__(self) -> None:
        self._methods: dict[ExplainabilityMethodId, ExplainabilityMethodDescriptor] = {
            ExplainabilityMethodId.PERMUTATION_IMPORTANCE: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.PERMUTATION_IMPORTANCE,
                display_name="Permutation Feature Importance (Global)",
                category="predictive_associational",
                scope="global",
                supported_model_families=[m.value for m in sorted(ALL_PREDICTIVE_MODELS, key=lambda x: x.value)],
                assumptions=[
                    "Measures drop in predictive score when one feature column is randomly permuted while holding other features fixed.",
                    "Requires representative evaluation data drawn from the target predictive distribution.",
                ],
                limitations=[
                    "Strongly attenuated and unstable across highly correlated/collinear features.",
                    "Permuting correlated features evaluates out-of-distribution combinations.",
                    "Measures predictive reliance ONLY — never causal influence.",
                ],
                produces_causal_evidence=False,
                library_stack=["scikit-learn", "numpy"],
            ),
            ExplainabilityMethodId.MODEL_COEFFICIENTS: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.MODEL_COEFFICIENTS,
                display_name="Linear / Logistic Model Coefficients (Global)",
                category="predictive_associational",
                scope="global",
                supported_model_families=[m.value for m in sorted(LINEAR_MODELS, key=lambda x: x.value)],
                assumptions=[
                    "Valid only for linear or logistic regression models fitted inside the sklearn pipeline.",
                    "Reflects model weights on preprocessed (scaled/encoded) features.",
                ],
                limitations=[
                    "Unsupported for tree-based or ensemble models (refused with HTTP 422).",
                    "Coefficients depend on feature scaling and collinearity; never represent causal effects without backdoor identification.",
                ],
                produces_causal_evidence=False,
                library_stack=["scikit-learn", "numpy"],
            ),
            ExplainabilityMethodId.TREE_FEATURE_IMPORTANCE: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.TREE_FEATURE_IMPORTANCE,
                display_name="Tree Impurity Feature Importance (Global)",
                category="predictive_associational",
                scope="global",
                supported_model_families=[m.value for m in sorted(TREE_MODELS, key=lambda x: x.value)],
                assumptions=[
                    "Valid only for tree-based estimators exposing feature_importances_ (Decision Tree, Random Forest, Gradient Boosting).",
                ],
                limitations=[
                    "Unsupported for linear/logistic models (refused with HTTP 422).",
                    "Biased toward high-cardinality or continuous features and splits credit arbitrarily across correlated predictors.",
                    "Measures in-sample split impurity reduction ONLY — never causal influence.",
                ],
                produces_causal_evidence=False,
                library_stack=["scikit-learn", "numpy"],
            ),
            ExplainabilityMethodId.SHAP_LINEAR_EXACT: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.SHAP_LINEAR_EXACT,
                display_name="Exact Interventional Linear SHAP (Global / Local)",
                category="predictive_associational",
                scope="local",
                supported_model_families=[m.value for m in sorted(LINEAR_MODELS, key=lambda x: x.value)],
                assumptions=[
                    "Computes exact closed-form interventional Shapley values phi_j(x) = w_j * (x_j - E[X_j]) in preprocessed space (log-odds for logistic models), aggregated back to original input features.",
                    "Assumes feature independence under interventional reference distribution E[X].",
                ],
                limitations=[
                    "Valid ONLY for linear and logistic models (refused with HTTP 422 for tree models).",
                    "SHAP values are model-output attributions under the reference background dataset — NOT causal effects.",
                ],
                produces_causal_evidence=False,
                library_stack=["scikit-learn", "numpy"],
            ),
            ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING,
                display_name="Interventional Shapley Sampling / SHAP (Global / Local)",
                category="predictive_associational",
                scope="local",
                supported_model_families=[m.value for m in sorted(ALL_PREDICTIVE_MODELS, key=lambda x: x.value)],
                assumptions=[
                    "Model-agnostic interventional Shapley attribution estimated via seeded antithetic feature-coalition permutations over an explicit background reference sample.",
                    "Satisfies exact local efficiency: sum_j phi_j(x) = f(x) - E[f(X_bg)].",
                ],
                limitations=[
                    "Finite permutation sampling introduces Monte Carlo attribution variance (reported via std_error).",
                    "Interventional feature substitution ignores feature correlations and can query off-manifold combinations.",
                    "SHAP values explain predictive model behavior ONLY — never causal effects.",
                ],
                produces_causal_evidence=False,
                library_stack=["scikit-learn", "numpy"],
            ),
            ExplainabilityMethodId.LOCAL_LINEAR_DECOMPOSITION: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.LOCAL_LINEAR_DECOMPOSITION,
                display_name="Local Linear Prediction Decomposition",
                category="predictive_associational",
                scope="local",
                supported_model_families=[m.value for m in sorted(LINEAR_MODELS, key=lambda x: x.value)],
                assumptions=[
                    "Decomposes a single linear/logistic prediction exactly into intercept/baseline plus per-feature additive terms w_j * x_j.",
                ],
                limitations=[
                    "Valid ONLY for linear and logistic models (refused with HTTP 422 for tree ensembles).",
                    "Additive score decomposition explains model arithmetic ONLY — never causal mechanisms.",
                ],
                produces_causal_evidence=False,
                library_stack=["scikit-learn", "numpy"],
            ),
            ExplainabilityMethodId.CAUSAL_GRAPH_STRUCTURE: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.CAUSAL_GRAPH_STRUCTURE,
                display_name="Candidate Causal Graph Structural Explanation",
                category="causal_structural",
                scope="structural",
                supported_model_families=["CandidateCausalGraph (DAG / CPDAG)"],
                assumptions=[
                    "Explains parents, children, ancestors, descendants, directed paths, and confounding paths encoded in the supplied Stage 4/5 graph.",
                ],
                limitations=[
                    "Undirected/unresolved CPDAG edges are NEVER silently oriented into directed pathways.",
                    "Discovered graphs remain candidate hypotheses unless independently validated.",
                ],
                produces_causal_evidence=False,
                library_stack=["networkx"],
            ),
            ExplainabilityMethodId.IDENTIFICATION_EXPLANATION: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.IDENTIFICATION_EXPLANATION,
                display_name="Causal Identification & Adjustment-Set Explanation",
                category="causal_structural",
                scope="structural",
                supported_model_families=["IdentificationResultRecord (Stage 6)"],
                assumptions=[
                    "Explains why a Stage 6 causal query was or was not identifiable and how adjustment sets block confounding backdoor paths.",
                ],
                limitations=[
                    "Identification holds strictly conditional on the supplied graph and untestable exchangeability/consistency/positivity assumptions.",
                ],
                produces_causal_evidence=False,
                library_stack=["networkx"],
            ),
            ExplainabilityMethodId.EFFECT_ESTIMATION_EXPLANATION: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.EFFECT_ESTIMATION_EXPLANATION,
                display_name="Causal Effect Estimation Explanation",
                category="causal_structural",
                scope="structural",
                supported_model_families=["EstimationResultRecord (Stage 7)"],
                assumptions=[
                    "Synthesizes Stage 7 ATE/ATT estimates, adjustment sets, overlap/balance/ESS diagnostics, and contrasts causal effects against predictive feature importance without recomputing estimators.",
                ],
                limitations=[
                    "Observational causal effect estimates remain sensitive to unmeasured confounding and model specification.",
                ],
                produces_causal_evidence=False,
                library_stack=["cif.causal_estimation"],
            ),
            ExplainabilityMethodId.SCM_PATHWAY_DECOMPOSITION: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.SCM_PATHWAY_DECOMPOSITION,
                display_name="SCM Directed Pathway Contribution Decomposition",
                category="causal_structural",
                scope="structural",
                supported_model_families=["SCMModelRecord (Linear Additive-Noise, Stage 8)"],
                assumptions=[
                    "Computes exact directed pathway products prod_{e in path} beta_e across all directed paths from treatment to outcome in a fitted linear additive-noise SCM.",
                ],
                limitations=[
                    "Valid ONLY under linear additive-noise structural equations without interactions or unmeasured confounding.",
                    "Agreement of path sums with SCM total effect verifies algebraic consistency ONLY, not real-world causal truth.",
                ],
                produces_causal_evidence=False,
                library_stack=["networkx", "numpy"],
            ),
            ExplainabilityMethodId.SCM_MEDIATION_ANALYSIS: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.SCM_MEDIATION_ANALYSIS,
                display_name="SCM Mediation & Direct/Indirect Pathway Explanation",
                category="causal_structural",
                scope="structural",
                supported_model_families=["SCMModelRecord (Linear Additive-Noise, Stage 8)"],
                assumptions=[
                    "Decomposes total linear SCM effect into direct edge contribution (T -> Y) and mediator-specific indirect pathway contributions (T -> ... -> M -> ... -> Y).",
                    "Causal mediation interpretation requires sequential ignorability (no unmeasured T-M, M-Y, or treatment-induced M-Y confounders).",
                ],
                limitations=[
                    "When sequential ignorability is not explicitly declared or multiple interdependent mediators exist, returns descriptive candidate-pathway decomposition rather than causally identified mediation.",
                ],
                produces_causal_evidence=False,
                library_stack=["networkx", "numpy"],
            ),
            ExplainabilityMethodId.INTERVENTION_MECHANISM_EXPLANATION: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.INTERVENTION_MECHANISM_EXPLANATION,
                display_name="Do-Operator Intervention Mechanism Explanation",
                category="causal_structural",
                scope="structural",
                supported_model_families=["InterventionResultRecord (Stage 8)"],
                assumptions=[
                    "Explains intervened variable(s), severed incoming parent edges, affected descendants, unchanged variables, and structural equation contributions from a Stage 8 intervention artifact.",
                ],
                limitations=[
                    "Depends directly on structural modularity, linearity, and causal sufficiency of the underlying Stage 8 SCM.",
                ],
                produces_causal_evidence=False,
                library_stack=["networkx"],
            ),
            ExplainabilityMethodId.COUNTERFACTUAL_ABDUCTION_EXPLANATION: ExplainabilityMethodDescriptor(
                method_id=ExplainabilityMethodId.COUNTERFACTUAL_ABDUCTION_EXPLANATION,
                display_name="Individual Counterfactual Abduction-Action-Prediction Explanation",
                category="causal_structural",
                scope="local",
                supported_model_families=["CounterfactualResultRecord (Stage 8)"],
                assumptions=[
                    "Explains unit-level factual observation, abducted exogenous noise (with optional redaction), action applied, descendant propagation, and factual vs. counterfactual outcome difference.",
                ],
                limitations=[
                    "Zero factual reconstruction error does NOT imply individual counterfactual certainty.",
                    "Alternative outcome was never observed; relies on untestable cross-world invariance and additive-noise invertibility.",
                ],
                produces_causal_evidence=False,
                library_stack=["networkx"],
            ),
        }

    def list_methods(self) -> list[ExplainabilityMethodDescriptor]:
        return list(self._methods.values())

    def get_method(self, method_id: ExplainabilityMethodId) -> ExplainabilityMethodDescriptor | None:
        return self._methods.get(method_id)

    def supports_predictive_model(
        self, method_id: ExplainabilityMethodId, algorithm: PredictiveAlgorithmId
    ) -> bool:
        if method_id in (
            ExplainabilityMethodId.MODEL_COEFFICIENTS,
            ExplainabilityMethodId.SHAP_LINEAR_EXACT,
            ExplainabilityMethodId.LOCAL_LINEAR_DECOMPOSITION,
        ):
            return algorithm in LINEAR_MODELS
        if method_id == ExplainabilityMethodId.TREE_FEATURE_IMPORTANCE:
            return algorithm in TREE_MODELS
        if method_id in (
            ExplainabilityMethodId.PERMUTATION_IMPORTANCE,
            ExplainabilityMethodId.SHAP_INTERVENTIONAL_SAMPLING,
        ):
            return algorithm in ALL_PREDICTIVE_MODELS
        return False

    def count(self) -> int:
        return len(self._methods)
