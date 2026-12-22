"""Registry of Stage 10 Reliability, Calibration, Uncertainty, and Shift Evaluation Methods."""

from __future__ import annotations

from cif.schemas.reliability import ReliabilityMethodDescriptor, ReliabilityMethodId


class ReliabilityMethodRegistry:
    """Catalog of genuinely implemented Stage 10 methods with explicit assumptions and limitations."""

    def __init__(self) -> None:
        self._methods: dict[ReliabilityMethodId, ReliabilityMethodDescriptor] = {
            m.method_id: m for m in self._build_catalog()
        }

    @staticmethod
    def _build_catalog() -> list[ReliabilityMethodDescriptor]:
        return [
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.CLASSIFICATION_CALIBRATION_DIAGNOSTICS,
                display_name="Classification Calibration & Reliability Diagram Diagnostics",
                category="calibration",
                assumptions=[
                    "Evaluation observations are drawn from the target population of interest.",
                    "Observed binary or multiclass labels are accurate (no unmodeled label noise).",
                ],
                limitations=[
                    "Expected Calibration Error (ECE) depends on bin count/scheme and is finite-sample biased.",
                    "Small sample sizes or severe class imbalance make bin-level reliability diagrams noisy.",
                    "Probability calibration is strictly associational and NEVER establishes causal validity.",
                ],
                outputs_summary=[
                    "Brier score",
                    "Log loss",
                    "ECE & MCE",
                    "Reliability diagram bins",
                    "Calibration slope & intercept",
                    "ROC-AUC (when applicable)",
                ],
                library_stack=["scikit-learn", "numpy", "scipy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.PLATT_SCALING_CALIBRATION,
                display_name="Platt Scaling (Logistic Sigmoid Recalibration)",
                category="calibration",
                assumptions=[
                    "Miscalibration follows a monotone logistic/sigmoid distortion of raw scores.",
                    "Calibration parameters are fitted strictly on a held-out calibration split separate from final evaluation.",
                ],
                limitations=[
                    "Can underfit non-sigmoidal miscalibration shapes.",
                    "Evaluated on same-split data only with an explicit leakage warning when no validation split exists.",
                    "Recalibration improves predictive probability alignment ONLY; it has zero causal effect.",
                ],
                outputs_summary=["Pre/post Brier, Log loss, ECE, MCE", "Fitted logistic slope & intercept"],
                library_stack=["scikit-learn", "numpy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.ISOTONIC_REGRESSION_CALIBRATION,
                display_name="Isotonic Regression Calibration",
                category="calibration",
                assumptions=[
                    "True conditional probability is a non-decreasing function of raw model scores.",
                    "Adequate calibration split size (typically n >= 200) to avoid step-function overfitting.",
                ],
                limitations=[
                    "Prone to overfitting on small calibration splits (explicitly flagged when n < 100).",
                    "Does not improve discrimination (ROC-AUC) or causal validity.",
                ],
                outputs_summary=["Pre/post Brier, Log loss, ECE, MCE", "Monotone calibration curve"],
                library_stack=["scikit-learn", "numpy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.REGRESSION_INTERVAL_CALIBRATION,
                display_name="Regression Residual & Split-Conformal Interval Calibration",
                category="predictive",
                assumptions=[
                    "Calibration and evaluation residuals are approximately exchangeable.",
                    "Constant-width split-conformal intervals assume approximate homoscedasticity for local coverage.",
                ],
                limitations=[
                    "Marginal coverage guarantees do not guarantee conditional coverage in sparse feature regions.",
                    "Heteroscedasticity or covariate shift can cause under-coverage on new subgroups.",
                ],
                outputs_summary=[
                    "MAE, RMSE",
                    "Empirical vs. nominal interval coverage",
                    "Average interval width",
                    "Residual skewness, kurtosis, and homoscedasticity check",
                ],
                library_stack=["numpy", "scipy", "scikit-learn"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.PREDICTIVE_UNCERTAINTY_QUANTIFICATION,
                display_name="Predictive Uncertainty Quantification (Bootstrap / Ensemble / Residual)",
                category="uncertainty",
                assumptions=[
                    "Bootstrap resampling approximates finite-sample estimator variability (epistemic component).",
                    "Held-out residual variance or predictive entropy approximates outcome noise (aleatoric component).",
                ],
                limitations=[
                    "Not every estimator supports full epistemic/aleatoric decomposition; unsupported components are marked unavailable.",
                    "Does not capture model misspecification, unmeasured confounding, or out-of-distribution shift.",
                ],
                outputs_summary=[
                    "Epistemic uncertainty (bootstrap / tree ensemble std where supported)",
                    "Aleatoric uncertainty (residual std / predictive entropy where supported)",
                    "Prediction intervals & seed reproducibility metadata",
                ],
                library_stack=["scikit-learn", "numpy", "scipy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.CAUSAL_EFFECT_RELIABILITY_AUDIT,
                display_name="Causal Effect & Identification Reliability Audit",
                category="causal",
                assumptions=[
                    "Audits persisted Stage 6 identification and Stage 7 estimation artifacts without mutating them.",
                    "Causal reliability requires valid identification, positivity/overlap, adequate ESS, and covariate balance.",
                ],
                limitations=[
                    "Cannot rule out unmeasured confounding or graph misspecification from observational data.",
                    "Estimator agreement or narrow confidence intervals NEVER prove causal validity.",
                ],
                outputs_summary=[
                    "Separated findings across identification, positivity/overlap, ESS/weights, balance, and statistical precision",
                    "Observational vs. experimental scope disclaimers",
                ],
                library_stack=["numpy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.SCM_STRUCTURAL_RELIABILITY_AUDIT,
                display_name="Structural Causal Model (SCM) Fit & Residual Reliability Audit",
                category="scm",
                assumptions=[
                    "Current SCM engine assumes acyclic directed linear additive-noise equations X_i = f_i(PA_i, U_i).",
                ],
                limitations=[
                    "Strong equation R^2 measures in-sample predictive fit ONLY and does not validate causal direction.",
                    "Nonlinear, interaction, non-additive-noise, and latent-variable SCMs are unsupported and explicitly flagged.",
                ],
                outputs_summary=[
                    "Per-equation fit & residual distribution diagnostics",
                    "Observed mean/std reproduction check",
                    "Condition number / collinearity & functional-form caveats",
                ],
                library_stack=["numpy", "scipy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.COUNTERFACTUAL_RELIABILITY_AUDIT,
                display_name="Intervention & Individual Counterfactual Reliability Audit",
                category="counterfactual",
                assumptions=[
                    "Individual counterfactuals require structural equation correctness, abduction identifiability, and noise invariance.",
                ],
                limitations=[
                    "Zero factual reconstruction error is an algebraic identity of ANM abduction and does NOT prove counterfactual accuracy.",
                    "Model-generated counterfactuals are NEVER observed facts.",
                ],
                outputs_summary=[
                    "Factual reconstruction check",
                    "Intervention support & extrapolation audit",
                    "Rung 1/2/3 epistemic separation & abduction/invariance caveats",
                ],
                library_stack=["numpy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.DISTRIBUTION_SHIFT_EVALUATOR,
                display_name="Covariate, Prior & Concept Distribution Shift Evaluator",
                category="distribution_shift",
                assumptions=[
                    "PSI uses explicit reference-quantile bins with documented Laplace smoothing to prevent log(0).",
                    "Concept drift requires observed outcome labels in both reference and evaluation datasets.",
                ],
                limitations=[
                    "Unlabeled evaluation datasets CANNOT establish concept drift.",
                    "Low covariate shift does NOT prove causal transportability across populations.",
                ],
                outputs_summary=[
                    "Numeric PSI, Wasserstein distance, SMD",
                    "Categorical frequency delta & Total Variation Distance",
                    "Missingness rate delta",
                    "Label/prior shift & predictive performance drift (when labeled)",
                ],
                library_stack=["numpy", "pandas", "scipy"],
            ),
            ReliabilityMethodDescriptor(
                method_id=ReliabilityMethodId.INTEGRATED_RELIABILITY_GATE,
                display_name="Rule-Based Multi-Dimensional Reliability Gate & 7-Way Uncertainty Decomposition",
                category="gate",
                assumptions=[
                    "Evaluates explicit, configurable threshold rules across every evaluated dimension without hidden weights.",
                    "Missing dimensions are never treated as passing; critical causal/structural failures always propagate.",
                ],
                limitations=[
                    "Provides reliability findings and abstention signals only; Stage 11 refutation and Stage 13 full abstention remain unimplemented.",
                ],
                outputs_summary=[
                    "Rule-based ReliabilityGateStatus",
                    "Per-dimension ReliabilityFindings",
                    "7-component UncertaintyDecompositionReport",
                ],
                library_stack=["pydantic"],
            ),
        ]

    def list_methods(self) -> list[ReliabilityMethodDescriptor]:
        return list(self._methods.values())

    def get_method(self, method_id: ReliabilityMethodId) -> ReliabilityMethodDescriptor | None:
        return self._methods.get(method_id)
