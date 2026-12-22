"""Registry of Stage 11 Evidence, Refutation, Sensitivity, and Robustness Methods."""

from __future__ import annotations

from cif.schemas.evidence import EvidenceMethodDescriptor, EvidenceMethodId


class EvidenceMethodRegistry:
    """Catalog of genuinely implemented Stage 11 methods with explicit assumptions and limitations."""

    def __init__(self) -> None:
        self._methods: dict[EvidenceMethodId, EvidenceMethodDescriptor] = {
            m.method_id: m for m in self._build_catalog()
        }

    @staticmethod
    def _build_catalog() -> list[EvidenceMethodDescriptor]:
        return [
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.RANDOM_COMMON_CAUSE_REFUTATION,
                display_name="Random Common Cause Refutation Test",
                category="refutation",
                assumptions=[
                    "Appending an independent synthetic covariate should leave a correctly specified estimator invariant.",
                ],
                limitations=[
                    "Passing this test checks estimator stability to irrelevant noise ONLY; it NEVER proves absence of confounding.",
                ],
                outputs_summary=["Original vs. perturbed ATEs", "Mean/max relative & absolute drift", "Random seed & variable stats"],
                library_stack=["numpy", "pandas", "scikit-learn"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.PLACEBO_TREATMENT_REFUTATION,
                display_name="Placebo Treatment Refutation Test",
                category="refutation",
                assumptions=[
                    "Replacing treatment with a random type-preserving placebo should yield an effect centered near zero.",
                ],
                limitations=[
                    "A failed placebo test signals possible model misspecification or bias, not proof of a single specific cause.",
                    "A passing placebo test does NOT prove the original causal estimate is unbiased.",
                ],
                outputs_summary=["Mean placebo ATE & empirical SD", "Null-centeredness z-score / p-value", "Placebo method & seed"],
                library_stack=["numpy", "scipy", "scikit-learn"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.PLACEBO_OUTCOME_NEGATIVE_CONTROL,
                display_name="Negative-Control (Placebo Outcome) Test",
                category="refutation",
                assumptions=[
                    "The user-validated negative-control outcome has zero true causal response to treatment under the assumed DAG.",
                ],
                limitations=[
                    "CIF never assumes an arbitrary column is a valid negative control; researcher role validation is mandatory.",
                    "Null effect on one negative control does not rule out confounding on pathways specific to the primary outcome.",
                ],
                outputs_summary=["Estimated placebo-outcome effect, SE, CI, and p-value", "Suspicious association flag"],
                library_stack=["numpy", "scipy", "scikit-learn"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.SUBSAMPLE_STABILITY_REFUTATION,
                display_name="Reproducible Subsample Stability Refutation",
                category="refutation",
                assumptions=[
                    "Estimates on random subsamples of the same dataset should maintain sign and consistent magnitude.",
                ],
                limitations=[
                    "Subsample agreement is NOT independent external replication and cannot detect systematic bias shared across the dataset.",
                ],
                outputs_summary=["Subsample ATE distribution", "Sign consistency rate", "CI overlap & failed repetition count"],
                library_stack=["numpy", "pandas"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.BOOTSTRAP_STABILITY_REFUTATION,
                display_name="Nonparametric Bootstrap Stability Check",
                category="refutation",
                assumptions=[
                    "Observations are approximately i.i.d. draws from the target super-population.",
                ],
                limitations=[
                    "Bootstrap reflects finite-sample sampling uncertainty ONLY — strictly distinct from identification or structural robustness.",
                ],
                outputs_summary=["Empirical bootstrap ATE mean/SD", "Percentile interval", "Sign consistency & failed repetitions"],
                library_stack=["numpy", "pandas"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.PARTIAL_R2_OVB_SENSITIVITY,
                display_name="Partial R^2 Omitted-Variable Bias (Cinelli-Hazlett) Sensitivity",
                category="sensitivity",
                assumptions=[
                    "Linear-in-parameters / asymptotically normal effect estimator with valid standard error and degrees of freedom.",
                ],
                limitations=[
                    "Explores hypothetical omitted confounders ONLY; does NOT detect whether actual hidden confounders exist.",
                ],
                outputs_summary=[
                    "Robustness Value RV_q (zero-crossing & practical threshold)",
                    "Partial R^2 tipping-point contour grid",
                    "Bias-factor adjusted estimates",
                ],
                library_stack=["numpy", "scipy"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.E_VALUE_SENSITIVITY,
                display_name="VanderWeele-Ding E-Value Sensitivity Analysis",
                category="sensitivity",
                assumptions=[
                    "Applies to Risk Ratios directly, Odds Ratios under documented rare-outcome/sqrt approximations, or Risk Differences ONLY with valid baseline risk p0.",
                ],
                limitations=[
                    "Never applied blindly to raw continuous ATEs.",
                    "E-values summarize hypothetical confounder strength needed to explain away an association; they NEVER prove unmeasured confounding is absent.",
                ],
                outputs_summary=["Converted RR", "Point-estimate E-value", "CI-limit E-value closest to null", "Conversion assumptions"],
                library_stack=["numpy"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.ROSENBAUM_BOUNDS_SENSITIVITY,
                display_name="Rosenbaum Hidden-Bias Sensitivity Bounds (Matched Pairs)",
                category="sensitivity",
                assumptions=[
                    "Valid 1:1 matched observational pairs with continuous/ordinal paired outcome differences.",
                    "Hidden bias shifts treatment odds ratio within matched pairs by at most Gamma >= 1.0.",
                ],
                limitations=[
                    "Refused for unmatched designs or arbitrary estimator outputs.",
                    "Gamma is a hypothetical sensitivity parameter, NOT a directly measured confounder strength.",
                ],
                outputs_summary=["Wilcoxon signed-rank test statistic", "Upper & lower p-value bounds across Gamma grid", "Tipping-point Gamma*"],
                library_stack=["numpy", "scipy"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.ALTERNATIVE_ADJUSTMENT_SET_ROBUSTNESS,
                display_name="Alternative Valid Adjustment-Set Robustness",
                category="robustness",
                assumptions=[
                    "Compares ONLY adjustment sets verified as graphically valid by Stage 6 identification.",
                ],
                limitations=[
                    "Rejects arbitrary covariate subsets outside the identified graph; agreement still assumes the candidate DAG is correct.",
                ],
                outputs_summary=["Per-set ATE/SE/CI", "Sign consistency & spread", "Sensitive variable attribution"],
                library_stack=["numpy", "pandas"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.ESTIMATOR_ROBUSTNESS_COMPARISON,
                display_name="Cross-Estimator Robustness Comparison",
                category="robustness",
                assumptions=[
                    "Consumes persisted Stage 7 estimation artifacts across G-computation, IPTW, PSM, AIPW, and Linear Adjustment.",
                ],
                limitations=[
                    "Estimator agreement NEVER proves causal validity because all backdoor estimators share unconfoundedness & graph assumptions.",
                    "Never silently substitutes or reruns failed estimators.",
                ],
                outputs_summary=["Sign consistency", "ATE range & CI overlap", "Overlap/balance comparison across estimators"],
                library_stack=["numpy"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.GRAPH_CPDAG_ORIENTATION_ROBUSTNESS,
                display_name="Graph & CPDAG Admissible-Orientation Robustness",
                category="robustness",
                assumptions=[
                    "Evaluates admissible DAG extensions of a Stage 4/5 CPDAG up to explicit safe enumeration limits.",
                ],
                limitations=[
                    "Never silently forces unresolved CPDAG orientations or invents latent variables.",
                    "Reports explicit incomplete/truncated status when enumeration limit is reached.",
                ],
                outputs_summary=["Admissible orientations evaluated", "Adjustment-set invariance", "Range of implied ATEs across orientations"],
                library_stack=["networkx", "numpy"],
            ),
            EvidenceMethodDescriptor(
                method_id=EvidenceMethodId.SPECIFICATION_DATA_ROBUSTNESS,
                display_name="Specification & Data Perturbation Robustness",
                category="robustness",
                assumptions=[
                    "Re-estimates under documented alternative functional forms, trimming quantiles, propensity clipping bounds, and subsamples without mutating source data.",
                ],
                limitations=[
                    "Never cherry-picks preferred specifications; explicitly flags sign flips or large magnitude shifts.",
                ],
                outputs_summary=["Per-specification ATE/SE/CI", "Sign flip indicator", "Spread across specifications"],
                library_stack=["numpy", "pandas", "scikit-learn"],
            ),
        ]

    def list_methods(self) -> list[EvidenceMethodDescriptor]:
        return list(self._methods.values())

    def get_method(self, method_id: EvidenceMethodId) -> EvidenceMethodDescriptor | None:
        return self._methods.get(method_id)
