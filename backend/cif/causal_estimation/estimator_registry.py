"""Stage 7 Estimator Registry and 5 Statistically Grounded Baseline Estimators.

Implemented estimators:
1. outcome_regression_g_computation (Outcome Regression / G-Computation)
2. iptw (Stabilized Hajek Inverse Probability of Treatment Weighting)
3. propensity_score_matching (Logit Propensity Nearest-Neighbor Matching with Caliper)
4. doubly_robust_aipw (Augmented Inverse Probability Weighting with optional K-fold cross-fitting)
5. linear_adjustment (OLS with HC3 heteroskedasticity-robust sandwich SEs)
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cif.causal_estimation.uncertainty_service import UncertaintyAssessmentService
from cif.schemas.causal import EstimandType
from cif.schemas.causal_estimation import (
    EffectQuantityEstimate,
    EstimationConfig,
    EstimatorDescriptor,
    EstimatorId,
    MatchingDiagnostics,
    NuisanceModelType,
    PropensityOverlapDiagnostics,
    WeightDiagnostics,
)


@dataclass
class EstimatorExecutionOutput:
    """Structured numerical output returned by a concrete estimator runner."""

    ate: EffectQuantityEstimate
    att: EffectQuantityEstimate
    effective_sample_size: float | None
    model_specification: dict[str, Any]
    model_converged: bool = True
    convergence_notes: list[str] = field(default_factory=list)
    propensity_overlap: PropensityOverlapDiagnostics = field(default_factory=PropensityOverlapDiagnostics)
    weight_diagnostics: WeightDiagnostics = field(default_factory=WeightDiagnostics)
    matching_diagnostics: MatchingDiagnostics = field(default_factory=MatchingDiagnostics)
    weights_for_balance: np.ndarray | None = None
    matched_treated_idx: np.ndarray | None = None
    matched_control_idx: np.ndarray | None = None
    positivity_refusal_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


def _is_binary_outcome(y: np.ndarray) -> bool:
    uniq = sorted(float(v) for v in np.unique(y))
    return uniq == [0.0, 1.0]


def _build_propensity_pipeline(model_type: NuisanceModelType, seed: int) -> Pipeline:
    if model_type == NuisanceModelType.RANDOM_FOREST:
        clf = RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=seed)
        return Pipeline([("model", clf)])
    if model_type == NuisanceModelType.GRADIENT_BOOSTING:
        clf = GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=seed)
        return Pipeline([("model", clf)])
    # Default: regularized LogisticRegression with StandardScaler
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    return Pipeline([("scaler", StandardScaler()), ("model", clf)])


def _build_outcome_pipeline(model_type: NuisanceModelType, is_binary_y: bool, seed: int) -> Pipeline:
    if is_binary_y:
        if model_type == NuisanceModelType.RANDOM_FOREST:
            return Pipeline([("model", RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=seed))])
        if model_type == NuisanceModelType.GRADIENT_BOOSTING:
            return Pipeline([("model", GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=seed))])
        return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=seed))])

    if model_type == NuisanceModelType.LINEAR_REGRESSION:
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if model_type == NuisanceModelType.RANDOM_FOREST:
        return Pipeline([("model", RandomForestRegressor(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=seed))])
    if model_type == NuisanceModelType.GRADIENT_BOOSTING:
        return Pipeline([("model", GradientBoostingRegressor(n_estimators=60, max_depth=3, random_state=seed))])
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=seed))])


def _predict_expected_outcome(model: Pipeline, X: np.ndarray, is_binary_y: bool) -> np.ndarray:
    if is_binary_y:
        probs = model.predict_proba(X)
        return probs[:, 1].astype(float)
    return model.predict(X).astype(float)


def _fit_propensity_scores(
    X: np.ndarray,
    t: np.ndarray,
    model_type: NuisanceModelType,
    seed: int,
    clip_min: float,
    clip_max: float,
) -> tuple[np.ndarray, np.ndarray, bool, list[str]]:
    notes: list[str] = []
    converged = True
    if X.shape[1] == 0:
        p = float(np.mean(t))
        raw = np.full(len(t), p, dtype=float)
        clipped = np.clip(raw, clip_min, clip_max)
        notes.append("Empty adjustment set: constant marginal propensity score used.")
        return raw, clipped, True, notes

    pipe = _build_propensity_pipeline(model_type, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X, t.astype(int))
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                converged = False
                notes.append(f"Propensity model convergence warning: {w.message}")

    raw = pipe.predict_proba(X)[:, 1].astype(float)
    clipped = np.clip(raw, clip_min, clip_max)
    return raw, clipped, converged, notes


class CausalEstimatorRunner(ABC):
    """Base interface for all Phase 5 causal effect estimators."""

    descriptor: EstimatorDescriptor

    @abstractmethod
    def estimate(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_vars: list[str],
        config: EstimationConfig,
        uncertainty: UncertaintyAssessmentService,
    ) -> EstimatorExecutionOutput:
        """Fit estimator and return ATE/ATT estimates, uncertainty, and diagnostics."""


class OutcomeRegressionGComputationEstimator(CausalEstimatorRunner):
    """Standardization / G-computation via outcome regression mu(T, X) with bootstrap CIs."""

    descriptor = EstimatorDescriptor(
        estimator_id=EstimatorId.OUTCOME_REGRESSION_G_COMPUTATION,
        display_name="Outcome Regression / G-Computation",
        family="outcome_modeling",
        supported_treatment_types=["binary (0/1)"],
        supported_outcome_types=["continuous", "binary (0/1)"],
        supported_estimands=[EstimandType.ATE, EstimandType.ATT],
        statistical_assumptions=[
            "Conditional exchangeability given the Stage 6 backdoor adjustment set.",
            "Correct specification of the conditional outcome expectation E[Y | T, X] for both arms.",
            "Positivity / common support so predictions do not extrapolate outside observed covariate support.",
            "Consistency / SUTVA.",
        ],
        data_requirements=[
            "Binary 0/1 treatment column.",
            "Numeric continuous or binary 0/1 outcome column.",
            "Complete numeric adjustment covariates (per explicit missing-data policy).",
        ],
        known_limitations=[
            "Sensitive to outcome model misspecification and extrapolation in regions with poor covariate overlap.",
            "Does not explicitly balance covariate distributions via weighting; inspect balance diagnostics.",
            "Bootstrap SEs for flexible ML nuisance models (RF/GBR) can under-cover if regularization bias is large.",
        ],
        default_parameters={"outcome_model": "ridge (or logistic_regression for binary Y)", "bootstrap_replicates": 100},
        library_stack=["scikit-learn", "numpy", "scipy"],
    )

    def estimate(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_vars: list[str],
        config: EstimationConfig,
        uncertainty: UncertaintyAssessmentService,
    ) -> EstimatorExecutionOutput:
        y = df[outcome].to_numpy(dtype=float)
        t = df[treatment].to_numpy(dtype=float)
        is_bin_y = _is_binary_outcome(y)
        chosen_model = config.outcome_model or (
            NuisanceModelType.LOGISTIC_REGRESSION if is_bin_y else NuisanceModelType.RIDGE
        )
        converged = True
        conv_notes: list[str] = []

        def _fit_and_contrast(sub_df: pd.DataFrame) -> tuple[float | None, float | None]:
            nonlocal converged
            t_s = sub_df[treatment].to_numpy(dtype=float)
            y_s = sub_df[outcome].to_numpy(dtype=float)
            if np.sum(t_s == 1) < 2 or np.sum(t_s == 0) < 2:
                return None, None
            if len(adjustment_vars) == 0:
                ate_v = float(np.mean(y_s[t_s == 1]) - np.mean(y_s[t_s == 0]))
                return ate_v, ate_v

            X_s = sub_df[adjustment_vars].to_numpy(dtype=float)
            # Fit separate arm models mu_1(X) and mu_0(X) (T-learner g-computation) to avoid forcing constant effect
            m1 = _build_outcome_pipeline(chosen_model, is_bin_y, config.random_seed)
            m0 = _build_outcome_pipeline(chosen_model, is_bin_y, config.random_seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                m1.fit(X_s[t_s == 1], y_s[t_s == 1])
                m0.fit(X_s[t_s == 0], y_s[t_s == 0])
                for w in caught:
                    if issubclass(w.category, ConvergenceWarning):
                        converged = False
                        conv_notes.append(str(w.message))

            mu1 = _predict_expected_outcome(m1, X_s, is_bin_y)
            mu0 = _predict_expected_outcome(m0, X_s, is_bin_y)
            diff = mu1 - mu0
            ate_v = float(np.mean(diff))
            att_v = float(np.mean(diff[t_s == 1]))
            return ate_v, att_v

        point_ate, point_att = _fit_and_contrast(df)
        ate_est, att_est, boot_warnings = uncertainty.bootstrap_ate_att(
            df,
            point_ate,
            point_att,
            _fit_and_contrast,
            n_replicates=config.bootstrap_replicates,
            confidence_level=config.confidence_level,
            random_seed=config.random_seed,
        )

        # Also run diagnostic propensity overlap check so G-comp never hides severe extrapolation!
        X_all = df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(df), 0))
        raw_ps, clip_ps, _, ps_notes = _fit_propensity_scores(
            X_all, t, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
        )
        overlap = uncertainty.assess_propensity_overlap(
            t, raw_ps, clip_ps, clip_min=config.propensity_clip_min, clip_max=config.propensity_clip_max
        )
        all_warnings = list(boot_warnings) + list(overlap.warnings)
        refusal = None
        if config.strict_positivity_refusal and overlap.share_outside_common_support is not None:
            if overlap.share_outside_common_support > config.max_outside_support_fraction:
                refusal = (
                    f"Severe positivity / overlap violation: {overlap.share_outside_common_support * 100:.1f}% "
                    f"of observations lie outside common propensity support (threshold "
                    f"{config.max_outside_support_fraction * 100:.1f}%). Refusing G-computation extrapolation."
                )

        return EstimatorExecutionOutput(
            ate=ate_est,
            att=att_est,
            effective_sample_size=float(len(df)),
            model_specification={
                "estimator": "T-learner G-Computation (separate mu_1(X), mu_0(X) standardization)",
                "outcome_model": chosen_model.value,
                "binary_outcome": is_bin_y,
                "adjustment_variables": adjustment_vars,
                "bootstrap_replicates": config.bootstrap_replicates,
            },
            model_converged=converged,
            convergence_notes=conv_notes + ps_notes,
            propensity_overlap=overlap,
            positivity_refusal_reason=refusal,
            warnings=all_warnings,
        )


class IPTWEstimator(CausalEstimatorRunner):
    """Stabilized Hajek Inverse Probability of Treatment Weighting (ATE & ATT)."""

    descriptor = EstimatorDescriptor(
        estimator_id=EstimatorId.IPTW,
        display_name="Inverse Probability of Treatment Weighting (IPTW)",
        family="propensity_weighting",
        supported_treatment_types=["binary (0/1)"],
        supported_outcome_types=["continuous", "binary (0/1)"],
        supported_estimands=[EstimandType.ATE, EstimandType.ATT],
        statistical_assumptions=[
            "Conditional exchangeability given the Stage 6 backdoor adjustment set.",
            "Correct specification of the propensity score model P(T=1 | X).",
            "Strict positivity: 0 < P(T=1 | X) < 1 everywhere in covariate support.",
            "Consistency / SUTVA.",
        ],
        data_requirements=[
            "Binary 0/1 treatment column with overlap across covariates.",
            "Numeric outcome column and complete numeric adjustment covariates.",
        ],
        known_limitations=[
            "Highly unstable when propensity scores approach 0 or 1 (extreme weights reduce Effective Sample Size).",
            "Propensity clipping trades variance for bias; clipped estimates target a truncated population.",
            "Relies solely on propensity model accuracy (not doubly robust).",
        ],
        default_parameters={
            "propensity_model": "logistic_regression",
            "stabilized_hajek": True,
            "propensity_clip_min": 0.01,
            "propensity_clip_max": 0.99,
        },
        library_stack=["scikit-learn", "numpy", "scipy"],
    )

    @staticmethod
    def _compute_iptw(
        t: np.ndarray, y: np.ndarray, ps: np.ndarray
    ) -> tuple[float, float, np.ndarray]:
        p_treat = float(np.mean(t))
        # Stabilized Hajek ATE weights
        w_ate = np.where(t == 1, p_treat / ps, (1.0 - p_treat) / (1.0 - ps))
        mu1 = float(np.sum(w_ate[t == 1] * y[t == 1]) / np.sum(w_ate[t == 1]))
        mu0 = float(np.sum(w_ate[t == 0] * y[t == 0]) / np.sum(w_ate[t == 0]))
        ate = mu1 - mu0

        # ATT weights: 1 for treated, e(X)/(1-e(X)) for control
        w_att_c = ps[t == 0] / (1.0 - ps[t == 0])
        mu1_att = float(np.mean(y[t == 1]))
        mu0_att = float(np.sum(w_att_c * y[t == 0]) / np.sum(w_att_c))
        att = mu1_att - mu0_att
        return ate, att, w_ate

    def estimate(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_vars: list[str],
        config: EstimationConfig,
        uncertainty: UncertaintyAssessmentService,
    ) -> EstimatorExecutionOutput:
        t = df[treatment].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=float)
        X = df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(df), 0))

        raw_ps, clip_ps, converged, conv_notes = _fit_propensity_scores(
            X, t, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
        )
        point_ate, point_att, w_ate = self._compute_iptw(t, y, clip_ps)
        # Also evaluate unclipped weights for honest extreme-weight diagnostics
        safe_raw = np.clip(raw_ps, 1e-6, 1.0 - 1e-6)
        unclipped_w = np.where(t == 1, 1.0 / safe_raw, 1.0 / (1.0 - safe_raw))

        overlap = uncertainty.assess_propensity_overlap(
            t, raw_ps, clip_ps, clip_min=config.propensity_clip_min, clip_max=config.propensity_clip_max
        )
        weight_diag = uncertainty.assess_weights(t, unclipped_w)

        refusal = None
        if config.strict_positivity_refusal:
            if (
                overlap.share_outside_common_support is not None
                and overlap.share_outside_common_support > config.max_outside_support_fraction
            ):
                refusal = (
                    f"Severe positivity violation for IPTW: {overlap.share_outside_common_support * 100:.1f}% "
                    f"of observations lie outside common propensity support (threshold "
                    f"{config.max_outside_support_fraction * 100:.1f}%)."
                )
            elif (
                overlap.share_clipped is not None
                and overlap.share_clipped > config.max_outside_support_fraction
            ):
                refusal = (
                    f"Severe near-positivity violation for IPTW: {overlap.share_clipped * 100:.1f}% "
                    f"of raw propensity scores exceed clipping bounds [{config.propensity_clip_min}, "
                    f"{config.propensity_clip_max}]."
                )
            elif weight_diag.extreme_weight_fraction > config.max_extreme_weight_fraction:
                refusal = (
                    f"Severe extreme-weight instability for IPTW: {weight_diag.extreme_weight_fraction * 100:.1f}% "
                    f"of unclipped inverse-probability weights exceed 20.0 (max={weight_diag.weight_max}, "
                    f"threshold={config.max_extreme_weight_fraction * 100:.1f}%)."
                )
            elif weight_diag.ess_ratio is not None and weight_diag.ess_ratio < 0.20:
                refusal = (
                    f"Severe Effective Sample Size collapse for IPTW: Kish ESS ratio={weight_diag.ess_ratio:.3f} "
                    f"(ESS={weight_diag.effective_sample_size_total:.1f} of n={len(df)}, max_weight={weight_diag.weight_max})."
                )

        if refusal is not None:
            return EstimatorExecutionOutput(
                ate=uncertainty.build_unavailable_effect(EstimandType.ATE, config.confidence_level, refusal),
                att=uncertainty.build_unavailable_effect(EstimandType.ATT, config.confidence_level, refusal),
                effective_sample_size=weight_diag.effective_sample_size_total,
                model_specification={
                    "estimator": "Stabilized Hajek IPTW",
                    "propensity_model": config.propensity_model.value,
                    "clip_bounds": [config.propensity_clip_min, config.propensity_clip_max],
                },
                model_converged=converged,
                convergence_notes=conv_notes,
                propensity_overlap=overlap,
                weight_diagnostics=weight_diag,
                weights_for_balance=w_ate,
                positivity_refusal_reason=refusal,
                warnings=list(overlap.warnings) + list(weight_diag.warnings),
            )

        def _boot_fn(sub_df: pd.DataFrame) -> tuple[float | None, float | None]:
            t_b = sub_df[treatment].to_numpy(dtype=float)
            y_b = sub_df[outcome].to_numpy(dtype=float)
            if np.sum(t_b == 1) < 2 or np.sum(t_b == 0) < 2:
                return None, None
            X_b = sub_df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(sub_df), 0))
            _, ps_b, _, _ = _fit_propensity_scores(
                X_b, t_b, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
            )
            a_b, att_b, _ = self._compute_iptw(t_b, y_b, ps_b)
            return a_b, att_b

        ate_est, att_est, boot_warnings = uncertainty.bootstrap_ate_att(
            df,
            point_ate,
            point_att,
            _boot_fn,
            n_replicates=config.bootstrap_replicates,
            confidence_level=config.confidence_level,
            random_seed=config.random_seed,
        )

        return EstimatorExecutionOutput(
            ate=ate_est,
            att=att_est,
            effective_sample_size=weight_diag.effective_sample_size_total,
            model_specification={
                "estimator": "Stabilized Hajek IPTW",
                "propensity_model": config.propensity_model.value,
                "propensity_clip_bounds": [config.propensity_clip_min, config.propensity_clip_max],
                "adjustment_variables": adjustment_vars,
                "bootstrap_replicates": config.bootstrap_replicates,
            },
            model_converged=converged,
            convergence_notes=conv_notes,
            propensity_overlap=overlap,
            weight_diagnostics=weight_diag,
            weights_for_balance=w_ate,
            warnings=list(overlap.warnings) + list(weight_diag.warnings) + list(boot_warnings),
        )


class PropensityScoreMatchingEstimator(CausalEstimatorRunner):
    """Nearest-neighbor logit propensity score matching with caliper (ATT + optional ATE)."""

    descriptor = EstimatorDescriptor(
        estimator_id=EstimatorId.PROPENSITY_SCORE_MATCHING,
        display_name="Propensity Score Matching (Nearest-Neighbor with Caliper)",
        family="matching",
        supported_treatment_types=["binary (0/1)"],
        supported_outcome_types=["continuous", "binary (0/1)"],
        supported_estimands=[EstimandType.ATT, EstimandType.ATE],
        statistical_assumptions=[
            "Conditional exchangeability given the Stage 6 backdoor adjustment set.",
            "Correct specification of the propensity score model P(T=1 | X).",
            "Sufficient common support so treated units have close control matches within caliper.",
            "Consistency / SUTVA.",
        ],
        data_requirements=[
            "Binary 0/1 treatment column.",
            "Numeric outcome and complete numeric adjustment covariates.",
        ],
        known_limitations=[
            "Unmatched units dropped by the caliper alter the target estimand from population ATT/ATE to matched ATT/ATE.",
            "Matching on a scalar propensity score can still leave multidimensional covariate imbalance if propensity is misspecified.",
            "Nonparametric bootstrap for matching with replacement can be slightly non-exact; inspect matched balance SMDs closely.",
        ],
        default_parameters={
            "propensity_model": "logistic_regression",
            "matching_k_neighbors": 1,
            "matching_caliper_std": 0.2,
            "matching_with_replacement": True,
        },
        library_stack=["scikit-learn", "numpy", "scipy"],
    )

    @staticmethod
    def _match_once(
        t: np.ndarray,
        y: np.ndarray,
        ps: np.ndarray,
        k_neighbors: int,
        caliper_std: float | None,
    ) -> tuple[float | None, float | None, np.ndarray, np.ndarray, MatchingDiagnostics]:
        logit_ps = np.log(ps / (1.0 - ps))
        logit_sd = float(np.std(logit_ps, ddof=1)) if len(logit_ps) > 1 else 0.0
        caliper = (caliper_std * logit_sd) if (caliper_std is not None and logit_sd > 1e-12) else None

        t_idx = np.where(t == 1)[0]
        c_idx = np.where(t == 0)[0]
        k_t = min(k_neighbors, len(c_idx))
        k_c = min(k_neighbors, len(t_idx))

        nn_c = NearestNeighbors(n_neighbors=k_t, metric="euclidean").fit(logit_ps[c_idx].reshape(-1, 1))
        dists_t, nbrs_t = nn_c.kneighbors(logit_ps[t_idx].reshape(-1, 1))

        matched_t_list: list[int] = []
        matched_c_list: list[int] = []
        att_diffs: list[float] = []
        matched_dists: list[float] = []

        for i, ti in enumerate(t_idx):
            valid_c = [
                (c_idx[nbrs_t[i, j]], float(dists_t[i, j]))
                for j in range(k_t)
                if caliper is None or dists_t[i, j] <= caliper
            ]
            if not valid_c:
                continue
            matched_t_list.append(int(ti))
            for ci, d_val in valid_c:
                matched_c_list.append(int(ci))
                matched_dists.append(d_val)
            att_diffs.append(float(y[ti] - np.mean([y[ci] for ci, _ in valid_c])))

        att_val = float(np.mean(att_diffs)) if att_diffs else None

        # Bidirectional matching for ATE (also match controls to treated)
        nn_t = NearestNeighbors(n_neighbors=k_c, metric="euclidean").fit(logit_ps[t_idx].reshape(-1, 1))
        dists_c, nbrs_c = nn_t.kneighbors(logit_ps[c_idx].reshape(-1, 1))
        atc_diffs: list[float] = []
        for i, ci in enumerate(c_idx):
            valid_t = [
                t_idx[nbrs_c[i, j]]
                for j in range(k_c)
                if caliper is None or dists_c[i, j] <= caliper
            ]
            if not valid_t:
                continue
            atc_diffs.append(float(np.mean([y[ti] for ti in valid_t]) - y[ci]))

        if att_diffs and atc_diffs:
            all_diffs = att_diffs + atc_diffs
            ate_val: float | None = float(np.mean(all_diffs))
        else:
            ate_val = None

        unmatched_t = len(t_idx) - len(matched_t_list)
        match_warnings: list[str] = []
        if unmatched_t > 0:
            match_warnings.append(
                f"{unmatched_t} of {len(t_idx)} treated unit(s) could not be matched within caliper "
                f"({caliper:.4f} logit SD)." if caliper is not None else f"{unmatched_t} treated unit(s) unmatched."
            )
        if len(matched_t_list) < 5:
            match_warnings.append("Fewer than 5 treated units matched within caliper; matching estimate is unreliable.")

        diag = MatchingDiagnostics(
            applicable=True,
            matched_treated_count=len(matched_t_list),
            unmatched_treated_count=unmatched_t,
            matched_control_count=len(set(matched_c_list)),
            caliper_used=round(caliper, 6) if caliper is not None else None,
            mean_match_distance=round(float(np.mean(matched_dists)), 6) if matched_dists else None,
            warnings=match_warnings,
        )
        return (
            ate_val,
            att_val,
            np.asarray(matched_t_list, dtype=int),
            np.asarray(matched_c_list, dtype=int),
            diag,
        )

    def estimate(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_vars: list[str],
        config: EstimationConfig,
        uncertainty: UncertaintyAssessmentService,
    ) -> EstimatorExecutionOutput:
        t = df[treatment].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=float)
        X = df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(df), 0))

        raw_ps, clip_ps, converged, conv_notes = _fit_propensity_scores(
            X, t, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
        )
        overlap = uncertainty.assess_propensity_overlap(
            t, raw_ps, clip_ps, clip_min=config.propensity_clip_min, clip_max=config.propensity_clip_max
        )

        point_ate, point_att, mt_idx, mc_idx, match_diag = self._match_once(
            t, y, clip_ps, config.matching_k_neighbors, config.matching_caliper_std
        )

        refusal = None
        if config.strict_positivity_refusal:
            if match_diag.matched_treated_count < 5:
                refusal = (
                    f"Propensity score matching refused: only {match_diag.matched_treated_count} treated unit(s) "
                    "matched within caliper (severe lack of common support)."
                )
            elif (
                overlap.share_outside_common_support is not None
                and overlap.share_outside_common_support > config.max_outside_support_fraction
            ):
                refusal = (
                    f"Severe positivity / overlap violation for PSM: "
                    f"{overlap.share_outside_common_support * 100:.1f}% outside common propensity support."
                )

        if refusal is not None:
            return EstimatorExecutionOutput(
                ate=uncertainty.build_unavailable_effect(EstimandType.ATE, config.confidence_level, refusal),
                att=uncertainty.build_unavailable_effect(EstimandType.ATT, config.confidence_level, refusal),
                effective_sample_size=float(match_diag.matched_treated_count + match_diag.matched_control_count),
                model_specification={"estimator": "Logit Propensity Score Matching", "caliper_std": config.matching_caliper_std},
                model_converged=converged,
                convergence_notes=conv_notes,
                propensity_overlap=overlap,
                matching_diagnostics=match_diag,
                matched_treated_idx=mt_idx,
                matched_control_idx=mc_idx,
                positivity_refusal_reason=refusal,
                warnings=list(overlap.warnings) + list(match_diag.warnings),
            )

        def _boot_fn(sub_df: pd.DataFrame) -> tuple[float | None, float | None]:
            t_b = sub_df[treatment].to_numpy(dtype=float)
            y_b = sub_df[outcome].to_numpy(dtype=float)
            if np.sum(t_b == 1) < 3 or np.sum(t_b == 0) < 3:
                return None, None
            X_b = sub_df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(sub_df), 0))
            _, ps_b, _, _ = _fit_propensity_scores(
                X_b, t_b, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
            )
            a_b, att_b, _, _, _ = self._match_once(
                t_b, y_b, ps_b, config.matching_k_neighbors, config.matching_caliper_std
            )
            return a_b, att_b

        ate_est, att_est, boot_warnings = uncertainty.bootstrap_ate_att(
            df,
            point_ate,
            point_att,
            _boot_fn,
            n_replicates=config.bootstrap_replicates,
            confidence_level=config.confidence_level,
            random_seed=config.random_seed,
        )

        return EstimatorExecutionOutput(
            ate=ate_est,
            att=att_est,
            effective_sample_size=float(match_diag.matched_treated_count + match_diag.matched_control_count),
            model_specification={
                "estimator": "Logit Propensity Score Matching",
                "propensity_model": config.propensity_model.value,
                "k_neighbors": config.matching_k_neighbors,
                "caliper_std": config.matching_caliper_std,
                "with_replacement": config.matching_with_replacement,
                "adjustment_variables": adjustment_vars,
            },
            model_converged=converged,
            convergence_notes=conv_notes,
            propensity_overlap=overlap,
            matching_diagnostics=match_diag,
            matched_treated_idx=mt_idx,
            matched_control_idx=mc_idx,
            warnings=list(overlap.warnings) + list(match_diag.warnings) + list(boot_warnings),
        )


class DoublyRobustAIPWEstimator(CausalEstimatorRunner):
    """Augmented Inverse Probability Weighting (AIPW) with efficient influence-function SEs."""

    descriptor = EstimatorDescriptor(
        estimator_id=EstimatorId.DOUBLY_ROBUST_AIPW,
        display_name="Doubly Robust Estimation (AIPW)",
        family="doubly_robust",
        supported_treatment_types=["binary (0/1)"],
        supported_outcome_types=["continuous", "binary (0/1)"],
        supported_estimands=[EstimandType.ATE, EstimandType.ATT],
        statistical_assumptions=[
            "Conditional exchangeability given the Stage 6 backdoor adjustment set.",
            "Double robustness: consistent if EITHER the outcome model E[Y | T, X] OR the propensity model P(T=1 | X) is correctly specified.",
            "Strict positivity: 0 < P(T=1 | X) < 1 across covariate support.",
            "Consistency / SUTVA.",
        ],
        data_requirements=[
            "Binary 0/1 treatment column.",
            "Numeric continuous or binary 0/1 outcome and complete numeric adjustment covariates.",
        ],
        known_limitations=[
            "Double robustness does NOT protect against unmeasured confounding or wrong causal graphs.",
            "If BOTH outcome and propensity models are severely misspecified under weak overlap, bias can be amplified.",
            "Cross-fitting is recommended when using flexible tree-based nuisance models (Random Forest / Gradient Boosting).",
        ],
        default_parameters={
            "propensity_model": "logistic_regression",
            "outcome_model": "ridge (or logistic_regression for binary Y)",
            "use_cross_fitting": False,
            "n_folds": 3,
        },
        library_stack=["scikit-learn", "numpy", "scipy"],
    )

    def estimate(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_vars: list[str],
        config: EstimationConfig,
        uncertainty: UncertaintyAssessmentService,
    ) -> EstimatorExecutionOutput:
        t = df[treatment].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=float)
        X = df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(df), 0))
        is_bin_y = _is_binary_outcome(y)
        chosen_outcome_model = config.outcome_model or (
            NuisanceModelType.LOGISTIC_REGRESSION if is_bin_y else NuisanceModelType.RIDGE
        )
        n = len(df)
        converged = True
        conv_notes: list[str] = []

        raw_ps = np.zeros(n, dtype=float)
        mu1 = np.zeros(n, dtype=float)
        mu0 = np.zeros(n, dtype=float)

        if X.shape[1] == 0:
            raw_ps[:] = float(np.mean(t))
            mu1[:] = float(np.mean(y[t == 1]))
            mu0[:] = float(np.mean(y[t == 0]))
            conv_notes.append("Empty adjustment set: AIPW reduces to unadjusted difference in means.")
        elif config.use_cross_fitting and min(int(np.sum(t == 1)), int(np.sum(t == 0))) >= config.n_folds * 2:
            skf = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.random_seed)
            for train_idx, val_idx in skf.split(X, t.astype(int)):
                ps_pipe = _build_propensity_pipeline(config.propensity_model, config.random_seed)
                m1_pipe = _build_outcome_pipeline(chosen_outcome_model, is_bin_y, config.random_seed)
                m0_pipe = _build_outcome_pipeline(chosen_outcome_model, is_bin_y, config.random_seed)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    ps_pipe.fit(X[train_idx], t[train_idx].astype(int))
                    tr_t1 = train_idx[t[train_idx] == 1]
                    tr_t0 = train_idx[t[train_idx] == 0]
                    m1_pipe.fit(X[tr_t1], y[tr_t1])
                    m0_pipe.fit(X[tr_t0], y[tr_t0])
                    for w in caught:
                        if issubclass(w.category, ConvergenceWarning):
                            converged = False
                            conv_notes.append(str(w.message))
                raw_ps[val_idx] = ps_pipe.predict_proba(X[val_idx])[:, 1].astype(float)
                mu1[val_idx] = _predict_expected_outcome(m1_pipe, X[val_idx], is_bin_y)
                mu0[val_idx] = _predict_expected_outcome(m0_pipe, X[val_idx], is_bin_y)
        else:
            raw_ps, _, ps_conv, ps_notes = _fit_propensity_scores(
                X, t, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
            )
            converged = converged and ps_conv
            conv_notes.extend(ps_notes)
            m1_pipe = _build_outcome_pipeline(chosen_outcome_model, is_bin_y, config.random_seed)
            m0_pipe = _build_outcome_pipeline(chosen_outcome_model, is_bin_y, config.random_seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                m1_pipe.fit(X[t == 1], y[t == 1])
                m0_pipe.fit(X[t == 0], y[t == 0])
                for w in caught:
                    if issubclass(w.category, ConvergenceWarning):
                        converged = False
                        conv_notes.append(str(w.message))
            mu1 = _predict_expected_outcome(m1_pipe, X, is_bin_y)
            mu0 = _predict_expected_outcome(m0_pipe, X, is_bin_y)

        clip_ps = np.clip(raw_ps, config.propensity_clip_min, config.propensity_clip_max)
        safe_raw = np.clip(raw_ps, 1e-6, 1.0 - 1e-6)
        unclipped_w = np.where(t == 1, 1.0 / safe_raw, 1.0 / (1.0 - safe_raw))
        p_treat = float(np.mean(t))
        w_bal = np.where(t == 1, p_treat / clip_ps, (1.0 - p_treat) / (1.0 - clip_ps))

        overlap = uncertainty.assess_propensity_overlap(
            t, raw_ps, clip_ps, clip_min=config.propensity_clip_min, clip_max=config.propensity_clip_max
        )
        weight_diag = uncertainty.assess_weights(t, unclipped_w)

        refusal = None
        if config.strict_positivity_refusal:
            if (
                overlap.share_outside_common_support is not None
                and overlap.share_outside_common_support > config.max_outside_support_fraction
            ):
                refusal = (
                    f"Severe positivity violation for AIPW: {overlap.share_outside_common_support * 100:.1f}% "
                    f"of observations lie outside common propensity support (threshold "
                    f"{config.max_outside_support_fraction * 100:.1f}%)."
                )
            elif (
                overlap.share_clipped is not None
                and overlap.share_clipped > config.max_outside_support_fraction
            ):
                refusal = (
                    f"Severe near-positivity violation for AIPW: {overlap.share_clipped * 100:.1f}% "
                    f"of raw propensity scores exceed clipping bounds [{config.propensity_clip_min}, "
                    f"{config.propensity_clip_max}]."
                )
            elif weight_diag.extreme_weight_fraction > config.max_extreme_weight_fraction:
                refusal = (
                    f"Severe extreme-weight instability for AIPW: {weight_diag.extreme_weight_fraction * 100:.1f}% "
                    f"of unclipped propensity weights exceed 20.0 (max={weight_diag.weight_max})."
                )
            elif weight_diag.ess_ratio is not None and weight_diag.ess_ratio < 0.20:
                refusal = (
                    f"Severe Effective Sample Size collapse for AIPW: Kish ESS ratio={weight_diag.ess_ratio:.3f} "
                    f"(ESS={weight_diag.effective_sample_size_total:.1f} of n={len(df)})."
                )

        if refusal is not None:
            return EstimatorExecutionOutput(
                ate=uncertainty.build_unavailable_effect(EstimandType.ATE, config.confidence_level, refusal),
                att=uncertainty.build_unavailable_effect(EstimandType.ATT, config.confidence_level, refusal),
                effective_sample_size=weight_diag.effective_sample_size_total,
                model_specification={"estimator": "Doubly Robust AIPW"},
                model_converged=converged,
                convergence_notes=conv_notes,
                propensity_overlap=overlap,
                weight_diagnostics=weight_diag,
                weights_for_balance=w_bal,
                positivity_refusal_reason=refusal,
                warnings=list(overlap.warnings) + list(weight_diag.warnings),
            )

        # Efficient Influence Function for ATE:
        # psi_i = mu1(X_i) - mu0(X_i) + T_i*(Y_i - mu1(X_i))/e(X_i) - (1-T_i)*(Y_i - mu0(X_i))/(1-e(X_i))
        psi_ate = (
            (mu1 - mu0)
            + (t * (y - mu1)) / clip_ps
            - ((1.0 - t) * (y - mu0)) / (1.0 - clip_ps)
        )
        ate_val = float(np.mean(psi_ate))
        ate_se = float(np.sqrt(np.var(psi_ate, ddof=1) / n))
        ate_est = uncertainty.build_normal_ci(
            EstimandType.ATE,
            ate_val,
            ate_se,
            config.confidence_level,
            "aipw_influence_function_wald",
        )

        # Doubly Robust ATT Influence Function:
        # psi_att_i = (1/p) * [ T_i*(Y_i - mu0(X_i)) - (1-T_i)*(e(X_i)/(1-e(X_i)))*(Y_i - mu0(X_i)) ]
        att_score_raw = (t * (y - mu0) - (1.0 - t) * (clip_ps / (1.0 - clip_ps)) * (y - mu0)) / max(p_treat, 1e-8)
        att_val = float(np.mean(att_score_raw))
        # Centered influence function accounting for estimated p = E[T]
        psi_att_centered = att_score_raw - (t / max(p_treat, 1e-8)) * att_val
        att_se = float(np.sqrt(np.var(psi_att_centered, ddof=1) / n))
        att_est = uncertainty.build_normal_ci(
            EstimandType.ATT,
            att_val,
            att_se,
            config.confidence_level,
            "aipw_att_influence_function_wald",
        )

        return EstimatorExecutionOutput(
            ate=ate_est,
            att=att_est,
            effective_sample_size=weight_diag.effective_sample_size_total,
            model_specification={
                "estimator": "Doubly Robust AIPW",
                "propensity_model": config.propensity_model.value,
                "outcome_model": chosen_outcome_model.value,
                "binary_outcome": is_bin_y,
                "cross_fitting": config.use_cross_fitting,
                "n_folds": config.n_folds if config.use_cross_fitting else None,
                "propensity_clip_bounds": [config.propensity_clip_min, config.propensity_clip_max],
                "adjustment_variables": adjustment_vars,
            },
            model_converged=converged,
            convergence_notes=conv_notes,
            propensity_overlap=overlap,
            weight_diagnostics=weight_diag,
            weights_for_balance=w_bal,
            warnings=list(overlap.warnings) + list(weight_diag.warnings),
        )


class LinearAdjustmentEstimator(CausalEstimatorRunner):
    """OLS Linear Backdoor Adjustment with HC3 heteroskedasticity-robust standard errors."""

    descriptor = EstimatorDescriptor(
        estimator_id=EstimatorId.LINEAR_ADJUSTMENT,
        display_name="Linear Adjustment Estimator (OLS with HC3 Robust SEs)",
        family="parametric_linear",
        supported_treatment_types=["binary (0/1)", "continuous (per-unit marginal effect)"],
        supported_outcome_types=["continuous", "binary (linear probability model with warning)"],
        supported_estimands=[EstimandType.ATE, EstimandType.ATT],
        statistical_assumptions=[
            "Conditional exchangeability given the Stage 6 backdoor adjustment set.",
            "Linearity of E[Y | T, X] in treatment and adjustment covariates (or centered interaction terms if enabled).",
            "No severe multicollinearity among treatment and adjustment covariates.",
            "Consistency / SUTVA and positivity across covariate support.",
        ],
        data_requirements=[
            "Numeric binary or continuous treatment column.",
            "Numeric continuous outcome column (binary outcomes estimated via LPM with explicit warning).",
            "Complete numeric adjustment covariates.",
        ],
        known_limitations=[
            "Biased if the true conditional outcome surface is strongly non-linear or has unmodeled treatment-covariate interactions.",
            "Without centered interactions, OLS estimates a variance-weighted average effect rather than exact population ATE under heterogeneity.",
            "Linear probability model for binary outcomes can produce predictions outside [0, 1].",
        ],
        default_parameters={
            "cov_type": "HC3",
            "include_treatment_covariate_interactions": False,
        },
        library_stack=["statsmodels", "numpy", "scipy"],
    )

    def estimate(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_vars: list[str],
        config: EstimationConfig,
        uncertainty: UncertaintyAssessmentService,
    ) -> EstimatorExecutionOutput:
        t = df[treatment].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=float)
        unique_t = sorted(float(v) for v in np.unique(t))
        is_binary_t = unique_t == [0.0, 1.0]
        is_bin_y = _is_binary_outcome(y)

        extra_warnings: list[str] = []
        if is_bin_y:
            extra_warnings.append(
                "Outcome is binary (0/1): Linear Adjustment fits a Linear Probability Model (LPM). "
                "Consider AIPW or G-computation with logistic outcome models as a sensitivity check."
            )

        # Build design matrix with optional Lin (2013) centered interactions T * (X - X_bar)
        design_cols: dict[str, np.ndarray] = {treatment: t}
        for col in adjustment_vars:
            x_col = df[col].to_numpy(dtype=float)
            x_centered = x_col - float(np.mean(x_col))
            design_cols[col] = x_centered
            if config.include_treatment_covariate_interactions:
                design_cols[f"{treatment}__x__{col}"] = t * x_centered

        X_design = sm.add_constant(pd.DataFrame(design_cols), has_constant="add")
        ols_model = sm.OLS(y, X_design).fit(cov_type="HC3")

        ate_val = float(ols_model.params[treatment])
        ate_se = float(ols_model.bse[treatment])
        df_resid = int(ols_model.df_resid)

        ate_est = uncertainty.build_normal_ci(
            EstimandType.ATE,
            ate_val,
            ate_se,
            config.confidence_level,
            "ols_hc3_sandwich_t",
            df_t=df_resid,
        )

        # For binary T with centered interactions, compute exact ATT via sample mean on treated arm
        if is_binary_t and config.include_treatment_covariate_interactions and adjustment_vars:
            t_mean_x = {col: float(np.mean(df.loc[t == 1, col].to_numpy(dtype=float) - float(np.mean(df[col])))) for col in adjustment_vars}
            att_contrast = np.zeros(len(X_design.columns), dtype=float)
            att_contrast[list(X_design.columns).index(treatment)] = 1.0
            for col in adjustment_vars:
                att_contrast[list(X_design.columns).index(f"{treatment}__x__{col}")] = t_mean_x[col]
            att_val = float(att_contrast @ ols_model.params.to_numpy(dtype=float))
            cov_mat = ols_model.cov_params().to_numpy(dtype=float)
            att_se = float(np.sqrt(max(float(att_contrast @ cov_mat @ att_contrast), 0.0)))
            att_est = uncertainty.build_normal_ci(
                EstimandType.ATT,
                att_val,
                att_se,
                config.confidence_level,
                "ols_hc3_lin_interaction_delta_t",
                df_t=df_resid,
            )
        elif is_binary_t:
            # Homogeneous additive linear specification assumes ATE == ATT
            att_est = uncertainty.build_normal_ci(
                EstimandType.ATT,
                ate_val,
                ate_se,
                config.confidence_level,
                "ols_hc3_homogeneous_linear_equality",
                df_t=df_resid,
            )
            extra_warnings.append(
                "Additive linear_adjustment without interactions constrains ATT == ATE (homogeneous treatment effect). "
                "Enable include_treatment_covariate_interactions or use AIPW/G-computation to allow effect heterogeneity."
            )
        else:
            att_est = uncertainty.build_unavailable_effect(
                EstimandType.ATT,
                config.confidence_level,
                "ATT is not defined for continuous treatments; ATE reports linear per-unit marginal effect.",
            )

        cond_no = float(ols_model.condition_number)
        conv_notes: list[str] = [f"OLS R-squared={float(ols_model.rsquared):.4f}, condition_number={cond_no:.1f}."]
        if cond_no > 1e4:
            extra_warnings.append(
                f"High design-matrix condition number ({cond_no:.1f}) indicates potential multicollinearity among adjustment covariates."
            )

        overlap = PropensityOverlapDiagnostics(applicable=False)
        if is_binary_t:
            X_cov = df[adjustment_vars].to_numpy(dtype=float) if adjustment_vars else np.empty((len(df), 0))
            raw_ps, clip_ps, _, _ = _fit_propensity_scores(
                X_cov, t, config.propensity_model, config.random_seed, config.propensity_clip_min, config.propensity_clip_max
            )
            overlap = uncertainty.assess_propensity_overlap(
                t, raw_ps, clip_ps, clip_min=config.propensity_clip_min, clip_max=config.propensity_clip_max
            )
            extra_warnings.extend(overlap.warnings)

        return EstimatorExecutionOutput(
            ate=ate_est,
            att=att_est,
            effective_sample_size=float(len(df)),
            model_specification={
                "estimator": "OLS Linear Backdoor Adjustment (HC3 robust SEs)",
                "r_squared": round(float(ols_model.rsquared), 4),
                "adj_r_squared": round(float(ols_model.rsquared_adj), 4),
                "df_resid": df_resid,
                "condition_number": round(cond_no, 2),
                "include_interactions": config.include_treatment_covariate_interactions,
                "adjustment_variables": adjustment_vars,
            },
            model_converged=True,
            convergence_notes=conv_notes,
            propensity_overlap=overlap,
            warnings=extra_warnings,
        )


class EstimatorRegistry:
    """Extensible registry holding all supported Phase 5 causal effect estimators."""

    def __init__(self) -> None:
        runners: list[CausalEstimatorRunner] = [
            OutcomeRegressionGComputationEstimator(),
            IPTWEstimator(),
            PropensityScoreMatchingEstimator(),
            DoublyRobustAIPWEstimator(),
            LinearAdjustmentEstimator(),
        ]
        self._runners: dict[EstimatorId, CausalEstimatorRunner] = {
            r.descriptor.estimator_id: r for r in runners
        }

    def list_estimators(self) -> list[EstimatorDescriptor]:
        return [r.descriptor for r in self._runners.values()]

    def get_runner(self, estimator_id: EstimatorId) -> CausalEstimatorRunner:
        runner = self._runners.get(estimator_id)
        if runner is None:
            raise ValueError(f"Unsupported estimator '{estimator_id}'.")
        return runner

    def count(self) -> int:
        return len(self._runners)
