"""Stage 7 Uncertainty, Balance, Positivity & Weight Diagnostics Service.

Computes statistically rigorous finite-sample uncertainty (analytical/bootstrap CIs),
pre/post-adjustment Standardized Mean Differences (SMDs), propensity overlap & positivity
metrics, Kish Effective Sample Size (ESS), and an explicit 4-way uncertainty breakdown
(statistical, model, identification, data limitations).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cif.schemas.causal import EstimandType
from cif.schemas.causal_estimation import (
    CovariateBalanceMetric,
    EffectQuantityEstimate,
    EstimationConfig,
    EstimatorDescriptor,
    MatchingDiagnostics,
    PropensityOverlapDiagnostics,
    UncertaintyBreakdown,
    WeightDiagnostics,
)
from cif.schemas.causal_identification import IdentificationResultRecord


class UncertaintyAssessmentService:
    """Computes estimation diagnostics, covariate balance, positivity, ESS, and CIs."""

    EXTREME_WEIGHT_THRESHOLD = 20.0
    BALANCE_SMD_THRESHOLD = 0.1

    @staticmethod
    def build_normal_ci(
        estimand: EstimandType,
        estimate: float,
        se: float,
        confidence_level: float,
        ci_method: str,
        df_t: int | None = None,
    ) -> EffectQuantityEstimate:
        if not np.isfinite(estimate) or not np.isfinite(se) or se < 0:
            return EffectQuantityEstimate(
                estimand=estimand,
                estimate=float(estimate) if np.isfinite(estimate) else None,
                standard_error=None,
                ci_lower=None,
                ci_upper=None,
                confidence_level=confidence_level,
                ci_method=f"{ci_method} (unavailable: non-finite SE)",
                p_value=None,
                supported=True,
                unavailable_reason="Standard error was non-finite; confidence interval omitted.",
            )

        alpha = 1.0 - confidence_level
        if df_t is not None and df_t > 0:
            crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
            p_val = float(2.0 * (1.0 - stats.t.cdf(abs(estimate / se), df=df_t))) if se > 0 else (0.0 if estimate != 0 else 1.0)
        else:
            crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
            p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(estimate / se)))) if se > 0 else (0.0 if estimate != 0 else 1.0)

        return EffectQuantityEstimate(
            estimand=estimand,
            estimate=round(float(estimate), 6),
            standard_error=round(float(se), 6),
            ci_lower=round(float(estimate - crit * se), 6),
            ci_upper=round(float(estimate + crit * se), 6),
            confidence_level=confidence_level,
            ci_method=ci_method,
            p_value=round(float(p_val), 6),
            supported=True,
            unavailable_reason=None,
        )

    @staticmethod
    def build_unavailable_effect(
        estimand: EstimandType,
        confidence_level: float,
        reason: str,
    ) -> EffectQuantityEstimate:
        return EffectQuantityEstimate(
            estimand=estimand,
            estimate=None,
            standard_error=None,
            ci_lower=None,
            ci_upper=None,
            confidence_level=confidence_level,
            ci_method="unavailable",
            p_value=None,
            supported=False,
            unavailable_reason=reason,
        )

    def bootstrap_ate_att(
        self,
        df: pd.DataFrame,
        point_ate: float | None,
        point_att: float | None,
        estimator_fn: Callable[[pd.DataFrame], tuple[float | None, float | None]],
        *,
        n_replicates: int,
        confidence_level: float,
        random_seed: int,
        method_label: str = "nonparametric_bootstrap_percentile",
    ) -> tuple[EffectQuantityEstimate, EffectQuantityEstimate, list[str]]:
        """Compute nonparametric paired bootstrap SEs and percentile CIs without fabricating failed draws."""
        rng = np.random.default_rng(random_seed)
        n = len(df)
        ate_samples: list[float] = []
        att_samples: list[float] = []
        failed_draws = 0

        for _ in range(n_replicates):
            idx = rng.integers(0, n, size=n)
            boot_df = df.iloc[idx].reset_index(drop=True)
            try:
                b_ate, b_att = estimator_fn(boot_df)
                if b_ate is not None and np.isfinite(b_ate):
                    ate_samples.append(float(b_ate))
                if b_att is not None and np.isfinite(b_att):
                    att_samples.append(float(b_att))
            except Exception:
                failed_draws += 1

        warnings: list[str] = []
        if failed_draws > 0:
            warnings.append(
                f"{failed_draws} of {n_replicates} bootstrap replicates did not produce valid estimates "
                "(e.g., degenerate treatment draw or non-convergence)."
            )

        alpha = 1.0 - confidence_level

        def _summarize(
            estimand: EstimandType, point: float | None, samples: list[float]
        ) -> EffectQuantityEstimate:
            if point is None or not np.isfinite(point):
                return self.build_unavailable_effect(
                    estimand, confidence_level, f"{estimand.value} point estimate unavailable for this configuration."
                )
            if len(samples) < 10:
                return EffectQuantityEstimate(
                    estimand=estimand,
                    estimate=round(float(point), 6),
                    standard_error=None,
                    ci_lower=None,
                    ci_upper=None,
                    confidence_level=confidence_level,
                    ci_method=f"{method_label} (insufficient valid draws: {len(samples)})",
                    p_value=None,
                    supported=True,
                    unavailable_reason="Too few valid bootstrap replicates (<10) to compute reliable SE/CI.",
                )
            arr = np.asarray(samples, dtype=float)
            se = float(np.std(arr, ddof=1))
            lo = float(np.quantile(arr, alpha / 2.0))
            hi = float(np.quantile(arr, 1.0 - alpha / 2.0))
            p_val = (
                float(2.0 * (1.0 - stats.norm.cdf(abs(point / se))))
                if se > 0
                else (0.0 if point != 0 else 1.0)
            )
            return EffectQuantityEstimate(
                estimand=estimand,
                estimate=round(float(point), 6),
                standard_error=round(se, 6),
                ci_lower=round(lo, 6),
                ci_upper=round(hi, 6),
                confidence_level=confidence_level,
                ci_method=f"{method_label} (B={len(samples)})",
                p_value=round(p_val, 6),
                supported=True,
                unavailable_reason=None,
            )

        return (
            _summarize(EstimandType.ATE, point_ate, ate_samples),
            _summarize(EstimandType.ATT, point_att, att_samples),
            warnings,
        )

    def assess_propensity_overlap(
        self,
        t: np.ndarray,
        raw_propensity: np.ndarray,
        clipped_propensity: np.ndarray,
        *,
        clip_min: float,
        clip_max: float,
    ) -> PropensityOverlapDiagnostics:
        t_mask = t == 1
        c_mask = t == 0
        e_t = raw_propensity[t_mask]
        e_c = raw_propensity[c_mask]

        overlap_min = float(max(np.min(e_t), np.min(e_c)))
        overlap_max = float(min(np.max(e_t), np.max(e_c)))

        if overlap_min > overlap_max:
            outside_mask = np.ones_like(raw_propensity, dtype=bool)
        else:
            outside_mask = (raw_propensity < overlap_min) | (raw_propensity > overlap_max)

        share_outside = float(np.mean(outside_mask))
        share_clipped = float(np.mean((raw_propensity < clip_min) | (raw_propensity > clip_max)))

        warnings: list[str] = []
        positivity_ok = True
        if overlap_min > overlap_max:
            positivity_ok = False
            warnings.append(
                "Zero common propensity support between treated and control units (complete separation)."
            )
        if share_outside > 0.15:
            positivity_ok = False
            warnings.append(
                f"{share_outside * 100:.1f}% of units fall outside the common propensity score support "
                f"[{overlap_min:.3f}, {overlap_max:.3f}]."
            )
        if share_clipped > 0.05:
            positivity_ok = False
            warnings.append(
                f"{share_clipped * 100:.1f}% of raw propensity scores hit clipping bounds "
                f"[{clip_min}, {clip_max}], indicating near-positivity violations."
            )
        if float(np.min(raw_propensity)) < 0.01 or float(np.max(raw_propensity)) > 0.99:
            warnings.append(
                f"Extreme raw propensity scores observed (min={float(np.min(raw_propensity)):.4f}, "
                f"max={float(np.max(raw_propensity)):.4f})."
            )

        return PropensityOverlapDiagnostics(
            applicable=True,
            propensity_min=round(float(np.min(raw_propensity)), 6),
            propensity_max=round(float(np.max(raw_propensity)), 6),
            treated_propensity_mean=round(float(np.mean(e_t)), 6),
            control_propensity_mean=round(float(np.mean(e_c)), 6),
            overlap_region_min=round(overlap_min, 6),
            overlap_region_max=round(overlap_max, 6),
            share_outside_common_support=round(share_outside, 6),
            share_clipped=round(share_clipped, 6),
            positivity_adequate=positivity_ok,
            warnings=warnings,
        )

    def assess_weights(
        self,
        t: np.ndarray,
        weights: np.ndarray,
    ) -> WeightDiagnostics:
        w = np.asarray(weights, dtype=float)
        t_mask = t == 1
        c_mask = t == 0

        def _kish_ess(arr: np.ndarray) -> float:
            s1 = float(np.sum(arr))
            s2 = float(np.sum(arr ** 2))
            return (s1 * s1 / s2) if s2 > 0 else 0.0

        ess_total = _kish_ess(w)
        ess_t = _kish_ess(w[t_mask])
        ess_c = _kish_ess(w[c_mask])
        ess_ratio = ess_total / max(len(w), 1)

        extreme_mask = w > self.EXTREME_WEIGHT_THRESHOLD
        extreme_count = int(np.sum(extreme_mask))
        extreme_frac = float(np.mean(extreme_mask))

        warnings: list[str] = []
        stable = True
        if extreme_count > 0:
            stable = False
            warnings.append(
                f"Detected {extreme_count} extreme weight(s) exceeding {self.EXTREME_WEIGHT_THRESHOLD} "
                f"(max={float(np.max(w)):.2f}, {extreme_frac * 100:.1f}% of sample)."
            )
        if ess_ratio < 0.5:
            stable = False
            warnings.append(
                f"Low Kish Effective Sample Size ratio ({ess_ratio:.2f}; ESS={ess_total:.1f} of n={len(w)}), "
                "indicating high variance from weight concentration."
            )

        return WeightDiagnostics(
            applicable=True,
            weight_min=round(float(np.min(w)), 6),
            weight_max=round(float(np.max(w)), 6),
            weight_mean=round(float(np.mean(w)), 6),
            weight_p95=round(float(np.quantile(w, 0.95)), 6),
            weight_p99=round(float(np.quantile(w, 0.99)), 6),
            effective_sample_size_total=round(ess_total, 2),
            effective_sample_size_treated=round(ess_t, 2),
            effective_sample_size_control=round(ess_c, 2),
            ess_ratio=round(ess_ratio, 4),
            extreme_weight_count=extreme_count,
            extreme_weight_fraction=round(extreme_frac, 6),
            weights_stable=stable,
            warnings=warnings,
        )

    def compute_covariate_balance(
        self,
        X: pd.DataFrame,
        t: np.ndarray,
        *,
        weights_after: np.ndarray | None = None,
        matched_treated_idx: np.ndarray | None = None,
        matched_control_idx: np.ndarray | None = None,
    ) -> tuple[list[CovariateBalanceMetric], float | None, float | None, bool | None]:
        """Compute Standardized Mean Differences (SMDs) and variance ratios before & after adjustment."""
        if X.shape[1] == 0:
            return [], None, None, True

        t_mask = t == 1
        c_mask = t == 0
        metrics: list[CovariateBalanceMetric] = []
        before_smds: list[float] = []
        after_smds: list[float] = []

        def _weighted_mean_var(vals: np.ndarray, w: np.ndarray) -> tuple[float, float]:
            w_sum = float(np.sum(w))
            if w_sum <= 0:
                return float("nan"), float("nan")
            mean = float(np.sum(w * vals) / w_sum)
            var = float(np.sum(w * (vals - mean) ** 2) / w_sum)
            return mean, var

        for col in X.columns:
            vals = X[col].to_numpy(dtype=float)
            vt = vals[t_mask]
            vc = vals[c_mask]

            m_t = float(np.mean(vt))
            m_c = float(np.mean(vc))
            v_t = float(np.var(vt, ddof=1)) if len(vt) > 1 else 0.0
            v_c = float(np.var(vc, ddof=1)) if len(vc) > 1 else 0.0
            pooled_sd = float(np.sqrt(0.5 * (v_t + v_c)))
            smd_before = (m_t - m_c) / pooled_sd if pooled_sd > 1e-12 else 0.0
            vr_before = (v_t / v_c) if v_c > 1e-12 else None
            before_smds.append(abs(smd_before))

            smd_after: float | None = None
            vr_after: float | None = None

            if weights_after is not None:
                mt_w, vt_w = _weighted_mean_var(vt, weights_after[t_mask])
                mc_w, vc_w = _weighted_mean_var(vc, weights_after[c_mask])
                denom = pooled_sd if pooled_sd > 1e-12 else float(np.sqrt(0.5 * (vt_w + vc_w)))
                smd_after = (mt_w - mc_w) / denom if denom > 1e-12 else 0.0
                vr_after = (vt_w / vc_w) if vc_w > 1e-12 else None
            elif matched_treated_idx is not None and matched_control_idx is not None and len(matched_treated_idx) > 0:
                vt_m = vals[matched_treated_idx]
                vc_m = vals[matched_control_idx]
                mt_m = float(np.mean(vt_m))
                mc_m = float(np.mean(vc_m))
                vt_mv = float(np.var(vt_m, ddof=1)) if len(vt_m) > 1 else 0.0
                vc_mv = float(np.var(vc_m, ddof=1)) if len(vc_m) > 1 else 0.0
                smd_after = (mt_m - mc_m) / pooled_sd if pooled_sd > 1e-12 else 0.0
                vr_after = (vt_mv / vc_mv) if vc_mv > 1e-12 else None

            if smd_after is not None and np.isfinite(smd_after):
                after_smds.append(abs(smd_after))
                balanced = abs(smd_after) <= self.BALANCE_SMD_THRESHOLD
            else:
                balanced = None

            metrics.append(
                CovariateBalanceMetric(
                    covariate=str(col),
                    smd_before=round(float(smd_before), 4),
                    smd_after=round(float(smd_after), 4) if smd_after is not None else None,
                    variance_ratio_before=round(float(vr_before), 4) if vr_before is not None else None,
                    variance_ratio_after=round(float(vr_after), 4) if vr_after is not None else None,
                    balanced_after=balanced,
                )
            )

        max_before = round(max(before_smds), 4) if before_smds else None
        max_after = round(max(after_smds), 4) if after_smds else None
        balance_ok = (max_after <= self.BALANCE_SMD_THRESHOLD) if max_after is not None else None
        return metrics, max_before, max_after, balance_ok

    @staticmethod
    def build_uncertainty_breakdown(
        identification: IdentificationResultRecord,
        descriptor: EstimatorDescriptor,
        config: EstimationConfig,
        *,
        sample_size: int,
        rows_dropped: int,
        overlap: PropensityOverlapDiagnostics,
        weights: WeightDiagnostics,
        matching: MatchingDiagnostics,
        max_smd_after: float | None,
    ) -> UncertaintyBreakdown:
        data_limits: list[str] = []
        if sample_size < 100:
            data_limits.append(f"Limited sample size (n={sample_size}); asymptotic approximations may be noisy.")
        if rows_dropped > 0:
            data_limits.append(
                f"{rows_dropped} row(s) excluded under explicit missing_data_policy='{config.missing_data_policy.value}'; "
                "complete-case analysis assumes missingness is MCAR/ignorable."
            )
        if overlap.applicable and overlap.positivity_adequate is False:
            data_limits.append("Propensity overlap diagnostics flagged positivity/common-support concerns.")
        if weights.applicable and weights.weights_stable is False:
            data_limits.append(
                f"Weight instability detected (ESS={weights.effective_sample_size_total}, max_weight={weights.weight_max})."
            )
        if matching.applicable and matching.unmatched_treated_count > 0:
            data_limits.append(
                f"{matching.unmatched_treated_count} treated unit(s) remained unmatched within caliper, "
                "changing the target estimand to the matched subpopulation."
            )
        if max_smd_after is not None and max_smd_after > 0.1:
            data_limits.append(
                f"Residual covariate imbalance remains after adjustment (max |SMD|={max_smd_after:.3f} > 0.10)."
            )
        if not data_limits:
            data_limits.append(
                "No severe finite-sample overlap or balance violations detected; unobserved confounding cannot be ruled out from data."
            )

        return UncertaintyBreakdown(
            statistical_uncertainty_note=(
                f"Finite-sample sampling uncertainty quantified at {int(config.confidence_level * 100)}% confidence "
                "via estimator-appropriate standard errors (influence function, HC3 sandwich, or paired bootstrap)."
            ),
            model_uncertainty_note=(
                f"Relies on nuisance/parametric specification of '{descriptor.display_name}'. "
                "Misspecification of outcome or propensity models can bias estimates despite small standard errors."
            ),
            identification_uncertainty_note=(
                f"Conditional on Stage 6 identification '{identification.identification_id}' using candidate graph "
                f"'{identification.graph_id}' ({identification.graph_structure_type.value}, NOT a proven causal model). "
                "Unmeasured confounding, graph misspecification, or selection bias are NOT captured by confidence intervals."
            ),
            data_limitations=data_limits,
        )
