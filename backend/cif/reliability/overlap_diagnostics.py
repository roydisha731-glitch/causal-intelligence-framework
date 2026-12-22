"""Overlap, Positivity, Weight Stability, ESS, and Covariate Balance Auditor (Stage 10, Section 7).

Consumes persisted Stage 7 EstimationDiagnosticsReport artifacts directly without
silently recalculating or replacing failed estimators.
"""

from __future__ import annotations

from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.reliability import (
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class OverlapDiagnosticsAuditor:
    """Audits Stage 7 positivity/overlap, effective sample size, extreme weights, and covariate balance."""

    @staticmethod
    def audit(
        estimation: EstimationResultRecord,
        thresholds: ReliabilityThresholds,
    ) -> tuple[list[ReliabilityFinding], list[str]]:
        d = estimation.diagnostics
        findings: list[ReliabilityFinding] = []
        warnings: list[str] = []

        # 1. Positivity & Propensity Overlap
        ov = d.propensity_overlap
        if ov.applicable:
            outside = ov.share_outside_common_support or 0.0
            if ov.positivity_adequate is False or outside > thresholds.max_outside_support_caveat:
                ov_status = ReliabilityGateStatus.UNRELIABLE
                ov_sev = "critical"
                ov_reason = (
                    f"Severe positivity / overlap failure: share outside common support = {outside:.3f} "
                    f"(positivity_adequate={ov.positivity_adequate})."
                )
            elif outside > thresholds.max_outside_support_reliable or ov.warnings:
                ov_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                ov_sev = "warning"
                ov_reason = (
                    f"Moderate overlap concern: share outside common support = {outside:.3f}, "
                    f"propensity range [{ov.propensity_min}, {ov.propensity_max}]."
                )
            else:
                ov_status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                ov_sev = "info"
                ov_reason = (
                    f"Propensity overlap adequate within evaluated sample (outside_support={outside:.3f} <= "
                    f"{thresholds.max_outside_support_reliable})."
                )
            warnings.extend(ov.warnings)
            findings.append(
                ReliabilityFinding(
                    dimension="causal_overlap_positivity",
                    status=ov_status,
                    evidence={
                        "propensity_min": ov.propensity_min,
                        "propensity_max": ov.propensity_max,
                        "share_outside_common_support": outside,
                        "share_clipped": ov.share_clipped,
                        "positivity_adequate": ov.positivity_adequate,
                    },
                    threshold_or_criterion=(
                        f"outside_support <= {thresholds.max_outside_support_reliable} (reliable), "
                        f"<= {thresholds.max_outside_support_caveat} (caveat)"
                    ),
                    reason=ov_reason,
                    severity=ov_sev,
                    limitations=["Empirical overlap checks cannot detect structural positivity violations outside observed strata."],
                    recommended_additional_evidence=(
                        ["Restrict target estimand to common-support subpopulation or collect data with broader treatment overlap."]
                        if ov_status != ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                        else []
                    ),
                )
            )
        else:
            findings.append(
                ReliabilityFinding(
                    dimension="causal_overlap_positivity",
                    status=ReliabilityGateStatus.RELIABLE_WITH_CAVEATS,
                    evidence={"propensity_overlap_applicable": False, "estimator": estimation.estimator.value},
                    threshold_or_criterion="Propensity overlap diagnostics not computed by this outcome-model estimator",
                    reason=(
                        f"Estimator '{estimation.estimator.value}' does not fit a propensity score model; "
                        "overlap/positivity was NOT directly verified and extrapolation risk remains."
                    ),
                    severity="warning",
                    limitations=["Outcome regression / linear adjustment can silently extrapolate across non-overlapping covariate regions."],
                    recommended_additional_evidence=["Run IPTW or AIPW to inspect propensity score overlap directly."],
                )
            )

        # 2. Effective Sample Size & Weight Stability
        wt = d.weight_diagnostics
        ess_ratio = wt.ess_ratio
        if ess_ratio is None and d.effective_sample_size is not None and d.sample_size > 0:
            ess_ratio = round(float(d.effective_sample_size / d.sample_size), 4)

        if wt.applicable:
            ext_frac = wt.extreme_weight_fraction
            if (
                wt.weights_stable is False
                or (ess_ratio is not None and ess_ratio < thresholds.min_ess_ratio_caveat)
                or ext_frac > thresholds.max_extreme_weight_fraction
            ):
                wt_status = ReliabilityGateStatus.UNRELIABLE
                wt_sev = "critical"
                wt_reason = (
                    f"Severe weight instability / low ESS: ess_ratio={ess_ratio}, "
                    f"extreme_weight_fraction={ext_frac:.3f}, weight_max={wt.weight_max}."
                )
            elif ess_ratio is not None and ess_ratio < thresholds.min_ess_ratio_reliable:
                wt_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                wt_sev = "warning"
                wt_reason = f"Reduced effective sample size (ess_ratio={ess_ratio:.3f} < {thresholds.min_ess_ratio_reliable})."
            else:
                wt_status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                wt_sev = "info"
                wt_reason = f"Inverse probability weights stable (ess_ratio={ess_ratio}, extreme_fraction={ext_frac:.3f})."
            warnings.extend(wt.warnings)
            findings.append(
                ReliabilityFinding(
                    dimension="causal_sample_support_weights",
                    status=wt_status,
                    evidence={
                        "sample_size": d.sample_size,
                        "effective_sample_size": d.effective_sample_size,
                        "ess_ratio": ess_ratio,
                        "weight_max": wt.weight_max,
                        "extreme_weight_count": wt.extreme_weight_count,
                        "extreme_weight_fraction": ext_frac,
                    },
                    threshold_or_criterion=(
                        f"ess_ratio >= {thresholds.min_ess_ratio_reliable} (reliable), >= {thresholds.min_ess_ratio_caveat} (caveat), "
                        f"extreme_weight_fraction <= {thresholds.max_extreme_weight_fraction}"
                    ),
                    reason=wt_reason,
                    severity=wt_sev,
                )
            )
        else:
            low_n = d.sample_size < 100
            findings.append(
                ReliabilityFinding(
                    dimension="causal_sample_support_weights",
                    status=ReliabilityGateStatus.RELIABLE_WITH_CAVEATS if low_n else ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE,
                    evidence={
                        "sample_size": d.sample_size,
                        "treated_count": d.treated_count,
                        "control_count": d.control_count,
                        "effective_sample_size": d.effective_sample_size,
                    },
                    threshold_or_criterion="Adequate unweighted sample size (n >= 100)",
                    reason=(
                        f"Small sample size (n={d.sample_size} < 100) limits causal precision."
                        if low_n
                        else f"Sample size n={d.sample_size} adequate for evaluated unweighted estimator."
                    ),
                    severity="warning" if low_n else "info",
                )
            )

        # 3. Covariate Balance (SMD)
        smd_after = d.max_abs_smd_after
        if smd_after is not None:
            if smd_after > thresholds.max_smd_caveat or d.balance_adequate is False and smd_after > thresholds.max_smd_caveat:
                bal_status = ReliabilityGateStatus.UNRELIABLE
                bal_sev = "critical"
                bal_reason = (
                    f"Severe residual covariate imbalance after adjustment: max |SMD|={smd_after:.3f} > "
                    f"{thresholds.max_smd_caveat:.2f}."
                )
            elif smd_after > thresholds.max_smd_reliable or d.balance_adequate is False:
                bal_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                bal_sev = "warning"
                bal_reason = (
                    f"Moderate post-adjustment covariate imbalance: max |SMD|={smd_after:.3f} > "
                    f"{thresholds.max_smd_reliable:.2f}."
                )
            else:
                bal_status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                bal_sev = "info"
                bal_reason = (
                    f"Observed adjustment covariates balanced after adjustment (max |SMD|={smd_after:.3f} <= "
                    f"{thresholds.max_smd_reliable:.2f})."
                )
            findings.append(
                ReliabilityFinding(
                    dimension="causal_covariate_balance",
                    status=bal_status,
                    evidence={
                        "max_abs_smd_before": d.max_abs_smd_before,
                        "max_abs_smd_after": smd_after,
                        "balance_adequate": d.balance_adequate,
                    },
                    threshold_or_criterion=f"max |SMD| <= {thresholds.max_smd_reliable} (reliable), <= {thresholds.max_smd_caveat} (caveat)",
                    reason=bal_reason,
                    severity=bal_sev,
                    limitations=["Observed covariate balance does NOT rule out imbalance on unmeasured confounders."],
                )
            )
        else:
            findings.append(
                ReliabilityFinding(
                    dimension="causal_covariate_balance",
                    status=ReliabilityGateStatus.RELIABLE_WITH_CAVEATS,
                    evidence={"max_abs_smd_after": None},
                    threshold_or_criterion="SMD covariate balance evaluated when binary treatment & covariates exist",
                    reason="Post-adjustment SMD balance not applicable or unavailable for this estimator/treatment type.",
                    severity="warning",
                )
            )

        return findings, warnings
