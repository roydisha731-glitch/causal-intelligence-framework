"""Unmeasured Confounding Sensitivity Analysis (Stage 11, Section 6).

Implements Cinelli & Hazlett (2020) exact partial R^2 omitted-variable bias (OVB) formulas:
- Cohen's partial f = |t| / sqrt(df)
- Robustness Value RV_q = 0.5 * (sqrt(f_q^4 + 4*f_q^2) - f_q^2)
  where q = (|est| - practical_threshold) / |est|
- Adjusted estimate across a 2D grid of hypothetical confounder strengths (R^2_{T~Z|X}, R^2_{Y~Z|T,X})
- Exact tipping-point threshold (equal-strength R^2_T = R^2_Y = RV_q)

Explores hypothetical violations ONLY — never claims to detect actual hidden confounders.
"""

from __future__ import annotations

import math
from typing import Any

from scipy import stats

from cif.core.exceptions import EvidenceRefusedError
from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.evidence import (
    EvidenceFinding,
    EvidenceStatus,
    UnmeasuredConfoundingRequest,
)


class UnmeasuredConfoundingAnalyzer:
    """Computes partial R^2 OVB bias, Robustness Value RV_q, and tipping-point contours."""

    @staticmethod
    def _rv_from_f(f_val: float) -> float:
        if f_val <= 0.0:
            return 0.0
        f2 = f_val * f_val
        return float(0.5 * (math.sqrt(f2 * f2 + 4.0 * f2) - f2))

    def analyze(
        self,
        request: UnmeasuredConfoundingRequest,
        estimation: EstimationResultRecord,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        est = estimation.ate.estimate
        se = estimation.ate.standard_error
        n = estimation.diagnostics.sample_size
        p_adj = len(estimation.adjustment_set)
        df = n - p_adj - 2

        if est is None or se is None or se <= 0.0:
            raise EvidenceRefusedError(
                f"Partial R^2 sensitivity refused: estimation '{estimation.estimation_id}' lacks a valid ATE "
                "or strictly positive standard error."
            )
        if df <= 2:
            raise EvidenceRefusedError(
                f"Partial R^2 sensitivity refused: insufficient degrees of freedom (df={df}, n={n}, covariates={p_adj})."
            )

        abs_est = abs(float(est))
        t_stat = abs_est / float(se)
        p_val = float(2.0 * (1.0 - stats.t.cdf(t_stat, df=df)))
        t_crit = float(stats.t.ppf(1.0 - request.alpha / 2.0, df=df))

        # Exact partial R^2 of treatment with outcome given observed covariates (R^2_{Y~T|X})
        partial_r2_t_y = (t_stat * t_stat) / (t_stat * t_stat + df)

        # Robustness Value RV_{q=1} (to reduce point estimate to zero)
        f_full = t_stat / math.sqrt(df)
        rv_zero = self._rv_from_f(f_full)

        # Robustness Value RV_{q=1, alpha} (to bring estimate to statistical insignificance at alpha)
        f_alpha = max(0.0, (t_stat - t_crit) / math.sqrt(df))
        rv_alpha = self._rv_from_f(f_alpha)

        # Robustness Value for practical-effect threshold (reduce |est| to practical_effect_threshold)
        prac_thresh = float(request.practical_effect_threshold)
        if abs_est <= prac_thresh:
            q_prac = 0.0
            rv_practical = 0.0
        else:
            q_prac = (abs_est - prac_thresh) / abs_est
            rv_practical = self._rv_from_f(q_prac * f_full)

        # 2D bias contour grid for plotting & tipping-point inspection
        contour_grid: list[dict[str, Any]] = []
        sign_change_scenarios = 0
        below_practical_scenarios = 0
        for r2_t in request.hypothetical_r2_t_grid:
            if not (0.0 <= r2_t < 1.0):
                continue
            for r2_y in request.hypothetical_r2_y_grid:
                if not (0.0 <= r2_y < 1.0):
                    continue
                bf = math.sqrt((r2_y * r2_t) / max(1.0 - r2_t, 1e-12))
                bias_mag = float(se) * bf * math.sqrt(df)
                # Worst-case confounding pulling estimate toward / past zero
                adj_est = (float(est) - bias_mag) if est >= 0 else (float(est) + bias_mag)
                crosses_zero = (est > 0 and adj_est <= 0) or (est < 0 and adj_est >= 0)
                below_prac = abs(adj_est) <= prac_thresh
                if crosses_zero:
                    sign_change_scenarios += 1
                if below_prac:
                    below_practical_scenarios += 1
                contour_grid.append(
                    {
                        "r2_t_given_x": round(r2_t, 4),
                        "r2_y_given_tx": round(r2_y, 4),
                        "bias_factor": round(bf, 6),
                        "max_bias_magnitude": round(bias_mag, 6),
                        "worst_case_adjusted_ate": round(adj_est, 6),
                        "crosses_zero": crosses_zero,
                        "below_practical_threshold": below_prac,
                    }
                )

        warnings: list[str] = []
        if p_val >= request.alpha:
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"Baseline estimate (ATE={est:.4f}, p={p_val:.4f}) is already statistically insignificant at "
                f"alpha={request.alpha} (RV_alpha=0.0); an insignificant result MUST NOT be described as robust."
            )
            warnings.append(interp)
        elif rv_zero < 0.05 or (prac_thresh > 0.0 and rv_practical < 0.05):
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"High sensitivity to unmeasured confounding: a weak hypothetical confounder explaining only "
                f"{rv_zero:.1%} of residual variance in both treatment and outcome could reduce ATE to zero "
                f"(RV_alpha={rv_alpha:.1%}, RV_practical={rv_practical:.1%})."
            )
        else:
            status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "info"
            interp = (
                f"Hypothetical omitted confounder would need to explain at least {rv_zero:.1%} of residual variance "
                f"in both treatment and outcome to eliminate the point estimate (RV_alpha={rv_alpha:.1%} to lose "
                f"significance at alpha={request.alpha}). Caveat: sensitivity analysis explores hypothetical "
                "violations ONLY and NEVER proves unmeasured confounders are absent."
            )

        payload: dict[str, Any] = {
            "method": "cinelli_hazlett_partial_r2_ovb",
            "estimand": f"ATE({estimation.treatment} -> {estimation.outcome})",
            "estimator": estimation.estimator.value,
            "original_ate": round(float(est), 6),
            "standard_error": round(float(se), 6),
            "degrees_of_freedom": df,
            "t_statistic": round(t_stat, 6),
            "baseline_p_value": round(p_val, 6),
            "partial_r2_treatment_outcome": round(partial_r2_t_y, 6),
            "robustness_value_zero_crossing_rv": round(rv_zero, 6),
            "robustness_value_significance_rv_alpha": round(rv_alpha, 6),
            "practical_effect_threshold": prac_thresh,
            "robustness_value_practical_threshold": round(rv_practical, 6),
            "tipping_point_equal_r2_zero": round(rv_zero, 6),
            "contour_grid": contour_grid,
            "scenarios_crossing_zero": sign_change_scenarios,
            "scenarios_below_practical_threshold": below_practical_scenarios,
            "statistical_vs_practical_note": (
                f"Statistical significance (p={p_val:.4f} vs alpha={request.alpha}) is tracked separately from "
                f"practical importance (|ATE| > {prac_thresh})."
            ),
            "hypothetical_disclaimer": (
                "Sensitivity parameters describe hypothetical omitted confounders ONLY; they do NOT detect "
                "whether actual unmeasured confounders exist in the data."
            ),
        }
        finding = EvidenceFinding(
            dimension="unmeasured_confounding_sensitivity",
            test_or_method="partial_r2_ovb_sensitivity",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result={
                "rv_zero": payload["robustness_value_zero_crossing_rv"],
                "rv_alpha": payload["robustness_value_significance_rv_alpha"],
                "rv_practical": payload["robustness_value_practical_threshold"],
            },
            evidence={"t_statistic": round(t_stat, 4), "df": df, "partial_r2_y_t": round(partial_r2_t_y, 4)},
            assumptions=[
                "Asymptotically normal effect estimator with linear-in-parameters OVB approximation (Cinelli & Hazlett, 2020).",
            ],
            limitations=[
                "Sensitivity bounds quantify hypothetical confounder strength only; they cannot verify absence of hidden bias.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
