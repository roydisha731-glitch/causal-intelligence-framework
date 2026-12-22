"""VanderWeele & Ding (2017) E-Value Sensitivity Calculator (Stage 11, Section 7).

Strictly supports ONLY eligible effect measures:
- Risk Ratio (direct)
- Odds Ratio (rare outcome RR ~ OR; common outcome VanderWeele sqrt(OR) approximation)
- Risk Difference ONLY when explicit baseline_risk p0 in (0, 1) yields valid RR = (p0 + RD) / p0

Refuses raw continuous ATEs or unspecified effect measures cleanly.
"""

from __future__ import annotations

import math
from typing import Any

from cif.schemas.evidence import (
    EValueEffectMeasure,
    EValueRequest,
    EvidenceFinding,
    EvidenceStatus,
)


class EValueCalculator:
    """Computes exact E-values for point estimates and confidence limits closest to null."""

    @staticmethod
    def _e_from_rr(rr: float) -> float:
        rr_eff = rr if rr >= 1.0 else (1.0 / rr)
        return float(rr_eff + math.sqrt(rr_eff * (rr_eff - 1.0)))

    @staticmethod
    def _convert_to_rr(
        measure: EValueEffectMeasure,
        val: float,
        baseline_risk: float | None,
    ) -> tuple[float, str]:
        if measure == EValueEffectMeasure.RISK_RATIO:
            return float(val), "Direct Risk Ratio (no conversion approximation required)."
        if measure == EValueEffectMeasure.ODDS_RATIO_RARE_OUTCOME:
            return (
                float(val),
                "Rare-outcome approximation (outcome prevalence < 15% assumed so OR approximates RR).",
            )
        if measure == EValueEffectMeasure.ODDS_RATIO_COMMON_OUTCOME_SQRT:
            return (
                math.sqrt(float(val)),
                "Common-outcome VanderWeele square-root approximation (RR ~ sqrt(OR)).",
            )
        assert baseline_risk is not None
        rr = (baseline_risk + float(val)) / baseline_risk
        return (
            float(rr),
            f"Converted Risk Difference (RD={val}) to Risk Ratio RR = (p0 + RD)/p0 using supplied baseline_risk p0={baseline_risk}.",
        )

    def calculate(self, request: EValueRequest) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        rr_point, conv_note = self._convert_to_rr(
            request.effect_measure, request.point_estimate, request.baseline_risk
        )
        e_point = round(self._e_from_rr(rr_point), 6)

        e_ci: float | None = None
        ci_note = "Confidence interval not supplied; E-value for CI limit unavailable."
        ci_spans_null = False

        if request.ci_lower is not None and request.ci_upper is not None:
            rr_lo, _ = self._convert_to_rr(request.effect_measure, request.ci_lower, request.baseline_risk)
            rr_hi, _ = self._convert_to_rr(request.effect_measure, request.ci_upper, request.baseline_risk)
            if rr_lo <= 1.0 <= rr_hi:
                e_ci = 1.0
                ci_spans_null = True
                ci_note = "Confidence interval spans the null (RR=1.0), so E-value for CI limit is 1.0."
            elif rr_point >= 1.0:
                e_ci = round(self._e_from_rr(rr_lo), 6)
                ci_note = f"Computed from lower CI bound converted to RR={rr_lo:.4f} (closest to null)."
            else:
                e_ci = round(self._e_from_rr(rr_hi), 6)
                ci_note = f"Computed from upper CI bound converted to RR={rr_hi:.4f} (closest to null)."

        warnings: list[str] = []
        if ci_spans_null:
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"Point E-value={e_point:.3f}, but CI spans the null (CI E-value=1.0); "
                "zero hidden confounding is required for statistical insignificance."
            )
        elif e_point < 1.5 or (e_ci is not None and e_ci < 1.25):
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"Low E-value (point={e_point:.3f}, CI={e_ci}): relatively weak unmeasured confounding "
                "(RR-scale associations < 1.5 with both treatment and outcome) could explain away the observed estimate."
            )
        else:
            status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "info"
            interp = (
                f"Point E-value={e_point:.3f}" + (f" (CI E-value={e_ci:.3f})" if e_ci is not None else "") + ". "
                "Hypothetical unmeasured confounding would need risk-ratio associations of at least this magnitude "
                "with BOTH treatment and outcome to explain away the estimate. E-values NEVER prove hidden confounding is absent."
            )

        payload: dict[str, Any] = {
            "original_effect_measure": request.effect_measure.value,
            "original_point_estimate": request.point_estimate,
            "baseline_risk": request.baseline_risk,
            "converted_risk_ratio": round(rr_point, 6),
            "conversion_assumptions": conv_note,
            "e_value_point_estimate": e_point,
            "e_value_ci_limit": e_ci,
            "ci_limit_note": ci_note,
            "ci_spans_null": ci_spans_null,
            "e_value_disclaimer": (
                "E-values are worst-case sensitivity summaries under VanderWeele-Ding assumptions; "
                "they do NOT measure actual hidden confounding or prove causal validity."
            ),
        }
        finding = EvidenceFinding(
            dimension="unmeasured_confounding_sensitivity",
            test_or_method="e_value_sensitivity",
            input_artifact_references=[request.estimation_id] if request.estimation_id else [],
            status=status,
            result={"e_value_point": e_point, "e_value_ci": e_ci, "converted_rr": round(rr_point, 4)},
            evidence={"conversion": conv_note, "ci_spans_null": ci_spans_null},
            assumptions=[conv_note, "VanderWeele & Ding (2017) bounding-factor inequality on the risk-ratio scale."],
            limitations=[
                "Does not prove unmeasured confounding is absent; multiple weak confounders can act jointly.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
