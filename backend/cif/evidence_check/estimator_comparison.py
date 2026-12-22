"""Cross-Estimator Robustness Comparator (Stage 11, Section 10).

Consumes persisted Stage 7 EstimationResultRecord artifacts directly across G-computation,
IPTW, Propensity Score Matching, AIPW, and Linear Adjustment.
Never silently reruns or substitutes failed estimators; clearly separates independent
robustness evidence from shared identification assumptions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cif.schemas.causal_estimation import EstimationResultRecord, EstimationStatus
from cif.schemas.evidence import (
    EstimatorRobustnessRequest,
    EvidenceFinding,
    EvidenceStatus,
)


class EstimatorRobustnessEvaluator:
    """Evaluates sign consistency, CI overlap, practical spread, and diagnostic differences across Stage 7 estimators."""

    @staticmethod
    def evaluate(
        request: EstimatorRobustnessRequest,
        estimations: list[EstimationResultRecord],
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        warnings: list[str] = []
        valid_records: list[EstimationResultRecord] = []
        failed_records: list[dict[str, Any]] = []

        for est in estimations:
            if est.status != EstimationStatus.ESTIMATED_UNDER_ASSUMPTIONS or est.ate.estimate is None:
                failed_records.append(
                    {
                        "estimation_id": est.estimation_id,
                        "estimator": est.estimator.value,
                        "status": est.status.value,
                        "refusal_reason": est.refusal_reason,
                    }
                )
            else:
                valid_records.append(est)

        if failed_records:
            warnings.append(
                f"{len(failed_records)} estimation artifact(s) were refused/failed and are reported explicitly without silent substitution."
            )

        items = [
            {
                "estimation_id": e.estimation_id,
                "estimator": e.estimator.value,
                "treatment": e.treatment,
                "outcome": e.outcome,
                "adjustment_set": e.adjustment_set,
                "ate": round(float(e.ate.estimate), 6) if e.ate.estimate is not None else None,
                "standard_error": round(float(e.ate.standard_error), 6) if e.ate.standard_error is not None else None,
                "ci_lower": round(float(e.ate.ci_lower), 6) if e.ate.ci_lower is not None else None,
                "ci_upper": round(float(e.ate.ci_upper), 6) if e.ate.ci_upper is not None else None,
                "sample_size": e.diagnostics.sample_size,
                "effective_sample_size": e.diagnostics.effective_sample_size,
                "max_abs_smd_after": e.diagnostics.max_abs_smd_after,
                "positivity_adequate": e.diagnostics.propensity_overlap.positivity_adequate,
            }
            for e in valid_records
        ]

        sign_flip = False
        ci_all_overlap = False
        ate_spread = 0.0

        if len(valid_records) < 2:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = (
                f"Only {len(valid_records)} completed estimation artifact(s) available; at least 2 distinct "
                "completed estimators are required for cross-estimator robustness."
            )
            ate_min, ate_max = None, None
        else:
            ates = [float(e.ate.estimate) for e in valid_records if e.ate.estimate is not None]
            ate_min, ate_max = round(min(ates), 6), round(max(ates), 6)
            ate_spread = round(ate_max - ate_min, 6)
            signs = {int(np.sign(a)) for a in ates if a != 0.0}
            sign_flip = len(signs) > 1

            # Check pairwise CI overlap across all estimators that reported CIs
            cis = [
                (float(e.ate.ci_lower), float(e.ate.ci_upper))
                for e in valid_records
                if e.ate.ci_lower is not None and e.ate.ci_upper is not None
            ]
            if len(cis) >= 2:
                ci_all_overlap = max(lo for lo, _ in cis) <= min(hi for _, hi in cis)

            if sign_flip:
                status = EvidenceStatus.CONTRADICTORY_EVIDENCE
                severity = "critical"
                interp = (
                    f"Estimators disagree on effect direction (ATE range [{ate_min:.4f}, {ate_max:.4f}], "
                    f"spread={ate_spread:.4f}); contradictory cross-estimator evidence."
                )
            elif ate_spread > request.practical_difference_threshold or not ci_all_overlap or failed_records:
                status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
                severity = "warning"
                interp = (
                    f"Substantial cross-estimator discrepancy (ATE range [{ate_min:.4f}, {ate_max:.4f}], "
                    f"spread={ate_spread:.4f} vs practical threshold {request.practical_difference_threshold}, "
                    f"all_cis_overlap={ci_all_overlap}, failed_estimators={len(failed_records)})."
                )
            else:
                status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
                severity = "info"
                interp = (
                    f"Consistent direction and overlapping confidence intervals across {len(valid_records)} estimators "
                    f"(ATE range [{ate_min:.4f}, {ate_max:.4f}], spread={ate_spread:.4f}). "
                    "Caveat: estimator agreement checks functional-form sensitivity ONLY — all estimators share "
                    "unconfoundedness, positivity, and graph assumptions and agreement NEVER proves causality."
                )

        payload: dict[str, Any] = {
            "estimators_compared": [e.estimator.value for e in valid_records],
            "completed_count": len(valid_records),
            "failed_or_refused_estimators": failed_records,
            "items": items,
            "ate_min": ate_min,
            "ate_max": ate_max,
            "ate_spread": ate_spread,
            "sign_flip_detected": sign_flip,
            "all_confidence_intervals_overlap": ci_all_overlap,
            "practical_difference_threshold": request.practical_difference_threshold,
            "shared_assumptions_disclaimer": (
                "Cross-estimator agreement reflects reduced sensitivity to functional form ONLY; "
                "all compared backdoor estimators share conditional exchangeability and graph assumptions."
            ),
        }
        finding = EvidenceFinding(
            dimension="estimator_robustness",
            test_or_method="estimator_robustness_comparison",
            input_artifact_references=[e.estimation_id for e in estimations],
            status=status,
            result={"ate_spread": ate_spread, "sign_flip": sign_flip, "all_cis_overlap": ci_all_overlap},
            evidence={"estimators": payload["estimators_compared"], "failed_count": len(failed_records)},
            assumptions=["All compared estimators target the same identified treatment-outcome estimand."],
            limitations=[
                "Estimator agreement NEVER proves causal validity or rules out unmeasured confounding.",
                "Failed estimators are never silently replaced.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
