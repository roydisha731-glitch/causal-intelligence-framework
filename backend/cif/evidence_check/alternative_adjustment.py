"""Alternative Valid Adjustment-Set Robustness Evaluator (Stage 11, Section 9).

Re-estimates causal effects strictly across adjustment sets verified as graphically valid
by Stage 6 Causal Identification. Rejects arbitrary or invalid covariate subsets outside
the identified graph.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.core.exceptions import EvidenceRefusedError
from cif.evidence_check.placebo_tests import _prepare_clean_copy
from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.evidence import (
    AlternativeAdjustmentRequest,
    EvidenceFinding,
    EvidenceStatus,
)


class AlternativeAdjustmentEvaluator:
    """Compares causal effect estimates across multiple Stage 6 valid adjustment sets."""

    def evaluate(
        self,
        request: AlternativeAdjustmentRequest,
        estimation: EstimationResultRecord,
        identification: IdentificationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        if not identification.is_identifiable:
            raise EvidenceRefusedError(
                f"Alternative adjustment-set robustness refused: Stage 6 identification '{identification.identification_id}' "
                "is NOT identifiable."
            )

        valid_sets_canonical = [sorted(s.variables) for s in identification.valid_adjustment_sets]
        valid_lookup = {tuple(s) for s in valid_sets_canonical}

        if request.candidate_adjustment_sets is not None:
            invalid_requested = [
                s for s in request.candidate_adjustment_sets if tuple(sorted(s)) not in valid_lookup
            ]
            if invalid_requested:
                raise EvidenceRefusedError(
                    f"Refused invalid or unidentified adjustment set(s): {invalid_requested}. "
                    "CIF only compares adjustment sets verified valid by Stage 6 identification."
                )
            sets_to_run = [sorted(s) for s in request.candidate_adjustment_sets][: request.max_sets]
        else:
            sets_to_run = valid_sets_canonical[: request.max_sets]

        warnings: list[str] = []
        if len(sets_to_run) < 2:
            warnings.append(
                f"Stage 6 identification '{identification.identification_id}' has only {len(sets_to_run)} valid "
                "adjustment set; multi-set robustness comparison cannot test alternative backdoor sets."
            )

        runner = estimation_service.estimator_registry.get_runner(estimation.estimator)
        per_set_results: list[dict[str, Any]] = []
        ates: list[float] = []
        failed_sets: list[list[str]] = []

        for idx, adj_set in enumerate(sets_to_run):
            cols = [estimation.treatment, estimation.outcome, *adj_set]
            missing_cols = [c for c in cols if c not in df.columns]
            if missing_cols:
                failed_sets.append(adj_set)
                continue
            clean_df = _prepare_clean_copy(df, cols, estimation.config.missing_data_policy)
            cfg = estimation.config.model_copy(
                update={
                    "adjustment_variables": adj_set,
                    "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 30),
                    "strict_positivity_refusal": False,
                    "random_seed": request.random_seed + idx,
                }
            )
            try:
                out = runner.estimate(
                    clean_df,
                    estimation.treatment,
                    estimation.outcome,
                    adj_set,
                    cfg,
                    estimation_service.uncertainty_service,
                )
                if out.ate.estimate is not None and np.isfinite(out.ate.estimate):
                    ates.append(float(out.ate.estimate))
                    per_set_results.append(
                        {
                            "adjustment_set": adj_set,
                            "ate": round(float(out.ate.estimate), 6),
                            "standard_error": round(float(out.ate.standard_error), 6) if out.ate.standard_error is not None else None,
                            "ci_lower": round(float(out.ate.ci_lower), 6) if out.ate.ci_lower is not None else None,
                            "ci_upper": round(float(out.ate.ci_upper), 6) if out.ate.ci_upper is not None else None,
                            "sample_size": int(len(clean_df)),
                        }
                    )
                else:
                    failed_sets.append(adj_set)
            except Exception:
                failed_sets.append(adj_set)

        sign_flip = False
        ate_spread = 0.0
        sensitive_vars: list[str] = []

        if len(ates) < 2:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = (
                f"Only {len(ates)} valid adjustment set(s) produced an estimate; at least 2 valid sets "
                "are needed for alternative adjustment-set robustness."
            )
        else:
            ate_min, ate_max = min(ates), max(ates)
            ate_spread = round(ate_max - ate_min, 6)
            signs = {int(np.sign(a)) for a in ates if a != 0.0}
            sign_flip = len(signs) > 1
            mean_abs = max(float(np.mean(np.abs(ates))), 1e-6)
            rel_spread = ate_spread / mean_abs

            # Identify variables whose presence differentiates the extreme estimates
            min_set = set(per_set_results[int(np.argmin(ates))]["adjustment_set"])
            max_set = set(per_set_results[int(np.argmax(ates))]["adjustment_set"])
            sensitive_vars = sorted(min_set ^ max_set)

            if sign_flip:
                status = EvidenceStatus.CONTRADICTORY_EVIDENCE
                severity = "critical"
                interp = (
                    f"Sign flip across Stage 6 valid adjustment sets (ATE range [{ate_min:.4f}, {ate_max:.4f}]); "
                    f"differing variable(s): {', '.join(sensitive_vars) or 'none'}. "
                    "Possible graph misspecification or residual confounding."
                )
            elif rel_spread > 0.25:
                status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
                severity = "warning"
                interp = (
                    f"Substantial magnitude variation across valid adjustment sets (ATE range [{ate_min:.4f}, {ate_max:.4f}], "
                    f"spread={ate_spread:.4f}, differing variable(s): {', '.join(sensitive_vars) or 'none'})."
                )
            else:
                status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
                severity = "info"
                interp = (
                    f"Consistent sign and magnitude across {len(ates)} Stage 6 valid adjustment sets "
                    f"(ATE range [{ate_min:.4f}, {ate_max:.4f}], spread={ate_spread:.4f}). "
                    "Caveat: all valid sets remain conditional on the same candidate causal graph."
                )

        payload: dict[str, Any] = {
            "identification_id": identification.identification_id,
            "estimation_id": estimation.estimation_id,
            "estimator": estimation.estimator.value,
            "valid_sets_evaluated": len(per_set_results),
            "failed_sets": failed_sets,
            "per_set_estimates": per_set_results,
            "ate_min": round(min(ates), 6) if ates else None,
            "ate_max": round(max(ates), 6) if ates else None,
            "ate_spread": ate_spread,
            "sign_flip_detected": sign_flip,
            "sensitive_differentiating_variables": sensitive_vars,
            "stage6_results_preserved": True,
        }
        finding = EvidenceFinding(
            dimension="adjustment_set_robustness",
            test_or_method="alternative_adjustment_set_robustness",
            input_artifact_references=[identification.identification_id, estimation.estimation_id],
            status=status,
            result={"valid_sets_evaluated": len(per_set_results), "ate_spread": ate_spread, "sign_flip": sign_flip},
            evidence={"sensitive_variables": sensitive_vars, "ate_range": [payload["ate_min"], payload["ate_max"]]},
            assumptions=["All evaluated adjustment sets satisfy Stage 6 backdoor identification on the candidate graph."],
            limitations=["Agreement across adjustment sets derived from one candidate graph cannot validate the graph itself."],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
