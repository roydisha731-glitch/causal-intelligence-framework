"""Negative-Control (Placebo Outcome) Refutation Engine (Stage 11, Section 5 C).

Requires explicit researcher confirmation (`negative_control_role_confirmed=True`) and
documented scientific rationale — CIF NEVER assumes an arbitrary column is a valid negative control.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.common import MissingDataPolicy
from cif.schemas.evidence import (
    EvidenceFinding,
    EvidenceStatus,
    PlaceboOutcomeRequest,
)


class NegativeControlEngine:
    """Runs placebo-outcome negative-control checks using the original Stage 7 estimator procedure."""

    def run_placebo_outcome(
        self,
        request: PlaceboOutcomeRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        runner = estimation_service.estimator_registry.get_runner(estimation.estimator)
        adj_vars = list(estimation.adjustment_set)
        nc_col = request.placebo_outcome_column
        cols = [estimation.treatment, nc_col, *adj_vars]
        sub = df[cols].copy()
        if estimation.config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
            clean_df = sub.dropna().reset_index(drop=True)
        else:
            clean_df = sub.reset_index(drop=True)

        cfg = estimation.config.model_copy(
            update={
                "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 40),
                "strict_positivity_refusal": False,
                "random_seed": request.random_seed,
            }
        )
        out = runner.estimate(
            clean_df,
            estimation.treatment,
            nc_col,
            adj_vars,
            cfg,
            estimation_service.uncertainty_service,
        )
        est_val = out.ate.estimate
        se_val = out.ate.standard_error
        ci_lo = out.ate.ci_lower
        ci_hi = out.ate.ci_upper

        p_val: float | None = out.ate.p_value
        if p_val is None and est_val is not None and se_val is not None and se_val > 1e-12:
            z = abs(est_val) / se_val
            p_val = round(float(2.0 * (1.0 - stats.norm.cdf(z))), 6)

        suspicious = False
        if p_val is not None and p_val < request.alpha:
            suspicious = True
        elif ci_lo is not None and ci_hi is not None and (ci_lo > 0.0 or ci_hi < 0.0):
            suspicious = True

        warnings: list[str] = []
        if est_val is None:
            status = EvidenceStatus.NOT_EVALUABLE
            severity = "warning"
            interp = f"Estimator failed to produce a finite effect on negative-control outcome '{nc_col}'."
        elif suspicious:
            status = EvidenceStatus.CONTRADICTORY_EVIDENCE
            severity = "critical"
            interp = (
                f"Suspicious non-null association detected on negative-control outcome '{nc_col}' "
                f"(estimate={est_val:.4f}, SE={se_val}, p={p_val}), suggesting potential residual confounding or selection bias."
            )
            warnings.append(interp)
        else:
            status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "info"
            interp = (
                f"No statistically significant association detected on negative-control outcome '{nc_col}' "
                f"(estimate={est_val:.4f}, SE={se_val}, p={p_val}). Caveat: null negative-control association "
                "does not prove unconfoundedness for the primary outcome."
            )

        payload: dict[str, Any] = {
            "test_name": "placebo_outcome_negative_control",
            "placebo_outcome_column": nc_col,
            "scientific_rationale": request.scientific_rationale,
            "negative_control_role_confirmed": request.negative_control_role_confirmed,
            "estimate": round(float(est_val), 6) if est_val is not None else None,
            "standard_error": round(float(se_val), 6) if se_val is not None else None,
            "ci_lower": round(float(ci_lo), 6) if ci_lo is not None else None,
            "ci_upper": round(float(ci_hi), 6) if ci_hi is not None else None,
            "p_value": p_val,
            "suspicious_association_detected": suspicious,
            "sample_size": int(len(clean_df)),
            "random_seed": request.random_seed,
        }
        finding = EvidenceFinding(
            dimension="refutation_tests",
            test_or_method="placebo_outcome_negative_control",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result=payload,
            evidence={"estimate": payload["estimate"], "p_value": p_val, "suspicious": suspicious},
            assumptions=[
                f"User-validated assumption: '{nc_col}' has zero causal response to '{estimation.treatment}'."
            ],
            limitations=[
                "Validity relies entirely on the domain assumption that the selected variable is a genuine negative control.",
                "A null negative-control test does not rule out confounders unique to the primary outcome.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
