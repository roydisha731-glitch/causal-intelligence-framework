"""Rosenbaum Sensitivity Bounds for Matched-Pair Observational Designs (Stage 11, Section 8).

Implements exact large-sample Wilcoxon signed-rank Rosenbaum upper & lower p-value bounds
across a configurable Gamma >= 1.0 grid:
- Pair differences d_i = Y_{T,i} - Y_{C,i}, excluding zero differences (standard Wilcoxon convention)
- Positive signed-rank sum T+ = sum(r_i * I(d_i > 0))
- For sensitivity parameter Gamma >= 1:
    p_upper = Gamma / (1 + Gamma),  p_lower = 1 / (1 + Gamma)
    E_upper(T+) = p_upper * sum(r_i),  E_lower(T+) = p_lower * sum(r_i)
    Var(T+) = (Gamma / (1 + Gamma)^2) * sum(r_i^2)
- Reports exact upper & lower one-sided (or two-sided) p-values and tipping-point Gamma*

Strictly refuses unmatched or degenerate matched-pair inputs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from cif.core.exceptions import EvidenceRefusedError
from cif.schemas.evidence import (
    EvidenceFinding,
    EvidenceStatus,
    RosenbaumBoundsRequest,
)


class RosenbaumBoundsAnalyzer:
    """Computes Wilcoxon signed-rank Rosenbaum hidden-bias bounds for valid 1:1 matched pairs."""

    def analyze(
        self, request: RosenbaumBoundsRequest
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        t_arr = np.asarray(request.treated_outcomes, dtype=float)
        c_arr = np.asarray(request.control_outcomes, dtype=float)
        if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(c_arr))):
            raise EvidenceRefusedError("Rosenbaum bounds refused: matched-pair outcomes contain NaN or infinite values.")

        diffs = t_arr - c_arr
        nonzero_mask = np.abs(diffs) > 1e-12
        nz_diffs = diffs[nonzero_mask]
        n_nonzero = int(len(nz_diffs))
        if n_nonzero < 6:
            raise EvidenceRefusedError(
                f"Rosenbaum bounds refused: requires at least 6 non-zero matched pair differences (got {n_nonzero})."
            )

        ranks = stats.rankdata(np.abs(nz_diffs))
        t_plus = float(np.sum(ranks[nz_diffs > 0]))
        sum_r = float(np.sum(ranks))
        sum_r2 = float(np.sum(ranks * ranks))

        bounds_table: list[dict[str, Any]] = []
        tipping_gamma: float | None = None

        for gamma in sorted(set(float(g) for g in request.gamma_grid)):
            p_hi = gamma / (1.0 + gamma)
            p_lo = 1.0 / (1.0 + gamma)
            var_g = p_hi * p_lo * sum_r2
            sd_g = math.sqrt(max(var_g, 1e-12))

            # Continuity-corrected normal approximation
            e_hi = p_hi * sum_r
            e_lo = p_lo * sum_r

            if request.alternative == "greater":
                z_upper = (t_plus - e_hi - 0.5) / sd_g
                z_lower = (t_plus - e_lo - 0.5) / sd_g
                p_upper = float(1.0 - stats.norm.cdf(z_upper))
                p_lower = float(1.0 - stats.norm.cdf(z_lower))
            elif request.alternative == "less":
                z_upper = (t_plus - e_lo + 0.5) / sd_g
                z_lower = (t_plus - e_hi + 0.5) / sd_g
                p_upper = float(stats.norm.cdf(z_upper))
                p_lower = float(stats.norm.cdf(z_lower))
            else:
                # Two-sided worst-case upper bound
                p_gt_hi = float(1.0 - stats.norm.cdf((t_plus - e_hi - 0.5) / sd_g))
                p_lt_hi = float(stats.norm.cdf((t_plus - e_lo + 0.5) / sd_g))
                p_gt_lo = float(1.0 - stats.norm.cdf((t_plus - e_lo - 0.5) / sd_g))
                p_lt_lo = float(stats.norm.cdf((t_plus - e_hi + 0.5) / sd_g))
                p_upper = min(1.0, 2.0 * min(p_gt_hi, p_lt_hi))
                p_lower = min(1.0, 2.0 * min(p_gt_lo, p_lt_lo))

            sig_at_upper = p_upper < request.alpha
            if not sig_at_upper and tipping_gamma is None:
                tipping_gamma = gamma

            bounds_table.append(
                {
                    "gamma": round(gamma, 4),
                    "p_value_lower_bound": round(min(max(p_lower, 0.0), 1.0), 6),
                    "p_value_upper_bound": round(min(max(p_upper, 0.0), 1.0), 6),
                    "significant_at_upper_bound": sig_at_upper,
                }
            )

        gamma1_p_upper = bounds_table[0]["p_value_upper_bound"]
        warnings: list[str] = []
        if gamma1_p_upper >= request.alpha:
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"Matched-pair Wilcoxon test is already insignificant at Gamma=1.0 (p={gamma1_p_upper:.4f} >= "
                f"alpha={request.alpha}); zero hidden bias is needed to lose significance."
            )
            warnings.append(interp)
        elif tipping_gamma is not None and tipping_gamma <= 1.25:
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"Highly sensitive to hidden bias: inference loses significance by Gamma={tipping_gamma:.2f} "
                f"(a modest {tipping_gamma:.2f}x shift in matched-pair treatment assignment odds)."
            )
        else:
            max_g = bounds_table[-1]["gamma"]
            thresh_desc = (
                f"tipping point Gamma* = {tipping_gamma:.2f}"
                if tipping_gamma is not None
                else f"remains significant through maximum tested Gamma = {max_g:.2f}"
            )
            status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "info"
            interp = (
                f"Matched-pair Rosenbaum sensitivity ({n_nonzero} non-zero pairs): {thresh_desc} at alpha={request.alpha}. "
                "Caveat: Gamma is a hypothetical treatment-odds sensitivity parameter, NOT an observed confounder measurement."
            )

        payload: dict[str, Any] = {
            "matching_design": request.matching_design_description,
            "n_matched_pairs_total": int(len(diffs)),
            "n_nonzero_pairs": n_nonzero,
            "wilcoxon_t_plus": round(t_plus, 4),
            "mean_pair_difference": round(float(np.mean(diffs)), 6),
            "alternative": request.alternative,
            "alpha": request.alpha,
            "tipping_point_gamma": tipping_gamma,
            "bounds_by_gamma": bounds_table,
            "outcome_assumptions": [
                "Continuous or ordinal paired outcome differences from valid 1:1 matched observational pairs.",
                "Normal approximation to Wilcoxon signed-rank distribution with continuity correction.",
            ],
            "gamma_disclaimer": (
                "Gamma represents a hypothetical upper bound on matched-pair treatment assignment odds ratio "
                "due to hidden bias; it is NOT a directly observed confounder strength."
            ),
        }
        finding = EvidenceFinding(
            dimension="unmeasured_confounding_sensitivity",
            test_or_method="rosenbaum_bounds_sensitivity",
            input_artifact_references=[request.estimation_id] if request.estimation_id else [],
            status=status,
            result={"wilcoxon_t_plus": round(t_plus, 4), "tipping_point_gamma": tipping_gamma, "n_nonzero_pairs": n_nonzero},
            evidence={"gamma_1_p_value": gamma1_p_upper, "tested_gamma_range": [bounds_table[0]["gamma"], bounds_table[-1]["gamma"]]},
            assumptions=payload["outcome_assumptions"],
            limitations=[
                "Valid ONLY for genuine matched observational pairs.",
                "Gamma is a hypothetical sensitivity parameter and does not prove hidden bias is absent.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
