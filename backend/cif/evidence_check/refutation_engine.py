"""Refutation Engine Orchestrator (Stage 11, Section 5).

Unifies:
- Random Common Cause (PlaceboTestEngine)
- Placebo Treatment (PlaceboTestEngine)
- Placebo Outcome / Negative Control (NegativeControlEngine)
- Subsample Stability (reproducible without-replacement subsamples — explicitly NOT independent replication)
- Bootstrap Stability (reproducible with-replacement resampling — explicitly sampling uncertainty ONLY)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.evidence_check.negative_controls import NegativeControlEngine
from cif.evidence_check.placebo_tests import PlaceboTestEngine, _prepare_clean_copy
from cif.schemas.causal_estimation import EstimationResultRecord
from cif.schemas.evidence import (
    BootstrapStabilityRequest,
    EvidenceFinding,
    EvidenceStatus,
    PlaceboOutcomeRequest,
    PlaceboTreatmentRequest,
    RandomCommonCauseRequest,
    SubsampleStabilityRequest,
)


class RefutationEngine:
    """Orchestrates all 5 Stage 11 causal refutation and resampling stability tests."""

    def __init__(
        self,
        placebo_engine: PlaceboTestEngine | None = None,
        negative_controls: NegativeControlEngine | None = None,
    ) -> None:
        self._placebo = placebo_engine or PlaceboTestEngine()
        self._neg = negative_controls or NegativeControlEngine()

    def run_random_common_cause(
        self,
        request: RandomCommonCauseRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        return self._placebo.run_random_common_cause(request, estimation, df, estimation_service)

    def run_placebo_treatment(
        self,
        request: PlaceboTreatmentRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        return self._placebo.run_placebo_treatment(request, estimation, df, estimation_service)

    def run_placebo_outcome(
        self,
        request: PlaceboOutcomeRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        return self._neg.run_placebo_outcome(request, estimation, df, estimation_service)

    def run_subsample_stability(
        self,
        request: SubsampleStabilityRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        runner = estimation_service.estimator_registry.get_runner(estimation.estimator)
        orig_ate = float(estimation.ate.estimate or 0.0)
        orig_ci_lo = estimation.ate.ci_lower
        orig_ci_hi = estimation.ate.ci_upper
        adj_vars = list(estimation.adjustment_set)
        cols = [estimation.treatment, estimation.outcome, *adj_vars]
        clean_base = _prepare_clean_copy(df, cols, estimation.config.missing_data_policy)
        n = len(clean_base)
        sub_n = max(20, int(round(n * request.subsample_fraction)))
        rng = np.random.default_rng(request.random_seed)

        ates: list[float] = []
        ci_overlaps = 0
        failed_reps = 0

        for i in range(request.n_subsamples):
            idx = rng.choice(n, size=min(sub_n, n), replace=False)
            sub_df = clean_base.iloc[idx].reset_index(drop=True)
            cfg = estimation.config.model_copy(
                update={
                    "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 20),
                    "strict_positivity_refusal": False,
                    "random_seed": request.random_seed + i + 1,
                }
            )
            try:
                out = runner.estimate(
                    sub_df,
                    estimation.treatment,
                    estimation.outcome,
                    adj_vars,
                    cfg,
                    estimation_service.uncertainty_service,
                )
                if out.ate.estimate is not None and np.isfinite(out.ate.estimate):
                    ates.append(float(out.ate.estimate))
                    if (
                        orig_ci_lo is not None
                        and orig_ci_hi is not None
                        and out.ate.ci_lower is not None
                        and out.ate.ci_upper is not None
                        and max(orig_ci_lo, out.ate.ci_lower) <= min(orig_ci_hi, out.ate.ci_upper)
                    ):
                        ci_overlaps += 1
                else:
                    failed_reps += 1
            except Exception:
                failed_reps += 1

        warnings: list[str] = []
        if len(ates) < 2:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = "Insufficient subsample repetitions succeeded to evaluate subsample stability."
            sign_rate, mean_v, std_v = None, None, None
        else:
            arr = np.asarray(ates, dtype=float)
            mean_v = round(float(np.mean(arr)), 6)
            std_v = round(float(np.std(arr, ddof=1)), 6)
            sign_rate = round(
                float(np.mean(np.sign(arr) == np.sign(orig_ate))) if orig_ate != 0.0 else 1.0,
                4,
            )
            if sign_rate < 0.80:
                status = EvidenceStatus.CONTRADICTORY_EVIDENCE
                severity = "critical"
                interp = (
                    f"Subsample sign consistency is low ({sign_rate:.1%} match original sign across {len(ates)} subsamples); "
                    "effect direction is unstable under subsampling."
                )
            elif sign_rate < 1.0 or failed_reps > 0:
                status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
                severity = "warning"
                interp = (
                    f"Subsample stability showed partial sensitivity (sign_consistency={sign_rate:.1%}, "
                    f"failed_reps={failed_reps}, mean={mean_v:.4f}, SD={std_v:.4f})."
                )
            else:
                status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
                severity = "info"
                interp = (
                    f"Directionally stable across {len(ates)} subsamples ({request.subsample_fraction:.0%} size): "
                    f"mean={mean_v:.4f}, SD={std_v:.4f}, 100% sign consistency. "
                    "Caveat: subsample stability is NOT independent external replication."
                )

        if failed_reps > 0:
            warnings.append(f"{failed_reps}/{request.n_subsamples} subsample repetitions failed.")

        payload = {
            "test_name": "subsample_stability",
            "subsample_fraction": request.subsample_fraction,
            "subsample_size": sub_n,
            "original_ate": round(orig_ate, 6),
            "subsample_ates": [round(v, 6) for v in ates],
            "mean_ate": mean_v,
            "std_ate": std_v,
            "sign_consistency_rate": sign_rate,
            "ci_overlap_count": ci_overlaps,
            "successful_repetitions": len(ates),
            "failed_repetitions": failed_reps,
            "random_seed": request.random_seed,
            "replication_disclaimer": "Subsample agreement is NOT independent external replication.",
        }
        finding = EvidenceFinding(
            dimension="refutation_tests",
            test_or_method="subsample_stability_refutation",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result=payload,
            evidence={"sign_consistency_rate": sign_rate, "std_ate": std_v, "failed_repetitions": failed_reps},
            assumptions=["Effect estimate should not hinge on a small handful of influential rows."],
            limitations=["Subsampling the same dataset cannot detect systematic confounding or selection bias."],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings

    def run_bootstrap_stability(
        self,
        request: BootstrapStabilityRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        runner = estimation_service.estimator_registry.get_runner(estimation.estimator)
        orig_ate = float(estimation.ate.estimate or 0.0)
        adj_vars = list(estimation.adjustment_set)
        cols = [estimation.treatment, estimation.outcome, *adj_vars]
        clean_base = _prepare_clean_copy(df, cols, estimation.config.missing_data_policy)
        n = len(clean_base)
        rng = np.random.default_rng(request.random_seed)

        boot_ates: list[float] = []
        failed_reps = 0
        for i in range(request.n_bootstrap):
            idx = rng.integers(0, n, size=n)
            b_df = clean_base.iloc[idx].reset_index(drop=True)
            cfg = estimation.config.model_copy(
                update={
                    "bootstrap_replicates": 20,
                    "strict_positivity_refusal": False,
                    "random_seed": request.random_seed + 500 + i,
                }
            )
            try:
                out = runner.estimate(
                    b_df,
                    estimation.treatment,
                    estimation.outcome,
                    adj_vars,
                    cfg,
                    estimation_service.uncertainty_service,
                )
                if out.ate.estimate is not None and np.isfinite(out.ate.estimate):
                    boot_ates.append(float(out.ate.estimate))
                else:
                    failed_reps += 1
            except Exception:
                failed_reps += 1

        warnings: list[str] = []
        if len(boot_ates) < 3:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = "Too few bootstrap repetitions succeeded to construct empirical percentile intervals."
            mean_b, std_b, pct_lo, pct_hi, sign_rate = None, None, None, None, None
        else:
            arr = np.asarray(boot_ates, dtype=float)
            alpha = 1.0 - request.confidence_level
            mean_b = round(float(np.mean(arr)), 6)
            std_b = round(float(np.std(arr, ddof=1)), 6)
            pct_lo = round(float(np.quantile(arr, alpha / 2.0)), 6)
            pct_hi = round(float(np.quantile(arr, 1.0 - alpha / 2.0)), 6)
            sign_rate = round(
                float(np.mean(np.sign(arr) == np.sign(orig_ate))) if orig_ate != 0.0 else 1.0,
                4,
            )
            crosses_zero = pct_lo <= 0.0 <= pct_hi
            if crosses_zero:
                status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
                severity = "warning"
                interp = (
                    f"Bootstrap {int(request.confidence_level*100)}% percentile interval [{pct_lo:.4f}, {pct_hi:.4f}] "
                    f"includes zero (sign_consistency={sign_rate:.1%}); an insignificant result MUST NOT be labeled robust."
                )
            else:
                status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
                severity = "info"
                interp = (
                    f"Bootstrap {int(request.confidence_level*100)}% interval [{pct_lo:.4f}, {pct_hi:.4f}] excludes zero "
                    f"(mean={mean_b:.4f}, SD={std_b:.4f}, sign_consistency={sign_rate:.1%}). "
                    "Caveat: bootstrap captures finite-sample variance ONLY, NOT identification or structural robustness."
                )

        if failed_reps > 0:
            warnings.append(f"{failed_reps}/{request.n_bootstrap} bootstrap repetitions failed.")

        payload = {
            "test_name": "bootstrap_stability",
            "original_ate": round(orig_ate, 6),
            "successful_repetitions": len(boot_ates),
            "failed_repetitions": failed_reps,
            "mean_ate": mean_b,
            "std_ate": std_b,
            "confidence_level": request.confidence_level,
            "percentile_ci_lower": pct_lo,
            "percentile_ci_upper": pct_hi,
            "sign_consistency_rate": sign_rate,
            "random_seed": request.random_seed,
            "bootstrap_ates_summary": {
                "min": round(float(np.min(boot_ates)), 6) if boot_ates else None,
                "median": round(float(np.median(boot_ates)), 6) if boot_ates else None,
                "max": round(float(np.max(boot_ates)), 6) if boot_ates else None,
            },
            "sampling_vs_structural_disclaimer": (
                "Bootstrap resampling measures finite-sample sampling uncertainty ONLY and is strictly distinct "
                "from structural or causal identification robustness."
            ),
        }
        finding = EvidenceFinding(
            dimension="refutation_tests",
            test_or_method="bootstrap_stability_refutation",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result=payload,
            evidence={"percentile_ci": [pct_lo, pct_hi], "sign_consistency_rate": sign_rate, "failed_repetitions": failed_reps},
            assumptions=["Empirical bootstrap approximates finite-sample estimator variance under i.i.d. sampling."],
            limitations=["Does NOT quantify unmeasured confounding, DAG misspecification, or transportability."],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
