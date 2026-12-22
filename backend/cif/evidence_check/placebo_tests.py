"""Random Common Cause and Placebo Treatment Refutation Engines (Stage 11, Section 5 A & B).

Uses exact Stage 7 EstimatorRunner instances on isolated DataFrame copies without mutating
raw datasets or overwriting Stage 7 estimation artifacts.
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
    PlaceboTreatmentRequest,
    RandomCommonCauseRequest,
)


def _prepare_clean_copy(
    df: pd.DataFrame,
    cols: list[str],
    policy: MissingDataPolicy,
) -> pd.DataFrame:
    sub = df[cols].copy()
    if policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
        return sub.dropna().reset_index(drop=True)
    return sub.reset_index(drop=True)


class PlaceboTestEngine:
    """Executes reproducible Random Common Cause and Placebo Treatment refutation checks."""

    @staticmethod
    def _fast_config(estimation: EstimationResultRecord, seed: int):
        # Use modest bootstrap replicates inside refutation simulations for tractable reproducible speed
        return estimation.config.model_copy(
            update={
                "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 25),
                "strict_positivity_refusal": False,
                "random_seed": seed,
            }
        )

    def run_random_common_cause(
        self,
        request: RandomCommonCauseRequest,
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

        sim_ates: list[float] = []
        failed_reps = 0
        rcc_col = "__cif_random_common_cause__"

        for i in range(request.n_simulations):
            sim_df = clean_base.copy()
            sim_df[rcc_col] = rng.normal(0.0, 1.0, size=n)
            cfg = self._fast_config(estimation, request.random_seed + i + 1)
            try:
                out = runner.estimate(
                    sim_df,
                    estimation.treatment,
                    estimation.outcome,
                    [*adj_vars, rcc_col],
                    cfg,
                    estimation_service.uncertainty_service,
                )
                if out.ate.estimate is not None and np.isfinite(out.ate.estimate):
                    sim_ates.append(float(out.ate.estimate))
                else:
                    failed_reps += 1
            except Exception:
                failed_reps += 1

        warnings: list[str] = []
        if not sim_ates:
            status = EvidenceStatus.NOT_EVALUABLE
            severity = "warning"
            interp = "All random-common-cause repetitions failed to produce a finite estimate."
            mean_sim, abs_diff, rel_diff = None, None, None
        else:
            mean_sim = round(float(np.mean(sim_ates)), 6)
            abs_diff = round(abs(mean_sim - orig_ate), 6)
            denom = max(abs(orig_ate), 1e-6)
            rel_diff = round(abs_diff / denom, 6)
            sign_flip = (orig_ate != 0.0) and (np.sign(mean_sim) != np.sign(orig_ate))

            if sign_flip:
                status = EvidenceStatus.CONTRADICTORY_EVIDENCE
                severity = "critical"
                interp = (
                    f"Adding an independent random covariate flipped the sign of ATE ({orig_ate:.4f} -> {mean_sim:.4f}), "
                    "indicating severe estimator instability."
                )
            elif abs_diff > request.absolute_tolerance and rel_diff > request.relative_tolerance:
                status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
                severity = "warning"
                interp = (
                    f"ATE shifted beyond tolerance under random common cause (orig={orig_ate:.4f}, "
                    f"perturbed_mean={mean_sim:.4f}, abs_diff={abs_diff:.4f}, rel_diff={rel_diff:.2%})."
                )
            else:
                status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
                severity = "info"
                interp = (
                    f"ATE remained stable under independent random covariate addition (orig={orig_ate:.4f}, "
                    f"perturbed_mean={mean_sim:.4f}, abs_diff={abs_diff:.4f}). "
                    "Caveat: invariance to a synthetic noise variable NEVER proves the absence of real unmeasured confounding."
                )

        if failed_reps > 0:
            warnings.append(f"{failed_reps}/{request.n_simulations} random-common-cause repetitions failed.")

        payload = {
            "test_name": "random_common_cause",
            "original_ate": round(orig_ate, 6),
            "perturbed_ates": [round(v, 6) for v in sim_ates],
            "perturbed_ate_mean": mean_sim,
            "perturbed_ate_std": round(float(np.std(sim_ates, ddof=1)), 6) if len(sim_ates) > 1 else 0.0,
            "abs_difference": abs_diff,
            "relative_difference": rel_diff,
            "successful_repetitions": len(sim_ates),
            "failed_repetitions": failed_reps,
            "generated_variable": {"name": rcc_col, "distribution": "Normal(0, 1)", "sample_size": n},
            "random_seed": request.random_seed,
            "original_dataset_mutated": False,
        }
        finding = EvidenceFinding(
            dimension="refutation_tests",
            test_or_method="random_common_cause_refutation",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result=payload,
            evidence={"abs_difference": abs_diff, "relative_difference": rel_diff, "n_simulations": request.n_simulations},
            assumptions=["An independent N(0,1) covariate should not systematically alter a stable backdoor estimator."],
            limitations=["Passing random common cause NEVER proves absence of unobserved confounding or graph correctness."],
            severity=severity,
            interpretation=interp,
            recommended_additional_evidence=(
                ["Inspect estimator regularization/overlap and run unmeasured-confounding sensitivity analysis."]
                if status != EvidenceStatus.SUPPORTS_WITH_CAVEATS
                else []
            ),
        )
        return payload, finding, warnings

    def run_placebo_treatment(
        self,
        request: PlaceboTreatmentRequest,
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
        t_series = clean_base[estimation.treatment].to_numpy()
        unique_t = np.unique(t_series[~pd.isna(t_series)])
        is_binary = len(unique_t) == 2 and set(unique_t.tolist()).issubset({0, 1, 0.0, 1.0})

        rng = np.random.default_rng(request.random_seed)
        placebo_ates: list[float] = []
        failed_reps = 0

        for i in range(request.n_simulations):
            sim_df = clean_base.copy()
            if request.placebo_method == "permutation":
                sim_df[estimation.treatment] = rng.permutation(t_series)
            else:
                if is_binary:
                    p_treat = float(np.mean(t_series))
                    sim_df[estimation.treatment] = rng.binomial(1, p_treat, size=n)
                else:
                    mu, sd = float(np.mean(t_series)), max(float(np.std(t_series, ddof=1)), 1e-6)
                    sim_df[estimation.treatment] = rng.normal(mu, sd, size=n)

            # Reject degenerate single-class binary placebo draw
            if is_binary and len(np.unique(sim_df[estimation.treatment])) < 2:
                failed_reps += 1
                continue

            cfg = self._fast_config(estimation, request.random_seed + 100 + i)
            try:
                out = runner.estimate(
                    sim_df,
                    estimation.treatment,
                    estimation.outcome,
                    adj_vars,
                    cfg,
                    estimation_service.uncertainty_service,
                )
                if out.ate.estimate is not None and np.isfinite(out.ate.estimate):
                    placebo_ates.append(float(out.ate.estimate))
                else:
                    failed_reps += 1
            except Exception:
                failed_reps += 1

        warnings: list[str] = []
        if len(placebo_ates) < 2:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = "Insufficient valid placebo-treatment repetitions completed to evaluate null-centeredness."
            mean_p, std_p, p_val, ratio = None, None, None, None
        else:
            arr = np.asarray(placebo_ates, dtype=float)
            mean_p = round(float(np.mean(arr)), 6)
            std_p = round(float(np.std(arr, ddof=1)), 6)
            se_p = std_p / np.sqrt(len(arr))
            t_stat = abs(mean_p) / max(se_p, 1e-9)
            p_val = round(float(2.0 * (1.0 - stats.t.cdf(t_stat, df=len(arr) - 1))), 6)
            ratio = round(abs(mean_p) / max(abs(orig_ate), 1e-6), 6)

            # Flag suspicious placebo signal if mean placebo effect is both statistically non-zero AND practically non-trivial
            suspicious = (p_val < request.alpha) and (ratio > request.null_tolerance) and (abs(mean_p) > 0.05)
            if suspicious:
                status = EvidenceStatus.CONTRADICTORY_EVIDENCE
                severity = "critical"
                interp = (
                    f"Placebo treatment produced a suspicious non-zero effect (mean={mean_p:.4f}, p={p_val:.4f}, "
                    f"|placebo/orig|={ratio:.2%}), indicating potential estimator bias or specification artifact."
                )
            elif abs(orig_ate) > 0.0 and len(arr) >= 3 and np.mean(np.abs(arr) >= abs(orig_ate)) > 0.15:
                status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
                severity = "warning"
                interp = (
                    f"Original ATE ({orig_ate:.4f}) is NOT well separated from placebo null variability "
                    f"(placebo SD={std_p:.4f}, mean={mean_p:.4f}); original effect may be indistinguishable from noise."
                )
            else:
                status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
                severity = "info"
                interp = (
                    f"Placebo treatment effects centered near zero (mean={mean_p:.4f}, SD={std_p:.4f}, p={p_val:.4f}) "
                    f"relative to original ATE={orig_ate:.4f}. Caveat: passing placebo treatment does NOT rule out "
                    "unmeasured confounding of the real treatment."
                )

        if failed_reps > 0:
            warnings.append(f"{failed_reps}/{request.n_simulations} placebo-treatment repetitions failed.")

        payload = {
            "test_name": "placebo_treatment",
            "placebo_method": request.placebo_method,
            "treatment_type_preserved": "binary" if is_binary else "continuous",
            "original_ate": round(orig_ate, 6),
            "placebo_ates": [round(v, 6) for v in placebo_ates],
            "placebo_mean": mean_p,
            "placebo_std": std_p,
            "null_test_p_value": p_val,
            "abs_placebo_to_original_ratio": ratio,
            "successful_repetitions": len(placebo_ates),
            "failed_repetitions": failed_reps,
            "random_seed": request.random_seed,
        }
        finding = EvidenceFinding(
            dimension="refutation_tests",
            test_or_method="placebo_treatment_refutation",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result=payload,
            evidence={"placebo_mean": mean_p, "placebo_std": std_p, "p_value": p_val},
            assumptions=["Randomized/permuted placebo treatment has zero true causal effect on the outcome."],
            limitations=[
                "A failed placebo test signals possible model misspecification or bias, not proof of a single cause.",
                "A passing placebo test NEVER proves the real treatment is unconfounded.",
            ],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
