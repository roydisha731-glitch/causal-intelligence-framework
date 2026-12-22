"""Specification and Data Perturbation Robustness Evaluator (Stage 11, Section 12).

Evaluates documented, scientifically justified alternative specifications without mutating
source datasets or cherry-picking preferred results:
- Alternative nuisance outcome functional form (linear vs. random forest)
- Outlier quantile trimming sensitivity (explicitly documented sample counts)
- Propensity clipping threshold sensitivity (for propensity-based estimators)
- Reduced subsample size sensitivity (70% subsample)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cif.causal_estimation.service import CausalEffectEstimationService
from cif.evidence_check.placebo_tests import _prepare_clean_copy
from cif.schemas.causal_estimation import (
    EstimationResultRecord,
    EstimatorId,
    NuisanceModelType,
)
from cif.schemas.evidence import (
    EvidenceFinding,
    EvidenceStatus,
    SpecificationRobustnessRequest,
)


class SpecificationRobustnessEvaluator:
    """Tests sensitivity of a Stage 7 causal estimate across justified alternative specifications."""

    def evaluate(
        self,
        request: SpecificationRobustnessRequest,
        estimation: EstimationResultRecord,
        df: pd.DataFrame,
        estimation_service: CausalEffectEstimationService,
    ) -> tuple[dict[str, Any], EvidenceFinding, list[str]]:
        runner = estimation_service.estimator_registry.get_runner(estimation.estimator)
        orig_ate = float(estimation.ate.estimate or 0.0)
        adj_vars = list(estimation.adjustment_set)
        cols = [estimation.treatment, estimation.outcome, *adj_vars]
        clean_base = _prepare_clean_copy(df, cols, estimation.config.missing_data_policy)
        n_base = len(clean_base)

        specs_run: list[dict[str, Any]] = [
            {
                "specification": "baseline_original",
                "justification": "Original persisted Stage 7 estimation specification.",
                "sample_size": estimation.diagnostics.sample_size,
                "ate": round(orig_ate, 6),
                "standard_error": round(float(estimation.ate.standard_error), 6) if estimation.ate.standard_error is not None else None,
                "status": "succeeded",
            }
        ]
        ates: list[float] = [orig_ate]
        warnings: list[str] = []

        def _try_spec(name: str, justification: str, spec_df: pd.DataFrame, spec_cfg: Any) -> None:
            try:
                out = runner.estimate(
                    spec_df,
                    estimation.treatment,
                    estimation.outcome,
                    adj_vars,
                    spec_cfg,
                    estimation_service.uncertainty_service,
                )
                if out.ate.estimate is not None and np.isfinite(out.ate.estimate):
                    val = float(out.ate.estimate)
                    ates.append(val)
                    specs_run.append(
                        {
                            "specification": name,
                            "justification": justification,
                            "sample_size": int(len(spec_df)),
                            "ate": round(val, 6),
                            "standard_error": round(float(out.ate.standard_error), 6) if out.ate.standard_error is not None else None,
                            "status": "succeeded",
                        }
                    )
                else:
                    specs_run.append({"specification": name, "justification": justification, "sample_size": int(len(spec_df)), "ate": None, "status": "failed"})
            except Exception as exc:
                specs_run.append(
                    {"specification": name, "justification": justification, "sample_size": int(len(spec_df)), "ate": None, "status": f"failed: {exc}"}
                )

        # 1. Alternative functional form
        if request.include_alternative_outcome_model:
            if estimation.estimator == EstimatorId.LINEAR_ADJUSTMENT:
                alt_cfg = estimation.config.model_copy(
                    update={
                        "include_treatment_covariate_interactions": not estimation.config.include_treatment_covariate_interactions,
                        "random_seed": request.random_seed,
                    }
                )
                _try_spec(
                    "linear_interaction_toggle",
                    "Toggles centered treatment-by-covariate interaction terms to probe linear effect heterogeneity.",
                    clean_base.copy(),
                    alt_cfg,
                )
            elif estimation.estimator in (EstimatorId.OUTCOME_REGRESSION_G_COMPUTATION, EstimatorId.DOUBLY_ROBUST_AIPW):
                alt_model = (
                    NuisanceModelType.RANDOM_FOREST
                    if estimation.config.outcome_model != NuisanceModelType.RANDOM_FOREST
                    else NuisanceModelType.RIDGE
                )
                alt_cfg = estimation.config.model_copy(
                    update={
                        "outcome_model": alt_model,
                        "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 25),
                        "strict_positivity_refusal": False,
                        "random_seed": request.random_seed,
                    }
                )
                _try_spec(
                    f"alternative_outcome_model_{alt_model.value}",
                    f"Tests sensitivity to replacing outcome nuisance learner with {alt_model.value}.",
                    clean_base.copy(),
                    alt_cfg,
                )

        # 2. Outlier outcome trimming sensitivity
        if request.include_trimming_sensitivity and n_base >= 40:
            y_vals = clean_base[estimation.outcome].astype(float)
            lo = float(y_vals.quantile(request.trim_quantile))
            hi = float(y_vals.quantile(1.0 - request.trim_quantile))
            trimmed = clean_base[(y_vals >= lo) & (y_vals <= hi)].reset_index(drop=True)
            if len(trimmed) >= 25 and len(trimmed) < n_base:
                trim_cfg = estimation.config.model_copy(
                    update={
                        "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 25),
                        "strict_positivity_refusal": False,
                        "random_seed": request.random_seed + 1,
                    }
                )
                _try_spec(
                    f"outcome_trimmed_{int(request.trim_quantile*100)}pct",
                    f"Excludes extreme outcome tails outside [{request.trim_quantile:.1%}, {1-request.trim_quantile:.1%}] on an isolated copy to test outlier influence.",
                    trimmed,
                    trim_cfg,
                )

        # 3. Propensity clipping sensitivity (for IPTW / AIPW)
        if request.include_propensity_clip_sensitivity and estimation.estimator in (
            EstimatorId.IPTW,
            EstimatorId.DOUBLY_ROBUST_AIPW,
        ):
            clip_cfg = estimation.config.model_copy(
                update={
                    "propensity_clip_min": 0.05,
                    "propensity_clip_max": 0.95,
                    "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 25),
                    "strict_positivity_refusal": False,
                    "random_seed": request.random_seed + 2,
                }
            )
            _try_spec(
                "propensity_clip_0.05_0.95",
                "Tightens propensity score clipping bounds to [0.05, 0.95] to test extreme-weight sensitivity.",
                clean_base.copy(),
                clip_cfg,
            )

        # 4. Reduced subsample size sensitivity (70%)
        if request.include_subsample_sensitivity and n_base >= 40:
            rng = np.random.default_rng(request.random_seed + 3)
            idx = rng.choice(n_base, size=max(25, int(round(0.70 * n_base))), replace=False)
            sub_df = clean_base.iloc[idx].reset_index(drop=True)
            sub_cfg = estimation.config.model_copy(
                update={
                    "bootstrap_replicates": min(estimation.config.bootstrap_replicates, 25),
                    "strict_positivity_refusal": False,
                    "random_seed": request.random_seed + 3,
                }
            )
            _try_spec(
                "subsample_70pct",
                "Tests magnitude stability at 70% sample size (reproducible seed).",
                sub_df,
                sub_cfg,
            )

        ate_min, ate_max = round(min(ates), 6), round(max(ates), 6)
        ate_spread = round(ate_max - ate_min, 6)
        sign_flip = len({int(np.sign(a)) for a in ates if a != 0.0}) > 1
        rel_spread = ate_spread / max(abs(orig_ate), 1e-6)

        if len(ates) < 2:
            status = EvidenceStatus.INSUFFICIENT_EVIDENCE
            severity = "warning"
            interp = "No alternative specification succeeded alongside the baseline estimate."
        elif sign_flip:
            status = EvidenceStatus.CONTRADICTORY_EVIDENCE
            severity = "critical"
            interp = (
                f"Sign reversal detected across justified specifications (ATE range [{ate_min:.4f}, {ate_max:.4f}]); "
                "causal conclusion is NOT robust to specification changes."
            )
            warnings.append(interp)
        elif rel_spread > 0.25:
            status = EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
            severity = "warning"
            interp = (
                f"Estimate magnitude shifted by {rel_spread:.1%} across tested specifications "
                f"(ATE range [{ate_min:.4f}, {ate_max:.4f}], spread={ate_spread:.4f})."
            )
        else:
            status = EvidenceStatus.SUPPORTS_WITH_CAVEATS
            severity = "info"
            interp = (
                f"Consistent sign and magnitude across {len(ates)} tested specifications "
                f"(ATE range [{ate_min:.4f}, {ate_max:.4f}], rel_spread={rel_spread:.1%}). "
                "All specifications reported transparently without cherry-picking."
            )

        payload: dict[str, Any] = {
            "estimation_id": estimation.estimation_id,
            "estimator": estimation.estimator.value,
            "specifications_tested": specs_run,
            "ate_min": ate_min,
            "ate_max": ate_max,
            "ate_spread": ate_spread,
            "relative_spread": round(rel_spread, 6),
            "sign_flip_detected": sign_flip,
            "source_dataset_mutated": False,
            "no_cherry_picking_notice": (
                "All tested specifications are reported transparently; CIF never selects a specification "
                "based on preferred effect size or statistical significance."
            ),
        }
        finding = EvidenceFinding(
            dimension="specification_robustness",
            test_or_method="specification_data_robustness",
            input_artifact_references=[estimation.estimation_id],
            status=status,
            result={"specifications_succeeded": len(ates), "ate_spread": ate_spread, "sign_flip": sign_flip},
            evidence={"ate_range": [ate_min, ate_max], "relative_spread": round(rel_spread, 4)},
            assumptions=["Alternative specifications represent reasonable functional-form and data-support perturbations."],
            limitations=["Stability across tested specifications does not protect against omitted confounding."],
            severity=severity,
            interpretation=interp,
        )
        return payload, finding, warnings
