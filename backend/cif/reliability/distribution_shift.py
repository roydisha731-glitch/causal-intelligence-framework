"""Covariate, Label/Prior, and Concept Distribution Shift Evaluator (Stage 10, Section 10).

Supports:
- Numeric covariate shift: Population Stability Index (PSI with explicit reference quantile binning
  and Laplace smoothing), Wasserstein distance, Standardized Mean Difference (SMD)
- Categorical covariate shift: Category frequency delta & Total Variation Distance (TVD)
- Missingness rate change per feature
- Label/prior shift (ONLY when target_column is observed in both datasets)
- Predictive performance deterioration / concept-drift signal (ONLY when model_id AND target_column
  are present in both datasets — explicitly states an unlabeled dataset CANNOT establish concept drift)

Never automatically retrains models or modifies datasets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from cif.schemas.predictive import PredictiveTaskType, TrainedModelMetadata
from cif.schemas.reliability import (
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class DistributionShiftEvaluator:
    """Evaluates covariate, missingness, label/prior, and (when labeled) concept shift."""

    @staticmethod
    def compute_psi(ref_vals: np.ndarray, eval_vals: np.ndarray, n_bins: int = 10) -> tuple[float, int]:
        """Compute PSI using reference-quantile bin edges with Laplace smoothing epsilon=1e-4."""
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(ref_vals, quantiles))
        if len(edges) < 3:
            # Near-constant reference feature -> fallback equal-width bin check
            lo = min(float(np.min(ref_vals)), float(np.min(eval_vals)))
            hi = max(float(np.max(ref_vals)), float(np.max(eval_vals)))
            if abs(hi - lo) < 1e-12:
                return 0.0, 1
            edges = np.linspace(lo, hi, min(n_bins, 4) + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts, _ = np.histogram(ref_vals, bins=edges)
        eval_counts, _ = np.histogram(eval_vals, bins=edges)
        eps = 1e-4
        ref_pct = (ref_counts / max(len(ref_vals), 1)) + eps
        eval_pct = (eval_counts / max(len(eval_vals), 1)) + eps
        ref_pct = ref_pct / np.sum(ref_pct)
        eval_pct = eval_pct / np.sum(eval_pct)
        psi = float(np.sum((eval_pct - ref_pct) * np.log(eval_pct / ref_pct)))
        return round(max(psi, 0.0), 6), int(len(edges) - 1)

    def evaluate(
        self,
        *,
        ref_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        reference_dataset_id: str,
        evaluation_dataset_id: str,
        feature_columns: list[str] | None,
        target_column: str | None,
        model_meta: TrainedModelMetadata | None,
        model_pipeline: Pipeline | None,
        n_psi_bins: int,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], list[ReliabilityFinding], list[str]]:
        warnings: list[str] = []
        findings: list[ReliabilityFinding] = []

        if feature_columns:
            cols = list(feature_columns)
        else:
            cols = sorted(
                c for c in (set(ref_df.columns) & set(eval_df.columns)) if c != target_column
            )

        numeric_shifts: list[dict[str, Any]] = []
        categorical_shifts: list[dict[str, Any]] = []
        missingness_shifts: list[dict[str, Any]] = []

        max_psi = 0.0
        max_tvd = 0.0
        max_missing_delta = 0.0
        severe_features: list[str] = []
        moderate_features: list[str] = []

        for col in cols:
            ref_s = ref_df[col]
            eval_s = eval_df[col]
            ref_miss = float(ref_s.isna().mean())
            eval_miss = float(eval_s.isna().mean())
            miss_delta = round(eval_miss - ref_miss, 6)
            max_missing_delta = max(max_missing_delta, abs(miss_delta))
            missingness_shifts.append(
                {
                    "feature": col,
                    "reference_missing_rate": round(ref_miss, 6),
                    "evaluation_missing_rate": round(eval_miss, 6),
                    "missing_rate_delta": miss_delta,
                }
            )

            ref_clean = ref_s.dropna()
            eval_clean = eval_s.dropna()
            if ref_clean.empty or eval_clean.empty:
                warnings.append(f"Feature '{col}' has zero non-null values in one dataset; distribution shift skipped.")
                continue

            if pd.api.types.is_numeric_dtype(ref_s) and pd.api.types.is_numeric_dtype(eval_s):
                r_arr = ref_clean.to_numpy(dtype=float)
                e_arr = eval_clean.to_numpy(dtype=float)
                psi, bins_used = self.compute_psi(r_arr, e_arr, n_bins=n_psi_bins)
                w_dist = round(float(wasserstein_distance(r_arr, e_arr)), 6)
                pooled_std = float(np.sqrt(0.5 * (np.var(r_arr, ddof=1) + np.var(e_arr, ddof=1)))) if len(r_arr) > 1 and len(e_arr) > 1 else 0.0
                smd = round(abs(float(np.mean(e_arr)) - float(np.mean(r_arr))) / pooled_std, 6) if pooled_std > 1e-12 else 0.0
                max_psi = max(max_psi, psi)
                if psi >= thresholds.psi_severe_threshold:
                    severe_features.append(col)
                elif psi >= thresholds.psi_moderate_threshold:
                    moderate_features.append(col)

                numeric_shifts.append(
                    {
                        "feature": col,
                        "psi": psi,
                        "psi_bins_used": bins_used,
                        "wasserstein_distance": w_dist,
                        "standardized_mean_difference": smd,
                        "reference_mean": round(float(np.mean(r_arr)), 6),
                        "evaluation_mean": round(float(np.mean(e_arr)), 6),
                        "reference_std": round(float(np.std(r_arr, ddof=1)), 6) if len(r_arr) > 1 else 0.0,
                        "evaluation_std": round(float(np.std(e_arr, ddof=1)), 6) if len(e_arr) > 1 else 0.0,
                    }
                )
            else:
                r_freq = ref_clean.astype(str).value_counts(normalize=True).to_dict()
                e_freq = eval_clean.astype(str).value_counts(normalize=True).to_dict()
                all_cats = sorted(set(r_freq) | set(e_freq))
                tvd = round(0.5 * sum(abs(r_freq.get(k, 0.0) - e_freq.get(k, 0.0)) for k in all_cats), 6)
                unseen_cats = sorted(set(e_freq) - set(r_freq))
                max_tvd = max(max_tvd, tvd)
                if tvd >= 0.25 or unseen_cats:
                    severe_features.append(col)
                elif tvd >= 0.10:
                    moderate_features.append(col)

                categorical_shifts.append(
                    {
                        "feature": col,
                        "total_variation_distance": tvd,
                        "unseen_evaluation_categories": unseen_cats,
                        "reference_frequencies": {k: round(v, 4) for k, v in r_freq.items()},
                        "evaluation_frequencies": {k: round(v, 4) for k, v in e_freq.items()},
                    }
                )

        # Label / prior shift & Concept drift (ONLY when target_column is observed in BOTH datasets)
        label_shift: dict[str, Any] = {
            "evaluated": False,
            "reason": "Target column not provided or missing from one/both datasets.",
        }
        concept_drift: dict[str, Any] = {
            "evaluated": False,
            "reason": (
                "Concept drift CANNOT be established without observed outcome labels in the evaluation dataset "
                "and a predictive model evaluated across both datasets."
            ),
        }

        if target_column and target_column in ref_df.columns and target_column in eval_df.columns:
            rt = ref_df[target_column].dropna()
            et = eval_df[target_column].dropna()
            if not rt.empty and not et.empty:
                if pd.api.types.is_numeric_dtype(rt) and pd.api.types.is_numeric_dtype(et) and rt.nunique() > 10:
                    psi_y, _ = self.compute_psi(rt.to_numpy(dtype=float), et.to_numpy(dtype=float), n_bins=n_psi_bins)
                    w_y = round(float(wasserstein_distance(rt.to_numpy(dtype=float), et.to_numpy(dtype=float))), 6)
                    label_shift = {
                        "evaluated": True,
                        "target_type": "continuous",
                        "psi": psi_y,
                        "wasserstein_distance": w_y,
                        "reference_mean": round(float(rt.mean()), 6),
                        "evaluation_mean": round(float(et.mean()), 6),
                    }
                else:
                    rf_y = rt.astype(str).value_counts(normalize=True).to_dict()
                    ef_y = et.astype(str).value_counts(normalize=True).to_dict()
                    cats_y = sorted(set(rf_y) | set(ef_y))
                    tvd_y = round(0.5 * sum(abs(rf_y.get(k, 0.0) - ef_y.get(k, 0.0)) for k in cats_y), 6)
                    label_shift = {
                        "evaluated": True,
                        "target_type": "categorical_or_binary",
                        "total_variation_distance": tvd_y,
                        "reference_prior": {k: round(v, 4) for k, v in rf_y.items()},
                        "evaluation_prior": {k: round(v, 4) for k, v in ef_y.items()},
                    }

                # Performance deterioration / concept-drift signal if model supplied
                if model_meta is not None and model_pipeline is not None and target_column == model_meta.target_column:
                    req_cols = list(model_meta.feature_columns) + [target_column]
                    if all(c in ref_df.columns and c in eval_df.columns for c in req_cols):
                        r_sub = ref_df[req_cols].dropna()
                        e_sub = eval_df[req_cols].dropna()
                        if len(r_sub) >= 10 and len(e_sub) >= 10:
                            if model_meta.task_type == PredictiveTaskType.CLASSIFICATION:
                                r_acc = round(float(accuracy_score(r_sub[target_column], model_pipeline.predict(r_sub[model_meta.feature_columns]))), 6)
                                e_acc = round(float(accuracy_score(e_sub[target_column], model_pipeline.predict(e_sub[model_meta.feature_columns]))), 6)
                                drop = round(r_acc - e_acc, 6)
                                concept_drift = {
                                    "evaluated": True,
                                    "metric": "accuracy",
                                    "reference_score": r_acc,
                                    "evaluation_score": e_acc,
                                    "performance_deterioration": drop,
                                    "note": "Performance drop can reflect concept drift, covariate shift, or label shift jointly.",
                                }
                                if drop > 0.10:
                                    warnings.append(
                                        f"Significant classification accuracy deterioration under evaluation dataset ({r_acc:.3f} -> {e_acc:.3f}, drop={drop:.3f})."
                                    )
                            else:
                                r_rmse = round(float(root_mean_squared_error(r_sub[target_column], model_pipeline.predict(r_sub[model_meta.feature_columns]))), 6)
                                e_rmse = round(float(root_mean_squared_error(e_sub[target_column], model_pipeline.predict(e_sub[model_meta.feature_columns]))), 6)
                                ratio = round(e_rmse / max(r_rmse, 1e-8), 4)
                                concept_drift = {
                                    "evaluated": True,
                                    "metric": "rmse",
                                    "reference_score": r_rmse,
                                    "evaluation_score": e_rmse,
                                    "rmse_ratio_eval_to_ref": ratio,
                                    "note": "RMSE increase can reflect concept drift, covariate shift, or extrapolation jointly.",
                                }
                                if ratio > 1.35:
                                    warnings.append(
                                        f"Significant regression RMSE deterioration ({r_rmse:.4f} -> {e_rmse:.4f}, ratio={ratio}x)."
                                    )
        else:
            warnings.append(
                "Outcome labels absent in evaluation dataset: concept drift CANNOT be established from unlabeled features."
            )

        # Gate finding for distribution shift
        if severe_features or max_missing_delta >= thresholds.missingness_delta_warning * 2.0:
            ds_status = ReliabilityGateStatus.UNRELIABLE
            ds_sev = "critical"
            ds_reason = (
                f"Severe distribution shift detected (max PSI={max_psi:.3f}, max TVD={max_tvd:.3f}, "
                f"max missingness delta={max_missing_delta:.3f}; severe feature(s): {', '.join(severe_features) or 'missingness'})."
            )
        elif moderate_features or max_missing_delta >= thresholds.missingness_delta_warning:
            ds_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            ds_sev = "warning"
            ds_reason = (
                f"Moderate distribution shift detected (max PSI={max_psi:.3f}, max TVD={max_tvd:.3f}; "
                f"feature(s): {', '.join(moderate_features) or 'missingness'})."
            )
        else:
            ds_status = ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
            ds_sev = "info"
            ds_reason = (
                f"Observed feature distributions are similar between reference and evaluation datasets "
                f"(max PSI={max_psi:.3f} < {thresholds.psi_moderate_threshold}, max TVD={max_tvd:.3f}). "
                "Note: distribution similarity does NOT establish causal transportability."
            )

        findings.append(
            ReliabilityFinding(
                dimension="distribution_shift",
                status=ds_status,
                evidence={
                    "reference_dataset_id": reference_dataset_id,
                    "evaluation_dataset_id": evaluation_dataset_id,
                    "features_compared": len(cols),
                    "max_psi": max_psi,
                    "max_categorical_tvd": max_tvd,
                    "max_missing_rate_delta": round(max_missing_delta, 6),
                    "severe_shift_features": severe_features,
                    "moderate_shift_features": moderate_features,
                    "concept_drift_evaluated": concept_drift["evaluated"],
                },
                threshold_or_criterion=(
                    f"PSI < {thresholds.psi_moderate_threshold} (low), < {thresholds.psi_severe_threshold} (moderate), "
                    f">= {thresholds.psi_severe_threshold} (severe); quantile binning ({n_psi_bins} bins, Laplace eps=1e-4)"
                ),
                reason=ds_reason,
                severity=ds_sev,
                limitations=[
                    "Distribution similarity does NOT establish causal transportability across populations.",
                    "Unlabeled datasets CANNOT detect concept drift P(Y|X).",
                    "PSI values depend on binning strategy (reference quantile bins with Laplace smoothing).",
                ],
                recommended_additional_evidence=(
                    ["Collect labeled evaluation samples and audit model calibration/causal transportability before deployment."]
                    if ds_status != ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                    else []
                ),
            )
        )

        payload = {
            "reference_dataset_id": reference_dataset_id,
            "evaluation_dataset_id": evaluation_dataset_id,
            "reference_row_count": int(len(ref_df)),
            "evaluation_row_count": int(len(eval_df)),
            "psi_binning_method": f"reference_quantile_bins (n_bins={n_psi_bins}, laplace_smoothing=1e-4)",
            "covariate_shift_numeric": numeric_shifts,
            "covariate_shift_categorical": categorical_shifts,
            "missingness_shift": missingness_shifts,
            "label_prior_shift": label_shift,
            "concept_drift": concept_drift,
            "max_psi": max_psi,
            "max_categorical_tvd": max_tvd,
            "max_missing_rate_delta": round(max_missing_delta, 6),
            "transportability_disclaimer": "Observed covariate similarity does NOT establish causal transportability.",
        }
        return payload, findings, warnings
